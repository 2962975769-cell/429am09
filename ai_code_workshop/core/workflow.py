"""工作流管理模块"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Awaitable
from uuid import uuid4

from loguru import logger

from ai_code_workshop.core.task import Task, TaskStatus, TaskResult, TaskFactory


class WorkflowStatus(Enum):
    """工作流状态"""
    CREATED = "created"
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class WorkflowStep:
    """工作流步骤"""
    step_id: str
    name: str
    description: str
    
    task_type: str
    input_mapping: Dict[str, str] = field(default_factory=dict)
    output_mapping: Dict[str, str] = field(default_factory=dict)
    
    depends_on: List[str] = field(default_factory=list)
    condition: Optional[str] = None
    
    max_retries: int = 3
    timeout_seconds: Optional[float] = None
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    status: TaskStatus = TaskStatus.PENDING
    task: Optional[Task] = None
    result: Optional[TaskResult] = None
    
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "name": self.name,
            "description": self.description,
            "task_type": self.task_type,
            "depends_on": self.depends_on,
            "status": self.status.value,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None
        }


@dataclass
class WorkflowDefinition:
    """工作流定义"""
    name: str
    description: str
    
    workflow_id: str = field(default_factory=lambda: uuid4().hex)
    steps: List[WorkflowStep] = field(default_factory=list)
    
    input_schema: Dict[str, Any] = field(default_factory=dict)
    output_schema: Dict[str, Any] = field(default_factory=dict)
    
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    version: str = "1.0.0"
    created_at: datetime = field(default_factory=datetime.now)
    
    def add_step(self, step: WorkflowStep) -> "WorkflowDefinition":
        """添加步骤"""
        self.steps.append(step)
        return self
    
    def get_step_dependencies(self) -> Dict[str, List[str]]:
        """获取步骤依赖关系"""
        dependencies = {}
        for step in self.steps:
            dependencies[step.step_id] = step.depends_on
        return dependencies
    
    def get_execution_order(self) -> List[List[str]]:
        """获取执行顺序（拓扑排序，按层分组）"""
        from collections import deque
        
        dependencies = self.get_step_dependencies()
        all_steps = {s.step_id for s in self.steps}
        
        in_degree = {step_id: 0 for step_id in all_steps}
        for step_id, deps in dependencies.items():
            in_degree[step_id] = len(deps)
        
        result = []
        current_level = [step_id for step_id, deg in in_degree.items() if deg == 0]
        
        while current_level:
            result.append(current_level)
            
            next_level = []
            for executed in current_level:
                for step_id, deps in dependencies.items():
                    if executed in deps:
                        in_degree[step_id] -= 1
                        if in_degree[step_id] == 0:
                            next_level.append(step_id)
            
            current_level = next_level
        
        return result


@dataclass
class WorkflowInstance:
    """工作流实例"""
    definition: WorkflowDefinition
    instance_id: str = field(default_factory=lambda: uuid4().hex)
    
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    
    status: WorkflowStatus = WorkflowStatus.CREATED
    step_states: Dict[str, WorkflowStep] = field(default_factory=dict)
    
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    error_message: Optional[str] = None
    
    def __post_init__(self):
        for step in self.definition.steps:
            self.step_states[step.step_id] = WorkflowStep(
                step_id=step.step_id,
                name=step.name,
                description=step.description,
                task_type=step.task_type,
                input_mapping=step.input_mapping,
                output_mapping=step.output_mapping,
                depends_on=step.depends_on,
                condition=step.condition,
                max_retries=step.max_retries,
                timeout_seconds=step.timeout_seconds,
                metadata=step.metadata
            )
    
    def get_step(self, step_id: str) -> Optional[WorkflowStep]:
        """获取步骤状态"""
        return self.step_states.get(step_id)
    
    def get_progress(self) -> float:
        """获取进度（0-1）"""
        total = len(self.step_states)
        completed = sum(
            1 for step in self.step_states.values()
            if step.status in [TaskStatus.SUCCEEDED, TaskStatus.FAILED]
        )
        return completed / total if total > 0 else 0.0


class WorkflowManager:
    """工作流管理器"""
    
    def __init__(self):
        self._definitions: Dict[str, WorkflowDefinition] = {}
        self._instances: Dict[str, WorkflowInstance] = {}
        
        self._running_workflows: Dict[str, asyncio.Task] = {}
        
        self._callbacks: Dict[str, List[Callable]] = {
            "on_workflow_start": [],
            "on_workflow_complete": [],
            "on_workflow_error": [],
            "on_step_start": [],
            "on_step_complete": [],
            "on_step_error": [],
        }
        
        logger.info("工作流管理器初始化完成")
    
    def register_workflow(self, definition: WorkflowDefinition) -> str:
        """注册工作流定义"""
        self._definitions[definition.workflow_id] = definition
        logger.info(f"注册工作流: {definition.name} ({definition.workflow_id})")
        return definition.workflow_id
    
    def get_workflow_definition(self, workflow_id: str) -> Optional[WorkflowDefinition]:
        """获取工作流定义"""
        return self._definitions.get(workflow_id)
    
    def create_instance(
        self,
        workflow_id: str,
        input_data: Dict[str, Any]
    ) -> Optional[WorkflowInstance]:
        """创建工作流实例"""
        definition = self.get_workflow_definition(workflow_id)
        if not definition:
            logger.error(f"工作流定义不存在: {workflow_id}")
            return None
        
        instance = WorkflowInstance(
            definition=definition,
            input_data=input_data
        )
        
        self._instances[instance.instance_id] = instance
        logger.info(f"创建工作流实例: {instance.instance_id}")
        
        return instance
    
    async def execute_workflow(
        self,
        instance: WorkflowInstance,
        step_executor: Callable[[WorkflowStep, Dict[str, Any]], Awaitable[TaskResult]]
    ) -> WorkflowInstance:
        """执行工作流"""
        instance.status = WorkflowStatus.RUNNING
        instance.started_at = datetime.now()
        
        logger.info(f"开始执行工作流: {instance.instance_id}")
        self._trigger_callback("on_workflow_start", {"instance": instance})
        
        try:
            execution_order = instance.definition.get_execution_order()
            
            for level in execution_order:
                tasks = []
                
                for step_id in level:
                    step = instance.get_step(step_id)
                    if not step:
                        continue
                    
                    if step.condition and not self._evaluate_condition(step.condition, instance):
                        logger.info(f"跳过步骤 {step_id}，条件不满足")
                        step.status = TaskStatus.CANCELLED
                        continue
                    
                    task = asyncio.create_task(
                        self._execute_step(instance, step, step_executor)
                    )
                    tasks.append(task)
                
                if tasks:
                    await asyncio.gather(*tasks)
                
                failed_steps = [
                    s for s in instance.step_states.values()
                    if s.status == TaskStatus.FAILED
                ]
                if failed_steps:
                    instance.status = WorkflowStatus.FAILED
                    instance.error_message = f"步骤失败: {failed_steps[0].step_id}"
                    logger.error(f"工作流执行失败: {instance.error_message}")
                    self._trigger_callback("on_workflow_error", {
                        "instance": instance,
                        "error": instance.error_message
                    })
                    return instance
            
            instance.status = WorkflowStatus.COMPLETED
            instance.completed_at = datetime.now()
            
            logger.info(f"工作流执行完成: {instance.instance_id}")
            self._trigger_callback("on_workflow_complete", {"instance": instance})
            
        except Exception as e:
            instance.status = WorkflowStatus.FAILED
            instance.error_message = str(e)
            instance.completed_at = datetime.now()
            
            logger.error(f"工作流执行异常: {e}")
            self._trigger_callback("on_workflow_error", {
                "instance": instance,
                "error": str(e)
            })
        
        return instance
    
    async def _execute_step(
        self,
        instance: WorkflowInstance,
        step: WorkflowStep,
        step_executor: Callable
    ) -> TaskResult:
        """执行单个步骤"""
        step.status = TaskStatus.RUNNING
        step.started_at = datetime.now()
        
        logger.info(f"开始执行步骤: {step.step_id}")
        self._trigger_callback("on_step_start", {
            "instance": instance,
            "step": step
        })
        
        try:
            step_input = self._resolve_input(instance, step)
            
            timeout = step.timeout_seconds or 300.0
            result = await asyncio.wait_for(
                step_executor(step, step_input),
                timeout=timeout
            )
            
            step.result = result
            step.status = TaskStatus.SUCCEEDED if result.success else TaskStatus.FAILED
            
            if result.success:
                self._apply_output(instance, step, result.output)
            
            step.completed_at = datetime.now()
            
            if result.success:
                logger.info(f"步骤执行成功: {step.step_id}")
                self._trigger_callback("on_step_complete", {
                    "instance": instance,
                    "step": step,
                    "result": result
                })
            else:
                logger.error(f"步骤执行失败: {step.step_id} - {result.error}")
                self._trigger_callback("on_step_error", {
                    "instance": instance,
                    "step": step,
                    "error": result.error
                })
            
            return result
            
        except Exception as e:
            step.status = TaskStatus.FAILED
            step.completed_at = datetime.now()
            
            logger.error(f"步骤执行异常: {step.step_id} - {e}")
            self._trigger_callback("on_step_error", {
                "instance": instance,
                "step": step,
                "error": str(e)
            })
            
            return TaskResult(
                success=False,
                output=None,
                error=str(e)
            )
    
    def _resolve_input(self, instance: WorkflowInstance, step: WorkflowStep) -> Dict[str, Any]:
        """解析步骤输入"""
        resolved = {}
        
        for target_key, source in step.input_mapping.items():
            if source.startswith("input."):
                key = source[len("input."):]
                resolved[target_key] = instance.input_data.get(key)
            elif source.startswith("output."):
                parts = source[len("output."):].split(".", 1)
                if len(parts) == 2:
                    step_id, key = parts
                    step_state = instance.get_step(step_id)
                    if step_state and step_state.result:
                        output = step_state.result.output
                        if isinstance(output, dict):
                            resolved[target_key] = output.get(key)
                        else:
                            resolved[target_key] = output
            else:
                resolved[target_key] = source
        
        return resolved
    
    def _apply_output(self, instance: WorkflowInstance, step: WorkflowStep, output: Any):
        """应用步骤输出"""
        for source_key, target in step.output_mapping.items():
            if target.startswith("output."):
                key = target[len("output."):]
                if isinstance(output, dict):
                    instance.output_data[key] = output.get(source_key)
                else:
                    instance.output_data[key] = output
    
    def _evaluate_condition(self, condition: str, instance: WorkflowInstance) -> bool:
        """评估条件表达式"""
        try:
            namespace = {
                "input": instance.input_data,
                "output": instance.output_data,
            }
            return bool(eval(condition, namespace))
        except Exception as e:
            logger.warning(f"条件评估失败: {condition} - {e}")
            return False
    
    def get_instance(self, instance_id: str) -> Optional[WorkflowInstance]:
        """获取工作流实例"""
        return self._instances.get(instance_id)
    
    def on(self, event: str, callback: Callable):
        """注册回调"""
        if event in self._callbacks:
            self._callbacks[event].append(callback)
    
    def _trigger_callback(self, event: str, data: Dict[str, Any]):
        """触发回调"""
        if event in self._callbacks:
            for callback in self._callbacks[event]:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        asyncio.create_task(callback(data))
                    else:
                        callback(data)
                except Exception as e:
                    logger.warning(f"回调执行出错: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """获取状态"""
        return {
            "registered_workflows": len(self._definitions),
            "total_instances": len(self._instances),
            "running_workflows": len(self._running_workflows),
            "workflow_ids": list(self._definitions.keys())
        }


_workflow_manager_instance: Optional[WorkflowManager] = None


def get_workflow_manager() -> WorkflowManager:
    """获取工作流管理器单例"""
    global _workflow_manager_instance
    if _workflow_manager_instance is None:
        _workflow_manager_instance = WorkflowManager()
    return _workflow_manager_instance
