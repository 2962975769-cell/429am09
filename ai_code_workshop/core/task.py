"""任务模型定义"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from loguru import logger


class TaskStatus(Enum):
    """任务状态"""
    PENDING = "pending"
    QUEUED = "queued"
    ASSIGNED = "assigned"
    RUNNING = "running"
    PAUSED = "paused"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPriority(Enum):
    """任务优先级"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class TaskDependency:
    """任务依赖"""
    task_id: str
    condition: str = "completed"  # completed, succeeded, failed
    required_output: Optional[List[str]] = None


@dataclass
class TaskResult:
    """任务结果"""
    success: bool
    output: Any
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    confidence: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "output": self.output,
            "metadata": self.metadata,
            "error": self.error,
            "warnings": self.warnings,
            "confidence": self.confidence
        }


@dataclass
class Task:
    """任务定义"""
    name: str
    description: str
    task_type: str
    
    task_id: str = field(default_factory=lambda: uuid4().hex)
    status: TaskStatus = TaskStatus.PENDING
    priority: TaskPriority = TaskPriority.NORMAL
    
    parent_task_id: Optional[str] = None
    dependencies: List[TaskDependency] = field(default_factory=list)
    subtasks: List["Task"] = field(default_factory=list)
    
    assigned_agent: Optional[str] = None
    required_capabilities: List[str] = field(default_factory=list)
    
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    result: Optional[TaskResult] = None
    
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    deadline: Optional[datetime] = None
    
    max_retries: int = 3
    retry_count: int = 0
    
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "task_id": self.task_id,
            "name": self.name,
            "description": self.description,
            "task_type": self.task_type,
            "status": self.status.value,
            "priority": self.priority.value,
            "parent_task_id": self.parent_task_id,
            "dependencies": [
                {"task_id": d.task_id, "condition": d.condition} 
                for d in self.dependencies
            ],
            "subtask_count": len(self.subtasks),
            "assigned_agent": self.assigned_agent,
            "required_capabilities": self.required_capabilities,
            "input_data_keys": list(self.input_data.keys()),
            "output_data_keys": list(self.output_data.keys()),
            "result": self.result.to_dict() if self.result else None,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "deadline": self.deadline.isoformat() if self.deadline else None,
            "max_retries": self.max_retries,
            "retry_count": self.retry_count,
            "tags": self.tags,
            "metadata": self.metadata
        }
    
    def get_duration(self) -> Optional[float]:
        """获取执行时长（秒）"""
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        elif self.started_at:
            return (datetime.now() - self.started_at).total_seconds()
        return None
    
    def add_subtask(self, subtask: "Task"):
        """添加子任务"""
        subtask.parent_task_id = self.task_id
        self.subtasks.append(subtask)
        
        subtask.dependencies.append(
            TaskDependency(task_id=self.task_id, condition="started")
        )
    
    def can_start(self, completed_tasks: Dict[str, TaskStatus]) -> bool:
        """检查是否可以开始执行"""
        if self.status not in [TaskStatus.PENDING, TaskStatus.QUEUED, TaskStatus.PAUSED]:
            return False
        
        for dep in self.dependencies:
            dep_status = completed_tasks.get(dep.task_id)
            
            if dep_status is None:
                return False
            
            if dep.condition == "completed":
                if dep_status not in [TaskStatus.SUCCEEDED, TaskStatus.FAILED]:
                    return False
            elif dep.condition == "succeeded":
                if dep_status != TaskStatus.SUCCEEDED:
                    return False
            elif dep.condition == "failed":
                if dep_status != TaskStatus.FAILED:
                    return False
            elif dep.condition == "started":
                if dep_status not in [TaskStatus.RUNNING, TaskStatus.SUCCEEDED, TaskStatus.FAILED]:
                    return False
        
        return True
    
    def set_result(self, result: TaskResult):
        """设置任务结果"""
        self.result = result
        self.output_data = result.output if isinstance(result.output, dict) else {"output": result.output}
        
        if result.success:
            self.status = TaskStatus.SUCCEEDED
        else:
            if self.retry_count < self.max_retries:
                self.retry_count += 1
                self.status = TaskStatus.PENDING
                logger.info(f"任务 {self.task_id} 失败，准备重试 ({self.retry_count}/{self.max_retries})")
            else:
                self.status = TaskStatus.FAILED
        
        self.completed_at = datetime.now()


class TaskFactory:
    """任务工厂"""
    
    @staticmethod
    def create(
        name: str,
        description: str,
        task_type: str,
        input_data: Optional[Dict[str, Any]] = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Task:
        """创建任务"""
        return Task(
            name=name,
            description=description,
            task_type=task_type,
            input_data=input_data or {},
            priority=priority,
            tags=tags or [],
            metadata=metadata or {}
        )
    
    @staticmethod
    def create_research_task(
        query: str,
        context: Optional[str] = None
    ) -> Task:
        """创建技术调研任务"""
        input_data = {"query": query}
        if context:
            input_data["context"] = context
        
        return Task(
            name=f"技术调研: {query[:50]}",
            description=f"进行技术调研: {query}",
            task_type="research",
            input_data=input_data,
            required_capabilities=["research", "analysis"],
            tags=["research", "technical", "analysis"]
        )
    
    @staticmethod
    def create_code_gen_task(
        requirement: str,
        tech_stack: Optional[List[str]] = None,
        context: Optional[str] = None
    ) -> Task:
        """创建代码生成任务"""
        input_data = {"requirement": requirement}
        if tech_stack:
            input_data["tech_stack"] = tech_stack
        if context:
            input_data["context"] = context
        
        return Task(
            name=f"代码生成: {requirement[:50]}",
            description=f"根据需求生成代码: {requirement}",
            task_type="code_generation",
            input_data=input_data,
            required_capabilities=["code_generation", "design"],
            tags=["code", "generation", "development"]
        )
    
    @staticmethod
    def create_review_task(
        code: str,
        context: Optional[str] = None,
        requirements: Optional[str] = None
    ) -> Task:
        """创建代码审查任务"""
        input_data = {"code": code}
        if context:
            input_data["context"] = context
        if requirements:
            input_data["requirements"] = requirements
        
        return Task(
            name="代码质量审查",
            description="审查代码质量、安全性和最佳实践",
            task_type="review",
            input_data=input_data,
            required_capabilities=["code_review", "analysis", "security"],
            tags=["review", "quality", "security"]
        )
    
    @staticmethod
    def create_reflection_task(
        execution_context: Dict[str, Any],
        result: Dict[str, Any]
    ) -> Task:
        """创建反思任务"""
        return Task(
            name="执行反思",
            description="对执行过程进行反思和学习",
            task_type="reflection",
            input_data={
                "execution_context": execution_context,
                "result": result
            },
            required_capabilities=["reflection", "analysis", "learning"],
            tags=["reflection", "learning", "improvement"]
        )
