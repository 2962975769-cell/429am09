"""协调智能体"""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from loguru import logger

from ai_code_workshop.agents.base_agent import (
    BaseAgent, 
    AgentConfig, 
    AgentCapability,
    AgentState
)
from ai_code_workshop.core.task import Task, TaskStatus, TaskResult, TaskFactory
from ai_code_workshop.core.communication import (
    Message, 
    MessageType, 
    MessageBus,
    get_message_bus
)
from ai_code_workshop.utils.llm_client import ChatMessage


@dataclass
class AgentRegistry:
    """智能体注册表"""
    agent_id: str
    name: str
    role: str
    capabilities: List[str]
    status: AgentState
    registered_at: datetime


class CoordinatorAgent(BaseAgent):
    """协调智能体 - 负责任务分配和多智能体协调"""
    
    def __init__(
        self,
        name: str = "Coordinator",
        llm_client=None,
        knowledge_base=None
    ):
        config = AgentConfig(
            name=name,
            role="coordinator",
            description="负责任务分解、分配和多智能体协调",
            system_prompt=self._get_system_prompt(),
            max_iterations=3,
            enable_knowledge_retrieval=True,
            enable_reflection=True
        )
        
        super().__init__(config, llm_client, knowledge_base)
        
        self._agent_registry: Dict[str, AgentRegistry] = {}
        self._message_bus: MessageBus = get_message_bus()
        self._message_bus.register_agent(self.agent_id)
        
        self._task_assignment_history: Dict[str, str] = {}
    
    def _get_system_prompt(self) -> str:
        return """你是一个智能协调器，负责管理多个专业AI智能体的协作。

你的核心职责：
1. 分析复杂任务，将其分解为可执行的子任务
2. 根据智能体的能力和可用性分配任务
3. 监控任务执行进度，处理依赖关系
4. 汇总各智能体的输出，形成最终结果
5. 处理错误和重试策略

协调原则：
- 并行执行独立任务以提高效率
- 确保正确的执行顺序和依赖关系
- 监控每个智能体的状态和输出质量
- 在必要时介入并提供指导
- 从每次协调中学习，优化未来的协作策略"""
    
    def _setup_capabilities(self):
        self.capabilities = [
            AgentCapability(
                name="task_decomposition",
                description="将复杂任务分解为子任务",
                input_types=["task_description"],
                output_types=["task_list"],
                confidence=0.9,
                tags=["planning", "decomposition"]
            ),
            AgentCapability(
                name="task_assignment",
                description="根据能力分配任务给合适的智能体",
                input_types=["task", "agent_capabilities"],
                output_types=["assignment"],
                confidence=0.85,
                tags=["scheduling", "assignment"]
            ),
            AgentCapability(
                name="workflow_management",
                description="管理工作流和任务依赖",
                input_types=["workflow"],
                output_types=["execution_plan"],
                confidence=0.9,
                tags=["workflow", "orchestration"]
            )
        ]
    
    def register_agent(
        self, 
        agent_id: str, 
        name: str, 
        role: str, 
        capabilities: List[str],
        status: AgentState = AgentState.READY
    ):
        """注册智能体"""
        self._agent_registry[agent_id] = AgentRegistry(
            agent_id=agent_id,
            name=name,
            role=role,
            capabilities=capabilities,
            status=status,
            registered_at=datetime.now()
        )
        
        self._message_bus.register_agent(agent_id)
        
        logger.info(f"智能体已注册: {name} ({agent_id}) - 能力: {capabilities}")
    
    def get_available_agents(self, required_capabilities: List[str] = None) -> List[AgentRegistry]:
        """获取可用的智能体"""
        available = [
            agent for agent in self._agent_registry.values()
            if agent.status == AgentState.READY
        ]
        
        if required_capabilities:
            available = [
                agent for agent in available
                if all(cap in agent.capabilities for cap in required_capabilities)
            ]
        
        return available
    
    def find_best_agent(self, task: Task) -> Optional[AgentRegistry]:
        """为任务找到最合适的智能体"""
        candidates = self.get_available_agents(task.required_capabilities)
        
        if not candidates:
            candidates = [
                agent for agent in self._agent_registry.values()
                if any(cap in agent.capabilities for cap in task.required_capabilities)
            ]
        
        if not candidates:
            candidates = list(self._agent_registry.values())
        
        if not candidates:
            logger.warning(f"没有找到合适的智能体来执行任务: {task.name}")
            return None
        
        return max(candidates, key=lambda a: len(set(a.capabilities) & set(task.required_capabilities)))
    
    async def _execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行协调逻辑"""
        task_type = task.get("task_type", "unknown")
        
        if task_type == "decompose":
            return await self._decompose_task(task)
        elif task_type == "assign":
            return await self._assign_task(task)
        elif task_type == "monitor":
            return await self._monitor_tasks(task)
        elif task_type == "aggregate":
            return await self._aggregate_results(task)
        else:
            return await self._handle_generic_task(task)
    
    async def _decompose_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """分解任务"""
        description = task.get("description", "")
        context = task.get("context", "")
        
        decompose_prompt = f"""请分析以下编程需求，将其分解为详细的子任务列表。

**原始需求：**
{description}

**上下文信息：**
{context or "无额外上下文"}

请将任务分解为以下阶段的子任务：
1. 技术调研阶段 - 研究相关技术、最佳实践
2. 设计规划阶段 - 架构设计、模块划分
3. 代码实现阶段 - 具体编码实现
4. 质量保证阶段 - 测试、审查、优化

请以JSON格式输出，格式如下：
{{
    "phases": [
        {{
            "phase_name": "技术调研",
            "tasks": [
                {{
                    "name": "任务名称",
                    "description": "详细描述",
                    "required_capabilities": ["capability1", "capability2"],
                    "dependencies": [],
                    "estimated_complexity": "low/medium/high"
                }}
            ]
        }}
    ],
    "overall_architecture": "整体架构描述",
    "recommended_tech_stack": ["技术1", "技术2"]
}}

注意：只输出JSON，不要有其他内容。"""
        
        response = await self._chat_with_llm(decompose_prompt)
        
        from ai_code_workshop.utils.helpers import parse_json_response
        result, error = parse_json_response(response)
        
        if error:
            logger.warning(f"任务分解解析失败: {error}")
            return {
                "success": False,
                "error": f"任务分解失败: {error}",
                "raw_response": response
            }
        
        return {
            "success": True,
            "decomposition": result,
            "phase_count": len(result.get("phases", [])),
            "task_count": sum(len(p.get("tasks", [])) for p in result.get("phases", []))
        }
    
    async def _assign_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """分配任务"""
        tasks_to_assign = task.get("tasks", [])
        assignments = []
        
        for task_data in tasks_to_assign:
            required_caps = task_data.get("required_capabilities", [])
            
            mock_task = Task(
                name=task_data.get("name", "unnamed"),
                description=task_data.get("description", ""),
                task_type=task_data.get("type", "generic"),
                required_capabilities=required_caps
            )
            
            best_agent = self.find_best_agent(mock_task)
            
            if best_agent:
                assignments.append({
                    "task_name": task_data.get("name"),
                    "task_description": task_data.get("description"),
                    "agent_id": best_agent.agent_id,
                    "agent_name": best_agent.name,
                    "agent_role": best_agent.role,
                    "matched_capabilities": list(set(best_agent.capabilities) & set(required_caps))
                })
                
                self._task_assignment_history[mock_task.task_id] = best_agent.agent_id
                
                logger.info(f"分配任务 '{task_data.get('name')}' 给 {best_agent.name}")
            else:
                assignments.append({
                    "task_name": task_data.get("name"),
                    "task_description": task_data.get("description"),
                    "status": "unassigned",
                    "reason": "没有找到合适的智能体"
                })
        
        return {
            "success": True,
            "assignments": assignments,
            "assigned_count": sum(1 for a in assignments if a.get("agent_id")),
            "unassigned_count": sum(1 for a in assignments if not a.get("agent_id"))
        }
    
    async def _monitor_tasks(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """监控任务"""
        task_ids = task.get("task_ids", [])
        
        status_report = {
            agent.agent_id: {
                "name": agent.name,
                "status": agent.status.value,
                "capabilities": agent.capabilities
            }
            for agent in self._agent_registry.values()
        }
        
        return {
            "success": True,
            "agent_status": status_report,
            "task_assignment_history": self._task_assignment_history,
            "timestamp": datetime.now().isoformat()
        }
    
    async def _aggregate_results(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """汇总结果"""
        results = task.get("results", [])
        original_requirement = task.get("original_requirement", "")
        
        if not results:
            return {
                "success": False,
                "error": "没有结果可汇总"
            }
        
        results_text = "\n\n".join([
            f"--- 来自 {r.get('agent_name', 'unknown')} 的结果 ---\n{str(r.get('output', r))}"
            for r in results
        ])
        
        aggregate_prompt = f"""请将以下多个智能体的执行结果汇总为一个完整、连贯的最终报告。

**原始需求：**
{original_requirement}

**各智能体的结果：**
{results_text}

请生成一份完整的汇总报告，包括：
1. 整体执行摘要
2. 技术方案总结
3. 生成的代码或输出
4. 质量评估
5. 下一步建议

以结构化的方式输出，确保信息完整且易于理解。"""
        
        final_summary = await self._chat_with_llm(aggregate_prompt)
        
        return {
            "success": True,
            "summary": final_summary,
            "result_count": len(results),
            "agents_involved": [r.get("agent_name") for r in results]
        }
    
    async def _handle_generic_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """处理通用任务"""
        description = task.get("description", "")
        
        response = await self._chat_with_llm(
            f"请分析以下任务并提供协调方案：\n{description}"
        )
        
        return {
            "success": True,
            "output": response,
            "agent": self.config.name
        }
    
    def get_coordination_stats(self) -> Dict[str, Any]:
        """获取协调统计"""
        return {
            "registered_agents": len(self._agent_registry),
            "available_agents": len(self.get_available_agents()),
            "total_assignments": len(self._task_assignment_history),
            "agents": [
                {
                    "id": a.agent_id,
                    "name": a.name,
                    "role": a.role,
                    "status": a.status.value,
                    "capabilities": a.capabilities
                }
                for a in self._agent_registry.values()
            ]
        }
