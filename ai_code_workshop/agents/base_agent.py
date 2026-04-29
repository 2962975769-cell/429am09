"""智能体基类定义"""

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable
from uuid import uuid4

from loguru import logger

from ai_code_workshop.utils.config import get_config
from ai_code_workshop.utils.llm_client import LLMClient, ChatMessage, get_llm_client
from ai_code_workshop.knowledge.knowledge_base import KnowledgeBase, get_knowledge_base


class AgentState(Enum):
    """智能体状态"""
    IDLE = "idle"
    INITIALIZING = "initializing"
    READY = "ready"
    THINKING = "thinking"
    EXECUTING = "executing"
    WAITING = "waiting"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REFLECTING = "reflecting"


@dataclass
class AgentCapability:
    """智能体能力描述"""
    name: str
    description: str
    input_types: List[str]
    output_types: List[str]
    confidence: float = 0.8
    tags: List[str] = field(default_factory=list)


@dataclass
class AgentConfig:
    """智能体配置"""
    name: str
    role: str
    description: str
    system_prompt: str = ""
    max_iterations: int = 5
    enable_knowledge_retrieval: bool = True
    enable_reflection: bool = True
    retrieval_k: int = 5
    temperature: float = 0.7
    max_tokens: int = 4096


@dataclass
class AgentContext:
    """智能体上下文"""
    agent_id: str
    conversation_history: List[ChatMessage] = field(default_factory=list)
    working_memory: Dict[str, Any] = field(default_factory=dict)
    retrieved_knowledge: List[Dict[str, Any]] = field(default_factory=list)
    execution_history: List[Dict[str, Any]] = field(default_factory=list)
    current_task: Optional[Dict[str, Any]] = None
    iteration_count: int = 0
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    error_message: Optional[str] = None
    
    def add_message(self, message: ChatMessage):
        """添加消息到对话历史"""
        self.conversation_history.append(message)
    
    def get_messages(self, last_n: Optional[int] = None) -> List[ChatMessage]:
        """获取对话历史"""
        if last_n and len(self.conversation_history) > last_n:
            return self.conversation_history[-last_n:]
        return self.conversation_history.copy()
    
    def clear_messages(self, keep_system: bool = True):
        """清除对话历史"""
        if keep_system and self.conversation_history:
            system_msgs = [m for m in self.conversation_history if m.role == "system"]
            self.conversation_history = system_msgs
        else:
            self.conversation_history = []


class BaseAgent(ABC):
    """智能体基类"""
    
    def __init__(
        self,
        config: AgentConfig,
        llm_client: Optional[LLMClient] = None,
        knowledge_base: Optional[KnowledgeBase] = None
    ):
        self.config = config
        self.agent_id = f"{config.name}_{uuid4().hex[:8]}"
        
        self.llm_client = llm_client or get_llm_client()
        self.knowledge_base = knowledge_base or get_knowledge_base()
        
        self.state = AgentState.IDLE
        self.context = AgentContext(agent_id=self.agent_id)
        self.capabilities: List[AgentCapability] = []
        
        self._callbacks: Dict[str, List[Callable]] = {
            "on_start": [],
            "on_progress": [],
            "on_complete": [],
            "on_error": [],
            "on_reflection": [],
        }
        
        self._initialize()
    
    def _initialize(self):
        """初始化智能体"""
        self.state = AgentState.INITIALIZING
        
        if self.config.system_prompt:
            self.context.add_message(
                ChatMessage(role="system", content=self.config.system_prompt)
            )
        
        self._setup_capabilities()
        
        self.state = AgentState.READY
        logger.info(f"智能体 {self.config.name} ({self.agent_id}) 初始化完成")
    
    @abstractmethod
    def _setup_capabilities(self):
        """设置智能体能力（子类必须实现）"""
        pass
    
    @abstractmethod
    async def _execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行核心逻辑（子类必须实现）
        
        Args:
            task: 任务数据
        
        Returns:
            执行结果
        """
        pass
    
    async def execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行任务（主入口）
        
        Args:
            task: 任务描述字典
        
        Returns:
            执行结果
        """
        try:
            self.state = AgentState.EXECUTING
            self.context.start_time = datetime.now()
            self.context.current_task = task
            self.context.iteration_count = 0
            
            logger.info(f"智能体 {self.config.name} 开始执行任务: {task.get('name', 'unnamed')}")
            self._trigger_callback("on_start", {"agent": self, "task": task})
            
            if self.config.enable_knowledge_retrieval and self.knowledge_base:
                await self._retrieve_knowledge(task)
            
            result = await self._execute_with_iterations(task)
            
            if self.config.enable_reflection:
                await self._reflect(task, result)
            
            self.state = AgentState.SUCCEEDED
            self.context.end_time = datetime.now()
            
            self._trigger_callback("on_complete", {
                "agent": self, 
                "task": task, 
                "result": result
            })
            
            logger.info(f"智能体 {self.config.name} 任务执行完成")
            return result
            
        except Exception as e:
            self.state = AgentState.FAILED
            self.context.error_message = str(e)
            self.context.end_time = datetime.now()
            
            logger.error(f"智能体 {self.config.name} 执行出错: {e}")
            self._trigger_callback("on_error", {
                "agent": self, 
                "task": task, 
                "error": e
            })
            
            return {
                "success": False,
                "error": str(e),
                "agent": self.config.name,
                "agent_id": self.agent_id
            }
    
    async def _execute_with_iterations(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """带迭代限制的执行"""
        max_iterations = self.config.max_iterations
        iteration = 0
        result = None
        
        while iteration < max_iterations:
            self.context.iteration_count = iteration + 1
            iteration += 1
            
            self._trigger_callback("on_progress", {
                "agent": self,
                "iteration": iteration,
                "max_iterations": max_iterations
            })
            
            result = await self._execute(task)
            
            if self._should_continue(result, iteration, max_iterations):
                logger.debug(f"智能体 {self.config.name} 继续第 {iteration + 1} 次迭代")
                continue
            else:
                break
        
        return result or {"success": False, "error": "未完成任何迭代"}
    
    def _should_continue(self, result: Dict[str, Any], iteration: int, max_iterations: int) -> bool:
        """
        判断是否需要继续迭代
        
        Args:
            result: 当前迭代结果
            iteration: 当前迭代次数
            max_iterations: 最大迭代次数
        
        Returns:
            是否继续
        """
        if result.get("success") and not result.get("needs_revision"):
            return False
        
        if result.get("confidence", 0) >= 0.9:
            return False
        
        if iteration >= max_iterations:
            return False
        
        return True
    
    async def _retrieve_knowledge(self, task: Dict[str, Any]):
        """检索相关知识"""
        try:
            query = task.get("description", task.get("name", ""))
            if not query:
                return
            
            results = await self.knowledge_base.search(
                query=query,
                k=self.config.retrieval_k,
                agent_type=self.config.role
            )
            
            if results:
                self.context.retrieved_knowledge = results
                
                knowledge_text = "\n".join([
                    f"[{r.get('type', 'knowledge')}] {r.get('content', '')[:200]}..."
                    for r in results
                ])
                
                context_message = ChatMessage(
                    role="system",
                    content=f"相关知识参考：\n{knowledge_text}\n\n请结合以上知识完成任务。"
                )
                self.context.add_message(context_message)
                
                logger.debug(f"智能体 {self.config.name} 检索到 {len(results)} 条相关知识")
                
        except Exception as e:
            logger.warning(f"知识检索失败: {e}")
    
    async def _reflect(self, task: Dict[str, Any], result: Dict[str, Any]):
        """执行反思"""
        self.state = AgentState.REFLECTING
        
        try:
            reflection_prompt = self._build_reflection_prompt(task, result)
            
            response = await self.llm_client.chat(
                [ChatMessage(role="user", content=reflection_prompt)],
                temperature=0.3
            )
            
            reflection_data = {
                "task": task,
                "result": result,
                "reflection": response.content,
                "agent": self.config.name,
                "agent_id": self.agent_id,
                "timestamp": datetime.now().isoformat()
            }
            
            self.context.execution_history.append(reflection_data)
            self._trigger_callback("on_reflection", reflection_data)
            
            if self.knowledge_base:
                await self.knowledge_base.add_experience(reflection_data)
            
            logger.debug(f"智能体 {self.config.name} 完成反思")
            
        except Exception as e:
            logger.warning(f"反思过程出错: {e}")
    
    def _build_reflection_prompt(self, task: Dict[str, Any], result: Dict[str, Any]) -> str:
        """构建反思提示"""
        return f"""请对以下任务执行过程进行反思和总结：

**任务详情：**
{task.get('description', str(task))}

**执行结果：**
成功: {result.get('success', False)}
输出: {str(result.get('output', result))[:500]}

**请回答以下问题（用JSON格式输出）：**
1. 这次任务执行中有哪些做得好的地方？
2. 遇到了哪些问题或困难？
3. 下次执行类似任务时应该如何改进？
4. 可以沉淀为通用知识的内容是什么？

输出格式：
{{
    "successes": ["...", "..."],
    "problems": ["...", "..."],
    "improvements": ["...", "..."],
    "knowledge_to_extract": "..."
}}
"""
    
    async def _chat_with_llm(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """与LLM聊天的便捷方法"""
        messages = []
        
        if system_prompt:
            messages.append(ChatMessage(role="system", content=system_prompt))
        
        messages.extend(self.context.get_messages())
        messages.append(ChatMessage(role="user", content=user_message))
        
        response = await self.llm_client.chat(
            messages,
            temperature=kwargs.get("temperature", self.config.temperature),
            max_tokens=kwargs.get("max_tokens", self.config.max_tokens)
        )
        
        self.context.add_message(ChatMessage(role="assistant", content=response.content))
        
        return response.content
    
    def on(self, event: str, callback: Callable):
        """注册事件回调"""
        if event in self._callbacks:
            self._callbacks[event].append(callback)
    
    def _trigger_callback(self, event: str, data: Dict[str, Any]):
        """触发事件回调"""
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
        """获取当前状态"""
        return {
            "agent_id": self.agent_id,
            "name": self.config.name,
            "role": self.config.role,
            "state": self.state.value,
            "capabilities": [c.name for c in self.capabilities],
            "current_task": self.context.current_task,
            "iteration": self.context.iteration_count,
            "start_time": self.context.start_time.isoformat() if self.context.start_time else None,
            "elapsed_seconds": (
                (datetime.now() - self.context.start_time).total_seconds()
                if self.context.start_time else 0
            )
        }
    
    def get_execution_stats(self) -> Dict[str, Any]:
        """获取执行统计"""
        history = self.context.execution_history
        success_count = sum(1 for h in history if h.get("result", {}).get("success", False))
        total_count = len(history)
        
        return {
            "agent_id": self.agent_id,
            "name": self.config.name,
            "total_executions": total_count,
            "success_count": success_count,
            "success_rate": success_count / total_count if total_count > 0 else 0,
            "current_state": self.state.value
        }
