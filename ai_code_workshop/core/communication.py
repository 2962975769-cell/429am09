"""智能体通信机制"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Awaitable
from uuid import uuid4

from loguru import logger


class MessageType(Enum):
    """消息类型"""
    TASK_ASSIGN = "task_assign"
    TASK_COMPLETE = "task_complete"
    TASK_FAILED = "task_failed"
    REQUEST = "request"
    RESPONSE = "response"
    NOTIFICATION = "notification"
    KNOWLEDGE_UPDATE = "knowledge_update"
    STATUS_UPDATE = "status_update"
    BROADCAST = "broadcast"


@dataclass
class Message:
    """消息定义"""
    sender: str
    recipient: str
    message_type: MessageType
    
    content: Dict[str, Any] = field(default_factory=dict)
    
    message_id: str = field(default_factory=lambda: uuid4().hex)
    correlation_id: Optional[str] = None
    reply_to: Optional[str] = None
    
    timestamp: datetime = field(default_factory=datetime.now)
    priority: int = 0
    ttl: Optional[int] = None
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "message_id": self.message_id,
            "sender": self.sender,
            "recipient": self.recipient,
            "message_type": self.message_type.value,
            "content": self.content,
            "correlation_id": self.correlation_id,
            "reply_to": self.reply_to,
            "timestamp": self.timestamp.isoformat(),
            "priority": self.priority,
            "ttl": self.ttl,
            "metadata": self.metadata
        }


class MessageQueue:
    """消息队列"""
    
    def __init__(self, max_size: int = 1000):
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=max_size)
        self._max_size = max_size
    
    async def put(self, message: Message):
        """放入消息"""
        try:
            await asyncio.wait_for(self._queue.put(message), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("消息队列已满，丢弃旧消息")
            try:
                self._queue.get_nowait()
                await self._queue.put(message)
            except Exception as e:
                logger.error(f"放入消息失败: {e}")
    
    async def get(self, timeout: Optional[float] = None) -> Optional[Message]:
        """获取消息"""
        try:
            if timeout:
                message = await asyncio.wait_for(self._queue.get(), timeout=timeout)
            else:
                message = await self._queue.get()
            return message
        except asyncio.TimeoutError:
            return None
    
    def size(self) -> int:
        """获取队列大小"""
        return self._queue.qsize()
    
    def clear(self):
        """清空队列"""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except:
                break


class CommunicationChannel:
    """通信通道"""
    
    def __init__(self, name: str):
        self.name = name
        self._subscribers: List[str] = []
        self._message_queue = MessageQueue()
        self._message_history: List[Message] = []
        self._max_history = 1000
    
    def subscribe(self, agent_id: str):
        """订阅通道"""
        if agent_id not in self._subscribers:
            self._subscribers.append(agent_id)
            logger.debug(f"智能体 {agent_id} 订阅通道 {self.name}")
    
    def unsubscribe(self, agent_id: str):
        """取消订阅"""
        if agent_id in self._subscribers:
            self._subscribers.remove(agent_id)
            logger.debug(f"智能体 {agent_id} 取消订阅通道 {self.name}")
    
    async def publish(self, message: Message):
        """发布消息到通道"""
        message.metadata["channel"] = self.name
        
        self._message_history.append(message)
        if len(self._message_history) > self._max_history:
            self._message_history = self._message_history[-self._max_history:]
        
        await self._message_queue.put(message)
        logger.debug(f"消息发布到通道 {self.name}: {message.message_id}")
    
    async def receive(self, agent_id: str, timeout: Optional[float] = None) -> Optional[Message]:
        """接收消息"""
        if agent_id not in self._subscribers:
            return None
        
        return await self._message_queue.get(timeout)
    
    def get_subscribers(self) -> List[str]:
        """获取所有订阅者"""
        return self._subscribers.copy()
    
    def get_history(self, limit: int = 100) -> List[Message]:
        """获取消息历史"""
        return self._message_history[-limit:]


class MessageBus:
    """消息总线"""
    
    def __init__(self):
        self._channels: Dict[str, CommunicationChannel] = {}
        self._agent_queues: Dict[str, MessageQueue] = {}
        
        self._direct_response_handlers: Dict[str, asyncio.Future] = {}
        
        self._default_channel = self.get_or_create_channel("default")
        
        logger.info("消息总线初始化完成")
    
    def get_or_create_channel(self, name: str) -> CommunicationChannel:
        """获取或创建通道"""
        if name not in self._channels:
            self._channels[name] = CommunicationChannel(name)
            logger.debug(f"创建新通道: {name}")
        return self._channels[name]
    
    def register_agent(self, agent_id: str) -> MessageQueue:
        """注册智能体"""
        if agent_id not in self._agent_queues:
            self._agent_queues[agent_id] = MessageQueue()
            logger.debug(f"注册智能体: {agent_id}")
        return self._agent_queues[agent_id]
    
    def unregister_agent(self, agent_id: str):
        """注销智能体"""
        if agent_id in self._agent_queues:
            del self._agent_queues[agent_id]
        
        for channel in self._channels.values():
            channel.unsubscribe(agent_id)
        
        logger.debug(f"注销智能体: {agent_id}")
    
    async def send(self, message: Message) -> bool:
        """发送消息"""
        if message.recipient == "*":
            return await self._broadcast(message)
        
        if message.recipient in self._agent_queues:
            await self._agent_queues[message.recipient].put(message)
            logger.debug(f"消息发送到 {message.recipient}: {message.message_id}")
            return True
        else:
            logger.warning(f"目标智能体不存在: {message.recipient}")
            return False
    
    async def _broadcast(self, message: Message) -> bool:
        """广播消息"""
        for agent_id, queue in self._agent_queues.items():
            if agent_id != message.sender:
                await queue.put(message)
        
        logger.debug(f"消息广播: {message.message_id}")
        return True
    
    async def receive(
        self, 
        agent_id: str, 
        timeout: Optional[float] = None
    ) -> Optional[Message]:
        """接收消息"""
        if agent_id not in self._agent_queues:
            return None
        
        queue = self._agent_queues[agent_id]
        return await queue.get(timeout)
    
    async def request(
        self,
        sender: str,
        recipient: str,
        request_type: str,
        content: Dict[str, Any],
        timeout: float = 30.0
    ) -> Optional[Message]:
        """发送请求并等待响应"""
        request_id = uuid4().hex
        
        request = Message(
            sender=sender,
            recipient=recipient,
            message_type=MessageType.REQUEST,
            content={
                "request_type": request_type,
                "data": content
            },
            correlation_id=request_id
        )
        
        response_future = asyncio.get_event_loop().create_future()
        self._direct_response_handlers[request_id] = response_future
        
        await self.send(request)
        
        try:
            response = await asyncio.wait_for(response_future, timeout=timeout)
            return response
        except asyncio.TimeoutError:
            logger.warning(f"请求超时: {request_id}")
            return None
        finally:
            if request_id in self._direct_response_handlers:
                del self._direct_response_handlers[request_id]
    
    async def respond(
        self,
        original_message: Message,
        success: bool,
        content: Dict[str, Any]
    ):
        """发送响应"""
        response = Message(
            sender=original_message.recipient,
            recipient=original_message.sender,
            message_type=MessageType.RESPONSE,
            content={
                "success": success,
                "data": content
            },
            correlation_id=original_message.correlation_id
        )
        
        if original_message.correlation_id in self._direct_response_handlers:
            future = self._direct_response_handlers[original_message.correlation_id]
            if not future.done():
                future.set_result(response)
        else:
            await self.send(response)
    
    async def publish_to_channel(
        self,
        channel_name: str,
        message: Message
    ):
        """发布到通道"""
        channel = self.get_or_create_channel(channel_name)
        await channel.publish(message)
    
    def get_agent_status(self) -> Dict[str, Any]:
        """获取智能体状态"""
        return {
            "registered_agents": list(self._agent_queues.keys()),
            "agent_count": len(self._agent_queues),
            "channels": list(self._channels.keys())
        }


_message_bus_instance: Optional[MessageBus] = None


def get_message_bus() -> MessageBus:
    """获取消息总线单例"""
    global _message_bus_instance
    if _message_bus_instance is None:
        _message_bus_instance = MessageBus()
    return _message_bus_instance
