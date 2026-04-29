"""LLM客户端封装"""

import os
import json
from typing import Any, Dict, List, Optional, Generator, AsyncGenerator
from dataclasses import dataclass
from abc import ABC, abstractmethod

import asyncio
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from loguru import logger
from ai_code_workshop.utils.config import LLMConfig, get_config


@dataclass
class ChatMessage:
    """聊天消息"""
    role: str  # system, user, assistant, function
    content: str
    name: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        result = {"role": self.role, "content": self.content}
        if self.name:
            result["name"] = self.name
        return result


@dataclass
class LLMResponse:
    """LLM响应"""
    content: str
    model: str
    usage: Dict[str, int]
    finish_reason: str
    raw_response: Any
    
    @property
    def prompt_tokens(self) -> int:
        return self.usage.get("prompt_tokens", 0)
    
    @property
    def completion_tokens(self) -> int:
        return self.usage.get("completion_tokens", 0)
    
    @property
    def total_tokens(self) -> int:
        return self.usage.get("total_tokens", 0)


class BaseLLMProvider(ABC):
    """LLM提供者基类"""
    
    @abstractmethod
    async def chat_completion(
        self,
        messages: List[ChatMessage],
        **kwargs
    ) -> LLMResponse:
        pass
    
    @abstractmethod
    async def chat_completion_stream(
        self,
        messages: List[ChatMessage],
        **kwargs
    ) -> AsyncGenerator[str, None]:
        pass


class OpenAIProvider(BaseLLMProvider):
    """OpenAI提供者"""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = None
        self.aclient = None
        self._init_clients()
    
    def _init_clients(self):
        try:
            from openai import OpenAI, AsyncOpenAI
            
            api_key = self.config.api_key or os.getenv("OPENAI_API_KEY")
            base_url = self.config.base_url or os.getenv("OPENAI_BASE_URL")
            
            client_kwargs = {
                "api_key": api_key,
            }
            if base_url:
                client_kwargs["base_url"] = base_url
            
            self.client = OpenAI(**client_kwargs)
            self.aclient = AsyncOpenAI(**client_kwargs)
            
            logger.info(f"OpenAI客户端已初始化，模型: {self.config.model}")
        except ImportError:
            logger.error("请安装openai库: pip install openai")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,)),
        reraise=True
    )
    async def chat_completion(
        self,
        messages: List[ChatMessage],
        **kwargs
    ) -> LLMResponse:
        formatted_messages = [msg.to_dict() for msg in messages]
        
        params = {
            "model": self.config.model,
            "messages": formatted_messages,
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "temperature": kwargs.get("temperature", self.config.temperature),
        }
        
        if kwargs.get("tools"):
            params["tools"] = kwargs["tools"]
        if kwargs.get("tool_choice"):
            params["tool_choice"] = kwargs["tool_choice"]
        
        response = await self.aclient.chat.completions.create(**params)
        
        return LLMResponse(
            content=response.choices[0].message.content or "",
            model=response.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
            finish_reason=response.choices[0].finish_reason,
            raw_response=response
        )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,)),
        reraise=True
    )
    async def chat_completion_stream(
        self,
        messages: List[ChatMessage],
        **kwargs
    ) -> AsyncGenerator[str, None]:
        formatted_messages = [msg.to_dict() for msg in messages]
        
        params = {
            "model": self.config.model,
            "messages": formatted_messages,
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "temperature": kwargs.get("temperature", self.config.temperature),
            "stream": True,
        }
        
        stream = await self.aclient.chat.completions.create(**params)
        
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude提供者"""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = None
        self._init_client()
    
    def _init_client(self):
        try:
            from anthropic import AsyncAnthropic
            
            api_key = self.config.api_key or os.getenv("ANTHROPIC_API_KEY")
            
            self.client = AsyncAnthropic(api_key=api_key)
            logger.info(f"Anthropic客户端已初始化，模型: {self.config.model}")
        except ImportError:
            logger.error("请安装anthropic库: pip install anthropic")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,)),
        reraise=True
    )
    async def chat_completion(
        self,
        messages: List[ChatMessage],
        **kwargs
    ) -> LLMResponse:
        system_message = ""
        user_messages = []
        
        for msg in messages:
            if msg.role == "system":
                system_message = msg.content
            elif msg.role == "user":
                user_messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                user_messages.append({"role": "assistant", "content": msg.content})
        
        params = {
            "model": self.config.model,
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "messages": user_messages,
        }
        
        if system_message:
            params["system"] = system_message
        
        response = await self.client.messages.create(**params)
        
        content = "".join([block.text for block in response.content if hasattr(block, 'text')])
        
        return LLMResponse(
            content=content,
            model=response.model,
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
            },
            finish_reason=response.stop_reason or "stop",
            raw_response=response
        )
    
    async def chat_completion_stream(
        self,
        messages: List[ChatMessage],
        **kwargs
    ) -> AsyncGenerator[str, None]:
        system_message = ""
        user_messages = []
        
        for msg in messages:
            if msg.role == "system":
                system_message = msg.content
            elif msg.role == "user":
                user_messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                user_messages.append({"role": "assistant", "content": msg.content})
        
        params = {
            "model": self.config.model,
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "messages": user_messages,
        }
        
        if system_message:
            params["system"] = system_message
        
        async with self.client.messages.stream(**params) as stream:
            async for text in stream.text_stream:
                yield text


class LLMClient:
    """LLM客户端封装"""
    
    _instance: Optional["LLMClient"] = None
    
    def __new__(cls, config: Optional[LLMConfig] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, config: Optional[LLMConfig] = None):
        if self._initialized:
            return
        
        self.config = config or get_config().llm
        self.provider = self._create_provider()
        self._initialized = True
        self.total_tokens_used = 0
    
    def _create_provider(self) -> BaseLLMProvider:
        provider_name = self.config.provider.lower()
        
        if provider_name == "openai":
            return OpenAIProvider(self.config)
        elif provider_name == "anthropic" or provider_name == "claude":
            return AnthropicProvider(self.config)
        else:
            logger.warning(f"未知的LLM提供者: {provider_name}, 默认为OpenAI")
            return OpenAIProvider(self.config)
    
    async def chat(
        self,
        messages: List[ChatMessage],
        **kwargs
    ) -> LLMResponse:
        """执行聊天补全"""
        logger.debug(f"调用LLM，消息数: {len(messages)}")
        response = await self.provider.chat_completion(messages, **kwargs)
        self.total_tokens_used += response.total_tokens
        logger.debug(f"LLM响应完成，使用Token: {response.total_tokens}")
        return response
    
    async def chat_stream(
        self,
        messages: List[ChatMessage],
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """流式聊天补全"""
        logger.debug(f"调用LLM流式响应，消息数: {len(messages)}")
        async for chunk in self.provider.chat_completion_stream(messages, **kwargs):
            yield chunk
    
    async def prompt(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """简单的单轮对话"""
        messages = []
        
        if system_prompt:
            messages.append(ChatMessage(role="system", content=system_prompt))
        
        messages.append(ChatMessage(role="user", content=user_prompt))
        
        response = await self.chat(messages, **kwargs)
        return response.content
    
    def get_usage_stats(self) -> Dict[str, Any]:
        """获取使用统计"""
        return {
            "total_tokens_used": self.total_tokens_used,
            "model": self.config.model,
            "provider": self.config.provider
        }


def get_llm_client(config: Optional[LLMConfig] = None) -> LLMClient:
    """获取LLM客户端单例"""
    return LLMClient(config)
