"""配置管理模块"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from functools import lru_cache

import yaml
from loguru import logger


@dataclass
class LLMConfig:
    """LLM配置"""
    provider: str = "openai"
    model: str = "gpt-4-turbo-preview"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    max_tokens: int = 4096
    temperature: float = 0.7
    timeout: int = 60
    max_retries: int = 3


@dataclass
class AgentConfig:
    """智能体配置"""
    max_iterations: int = 5
    enable_reflection: bool = True
    enable_knowledge_retrieval: bool = True
    retrieval_k: int = 5
    parallel_execution: bool = False


@dataclass
class KnowledgeConfig:
    """知识库配置"""
    persist_directory: str = "./data/knowledge"
    embedding_model: str = "all-MiniLM-L6-v2"
    vector_db: str = "chroma"
    collection_name: str = "ai_code_workshop_knowledge"
    auto_save: bool = True
    sync_interval: int = 300  # 秒


@dataclass
class ReflectionConfig:
    """反思配置"""
    enable_auto_reflection: bool = True
    reflection_strategy: str = "comprehensive"  # simple, comprehensive
    max_experiences_to_keep: int = 1000
    min_confidence_for_learning: float = 0.7
    enable_principle_evolution: bool = True


@dataclass
class Config:
    """全局配置"""
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    knowledge: KnowledgeConfig = field(default_factory=KnowledgeConfig)
    reflection: ReflectionConfig = field(default_factory=ReflectionConfig)
    
    project_root: str = ""
    log_level: str = "INFO"
    debug_mode: bool = False
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "Config":
        """从YAML文件加载配置"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f) or {}
            
            return cls._from_dict(config_dict)
        except FileNotFoundError:
            logger.warning(f"配置文件未找到: {config_path}, 使用默认配置")
            return cls()
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            return cls()
    
    @classmethod
    def _from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """从字典构建配置"""
        config = cls()
        
        if "llm" in config_dict:
            llm_dict = config_dict["llm"]
            config.llm = LLMConfig(
                provider=llm_dict.get("provider", "openai"),
                model=llm_dict.get("model", "gpt-4-turbo-preview"),
                api_key=llm_dict.get("api_key") or os.getenv("OPENAI_API_KEY"),
                base_url=llm_dict.get("base_url"),
                max_tokens=llm_dict.get("max_tokens", 4096),
                temperature=llm_dict.get("temperature", 0.7),
                timeout=llm_dict.get("timeout", 60),
                max_retries=llm_dict.get("max_retries", 3)
            )
        
        if "agent" in config_dict:
            agent_dict = config_dict["agent"]
            config.agent = AgentConfig(
                max_iterations=agent_dict.get("max_iterations", 5),
                enable_reflection=agent_dict.get("enable_reflection", True),
                enable_knowledge_retrieval=agent_dict.get("enable_knowledge_retrieval", True),
                retrieval_k=agent_dict.get("retrieval_k", 5),
                parallel_execution=agent_dict.get("parallel_execution", False)
            )
        
        if "knowledge" in config_dict:
            kb_dict = config_dict["knowledge"]
            config.knowledge = KnowledgeConfig(
                persist_directory=kb_dict.get("persist_directory", "./data/knowledge"),
                embedding_model=kb_dict.get("embedding_model", "all-MiniLM-L6-v2"),
                vector_db=kb_dict.get("vector_db", "chroma"),
                collection_name=kb_dict.get("collection_name", "ai_code_workshop_knowledge"),
                auto_save=kb_dict.get("auto_save", True),
                sync_interval=kb_dict.get("sync_interval", 300)
            )
        
        if "reflection" in config_dict:
            ref_dict = config_dict["reflection"]
            config.reflection = ReflectionConfig(
                enable_auto_reflection=ref_dict.get("enable_auto_reflection", True),
                reflection_strategy=ref_dict.get("reflection_strategy", "comprehensive"),
                max_experiences_to_keep=ref_dict.get("max_experiences_to_keep", 1000),
                min_confidence_for_learning=ref_dict.get("min_confidence_for_learning", 0.7),
                enable_principle_evolution=ref_dict.get("enable_principle_evolution", True)
            )
        
        config.project_root = config_dict.get("project_root", "")
        config.log_level = config_dict.get("log_level", "INFO")
        config.debug_mode = config_dict.get("debug_mode", False)
        
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "llm": {
                "provider": self.llm.provider,
                "model": self.llm.model,
                "base_url": self.llm.base_url,
                "max_tokens": self.llm.max_tokens,
                "temperature": self.llm.temperature,
                "timeout": self.llm.timeout,
                "max_retries": self.llm.max_retries
            },
            "agent": {
                "max_iterations": self.agent.max_iterations,
                "enable_reflection": self.agent.enable_reflection,
                "enable_knowledge_retrieval": self.agent.enable_knowledge_retrieval,
                "retrieval_k": self.agent.retrieval_k,
                "parallel_execution": self.agent.parallel_execution
            },
            "knowledge": {
                "persist_directory": self.knowledge.persist_directory,
                "embedding_model": self.knowledge.embedding_model,
                "vector_db": self.knowledge.vector_db,
                "collection_name": self.knowledge.collection_name,
                "auto_save": self.knowledge.auto_save,
                "sync_interval": self.knowledge.sync_interval
            },
            "reflection": {
                "enable_auto_reflection": self.reflection.enable_auto_reflection,
                "reflection_strategy": self.reflection.reflection_strategy,
                "max_experiences_to_keep": self.reflection.max_experiences_to_keep,
                "min_confidence_for_learning": self.reflection.min_confidence_for_learning,
                "enable_principle_evolution": self.reflection.enable_principle_evolution
            },
            "project_root": self.project_root,
            "log_level": self.log_level,
            "debug_mode": self.debug_mode
        }
    
    def to_yaml(self, config_path: str) -> None:
        """保存到YAML文件"""
        Path(config_path).parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)


_config_instance: Optional[Config] = None


def get_config(config_path: Optional[str] = None, reload: bool = False) -> Config:
    """获取全局配置实例（单例模式）"""
    global _config_instance
    
    if _config_instance is None or reload:
        if config_path is None:
            possible_paths = [
                "./config.yaml",
                "./config/config.yaml",
                "~/.ai_code_workshop/config.yaml"
            ]
            for path in possible_paths:
                expanded_path = Path(path).expanduser()
                if expanded_path.exists():
                    config_path = str(expanded_path)
                    break
        
        _config_instance = Config.from_yaml(config_path) if config_path else Config()
    
    return _config_instance
