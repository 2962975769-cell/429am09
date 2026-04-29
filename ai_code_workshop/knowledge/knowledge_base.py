"""知识库系统"""

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from uuid import uuid4

from loguru import logger

from ai_code_workshop.utils.config import KnowledgeConfig, get_config
from ai_code_workshop.knowledge.vector_store import VectorStore, InMemoryVectorStore


class KnowledgeType(Enum):
    """知识类型"""
    TECHNICAL_PRINCIPLE = "technical_principle"
    BEST_PRACTICE = "best_practice"
    LESSON_LEARNED = "lesson_learned"
    CODE_PATTERN = "code_pattern"
    ERROR_PATTERN = "error_pattern"
    DESIGN_PATTERN = "design_pattern"
    ARCHITECTURE_PRINCIPLE = "architecture_principle"
    OPTIMIZATION_PRINCIPLE = "optimization_principle"
    EXPERIENCE = "experience"


@dataclass
class KnowledgeEntry:
    """知识条目"""
    knowledge_id: str = field(default_factory=lambda: uuid4().hex)
    knowledge_type: KnowledgeType = KnowledgeType.EXPERIENCE
    
    title: str = ""
    content: str = ""
    
    source: Optional[str] = None
    source_agent: Optional[str] = None
    source_task: Optional[str] = None
    
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    confidence: float = 0.8
    usage_count: int = 0
    usefulness_score: float = 0.0
    
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    last_used_at: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "knowledge_id": self.knowledge_id,
            "knowledge_type": self.knowledge_type.value,
            "title": self.title,
            "content": self.content,
            "source": self.source,
            "source_agent": self.source_agent,
            "source_task": self.source_task,
            "tags": self.tags,
            "metadata": self.metadata,
            "confidence": self.confidence,
            "usage_count": self.usage_count,
            "usefulness_score": self.usefulness_score,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "last_used_at": self.last_used_at.isoformat() if self.last_used_at else None
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeEntry":
        data = data.copy()
        
        if isinstance(data.get("knowledge_type"), str):
            data["knowledge_type"] = KnowledgeType(data["knowledge_type"])
        
        for dt_field in ["created_at", "updated_at", "last_used_at"]:
            if data.get(dt_field) and isinstance(data[dt_field], str):
                try:
                    data[dt_field] = datetime.fromisoformat(data[dt_field])
                except:
                    data[dt_field] = None
        
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ExperienceRecord:
    """经验记录"""
    experience_id: str = field(default_factory=lambda: uuid4().hex)
    
    task_type: str = ""
    task_description: str = ""
    agent: str = ""
    
    success: bool = True
    output: Any = None
    error: Optional[str] = None
    
    positives: List[str] = field(default_factory=list)
    negatives: List[str] = field(default_factory=list)
    improvements: List[str] = field(default_factory=list)
    
    confidence: float = 0.0
    duration_seconds: float = 0.0
    
    created_at: datetime = field(default_factory=datetime.now)
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "experience_id": self.experience_id,
            "task_type": self.task_type,
            "task_description": self.task_description,
            "agent": self.agent,
            "success": self.success,
            "output": self.output,
            "error": self.error,
            "positives": self.positives,
            "negatives": self.negatives,
            "improvements": self.improvements,
            "confidence": self.confidence,
            "duration_seconds": self.duration_seconds,
            "created_at": self.created_at.isoformat(),
            "metadata": self.metadata
        }
    
    def extract_knowledge(self) -> Optional[KnowledgeEntry]:
        """从经验中提取知识"""
        if not (self.positives or self.negatives or self.improvements):
            return None
        
        content_parts = []
        
        if self.positives:
            content_parts.append("**成功经验：**")
            content_parts.extend([f"- {p}" for p in self.positives])
        
        if self.negatives:
            content_parts.append("\n**需要避免的问题：**")
            content_parts.extend([f"- {n}" for n in self.negatives])
        
        if self.improvements:
            content_parts.append("\n**改进建议：**")
            content_parts.extend([f"- {i}" for i in self.improvements])
        
        content = "\n".join(content_parts)
        
        if self.success:
            knowledge_type = KnowledgeType.BEST_PRACTICE
        else:
            knowledge_type = KnowledgeType.LESSON_LEARNED
        
        return KnowledgeEntry(
            title=f"{self.task_type} 执行经验 - {self.created_at.strftime('%Y-%m-%d')}",
            content=content,
            knowledge_type=knowledge_type,
            source_agent=self.agent,
            source_task=self.task_description[:100] if self.task_description else None,
            tags=[
                self.task_type,
                self.agent,
                "success" if self.success else "failure",
                "experience"
            ],
            confidence=self.confidence,
            metadata={
                "positives_count": len(self.positives),
                "negatives_count": len(self.negatives),
                "improvements_count": len(self.improvements),
                "duration_seconds": self.duration_seconds
            }
        )


class KnowledgeBase:
    """知识库系统"""
    
    _instance: Optional["KnowledgeBase"] = None
    
    def __new__(cls, config: Optional[KnowledgeConfig] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, config: Optional[KnowledgeConfig] = None):
        if self._initialized:
            return
        
        self.config = config or get_config().knowledge
        
        self._knowledge_store: Dict[str, KnowledgeEntry] = {}
        self._experience_store: Dict[str, ExperienceRecord] = []
        self._tag_index: Dict[str, List[str]] = {}
        self._type_index: Dict[str, List[str]] = {}
        
        try:
            self._vector_store: VectorStore = self._init_vector_store()
        except Exception as e:
            logger.warning(f"向量存储初始化失败，使用内存存储: {e}")
            self._vector_store = InMemoryVectorStore()
        
        self._load_from_disk()
        
        self._initialized = True
        logger.info("知识库系统初始化完成")
    
    def _init_vector_store(self) -> VectorStore:
        """初始化向量存储"""
        try:
            from ai_code_workshop.knowledge.vector_store import ChromaVectorStore
            
            persist_dir = Path(self.config.persist_directory)
            persist_dir.mkdir(parents=True, exist_ok=True)
            
            return ChromaVectorStore(
                persist_directory=str(persist_dir / "vector_store"),
                collection_name=self.config.collection_name
            )
        except ImportError:
            logger.warning("ChromaDB未安装，使用内存向量存储")
            return InMemoryVectorStore()
    
    def _load_from_disk(self):
        """从磁盘加载知识库"""
        persist_dir = Path(self.config.persist_directory)
        
        knowledge_file = persist_dir / "knowledge.json"
        if knowledge_file.exists():
            try:
                with open(knowledge_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for entry_data in data.get("entries", []):
                        entry = KnowledgeEntry.from_dict(entry_data)
                        self._knowledge_store[entry.knowledge_id] = entry
                        self._index_entry(entry)
                
                logger.info(f"已加载 {len(self._knowledge_store)} 条知识记录")
            except Exception as e:
                logger.error(f"加载知识库失败: {e}")
        
        experience_file = persist_dir / "experiences.json"
        if experience_file.exists():
            try:
                with open(experience_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for exp_data in data.get("experiences", []):
                        try:
                            exp = ExperienceRecord(
                                experience_id=exp_data.get("experience_id"),
                                task_type=exp_data.get("task_type", ""),
                                task_description=exp_data.get("task_description", ""),
                                agent=exp_data.get("agent", ""),
                                success=exp_data.get("success", True),
                                output=exp_data.get("output"),
                                error=exp_data.get("error"),
                                positives=exp_data.get("positives", []),
                                negatives=exp_data.get("negatives", []),
                                improvements=exp_data.get("improvements", []),
                                confidence=exp_data.get("confidence", 0.0),
                                duration_seconds=exp_data.get("duration_seconds", 0.0),
                                metadata=exp_data.get("metadata", {})
                            )
                            if exp_data.get("created_at"):
                                exp.created_at = datetime.fromisoformat(exp_data["created_at"])
                            self._experience_store.append(exp)
                        except Exception as e:
                            logger.warning(f"跳过无效的经验记录: {e}")
                
                logger.info(f"已加载 {len(self._experience_store)} 条经验记录")
            except Exception as e:
                logger.error(f"加载经验库失败: {e}")
    
    def _save_to_disk(self):
        """保存到磁盘"""
        if not self.config.auto_save:
            return
        
        persist_dir = Path(self.config.persist_directory)
        persist_dir.mkdir(parents=True, exist_ok=True)
        
        knowledge_file = persist_dir / "knowledge.json"
        try:
            with open(knowledge_file, 'w', encoding='utf-8') as f:
                json.dump(
                    {"entries": [e.to_dict() for e in self._knowledge_store.values()]},
                    f,
                    ensure_ascii=False,
                    indent=2
                )
            logger.debug(f"知识库已保存到: {knowledge_file}")
        except Exception as e:
            logger.error(f"保存知识库失败: {e}")
        
        experience_file = persist_dir / "experiences.json"
        try:
            max_count = self.config.max_experiences_to_keep if hasattr(self.config, 'max_experiences_to_keep') else 1000
            recent_experiences = self._experience_store[-max_count:]
            
            with open(experience_file, 'w', encoding='utf-8') as f:
                json.dump(
                    {"experiences": [e.to_dict() for e in recent_experiences]},
                    f,
                    ensure_ascii=False,
                    indent=2
                )
            logger.debug(f"经验库已保存到: {experience_file}")
        except Exception as e:
            logger.error(f"保存经验库失败: {e}")
    
    def _index_entry(self, entry: KnowledgeEntry):
        """索引知识条目"""
        for tag in entry.tags:
            if tag not in self._tag_index:
                self._tag_index[tag] = []
            if entry.knowledge_id not in self._tag_index[tag]:
                self._tag_index[tag].append(entry.knowledge_id)
        
        type_key = entry.knowledge_type.value
        if type_key not in self._type_index:
            self._type_index[type_key] = []
        if entry.knowledge_id not in self._type_index[type_key]:
            self._type_index[type_key].append(entry.knowledge_id)
    
    async def add_knowledge(
        self,
        title: str,
        content: str,
        knowledge_type: KnowledgeType = KnowledgeType.EXPERIENCE,
        tags: Optional[List[str]] = None,
        source_agent: Optional[str] = None,
        source_task: Optional[str] = None,
        confidence: float = 0.8,
        metadata: Optional[Dict[str, Any]] = None
    ) -> KnowledgeEntry:
        """添加知识"""
        entry = KnowledgeEntry(
            title=title,
            content=content,
            knowledge_type=knowledge_type,
            tags=tags or [],
            source_agent=source_agent,
            source_task=source_task,
            confidence=confidence,
            metadata=metadata or {}
        )
        
        self._knowledge_store[entry.knowledge_id] = entry
        self._index_entry(entry)
        
        await self._vector_store.add(
            id=entry.knowledge_id,
            text=f"{entry.title}\n{entry.content}",
            metadata=entry.to_dict()
        )
        
        self._save_to_disk()
        
        logger.info(f"已添加知识: {entry.title} (ID: {entry.knowledge_id})")
        return entry
    
    async def add_experience(
        self,
        experience_data: Dict[str, Any]
    ) -> ExperienceRecord:
        """添加经验记录"""
        experience = ExperienceRecord(
            task_type=experience_data.get("task_type", ""),
            task_description=experience_data.get("task", {}).get("description", ""),
            agent=experience_data.get("agent", ""),
            success=experience_data.get("result", {}).get("success", True),
            output=experience_data.get("result", {}).get("output"),
            error=experience_data.get("result", {}).get("error"),
            positives=[],
            negatives=[],
            improvements=[],
            confidence=experience_data.get("result", {}).get("confidence", 0.0),
            metadata=experience_data.get("reflection", {})
        )
        
        reflection = experience_data.get("reflection", "")
        if isinstance(reflection, str):
            pass
        elif isinstance(reflection, dict):
            experience.positives = reflection.get("successes", [])
            experience.negatives = reflection.get("problems", [])
            experience.improvements = reflection.get("improvements", [])
        
        self._experience_store.append(experience)
        
        knowledge = experience.extract_knowledge()
        if knowledge:
            await self.add_knowledge(
                title=knowledge.title,
                content=knowledge.content,
                knowledge_type=knowledge.knowledge_type,
                tags=knowledge.tags,
                source_agent=knowledge.source_agent,
                source_task=knowledge.source_task,
                confidence=knowledge.confidence,
                metadata=knowledge.metadata
            )
        
        self._save_to_disk()
        
        logger.info(f"已记录经验: {experience.task_type} (成功: {experience.success})")
        return experience
    
    async def search(
        self,
        query: str,
        k: int = 5,
        knowledge_type: Optional[Union[KnowledgeType, str]] = None,
        agent_type: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """搜索相关知识"""
        results = []
        
        try:
            vector_results = await self._vector_store.search(query=query, k=k * 2)
            
            for result in vector_results:
                entry_id = result.get("id")
                if entry_id and entry_id in self._knowledge_store:
                    entry = self._knowledge_store[entry_id]
                    
                    if knowledge_type:
                        if isinstance(knowledge_type, str):
                            knowledge_type = KnowledgeType(knowledge_type)
                        if entry.knowledge_type != knowledge_type:
                            continue
                    
                    if tags and not any(t in entry.tags for t in tags):
                        continue
                    
                    if agent_type and agent_type not in entry.tags:
                        continue
                    
                    results.append({
                        "id": entry.knowledge_id,
                        "type": entry.knowledge_type.value,
                        "title": entry.title,
                        "content": entry.content,
                        "tags": entry.tags,
                        "confidence": entry.confidence,
                        "score": result.get("score", 0.0),
                        "usage_count": entry.usage_count,
                        "created_at": entry.created_at.isoformat()
                    })
                    
                    entry.usage_count += 1
                    entry.last_used_at = datetime.now()
            
            if not results:
                results = self._fallback_search(query, k, knowledge_type, tags)
            
            logger.debug(f"知识搜索 '{query}' 返回 {len(results)} 条结果")
            
        except Exception as e:
            logger.error(f"知识搜索失败: {e}")
            results = self._fallback_search(query, k, knowledge_type, tags)
        
        return results[:k]
    
    def _fallback_search(
        self,
        query: str,
        k: int,
        knowledge_type: Optional[KnowledgeType] = None,
        tags: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """备用搜索（基于关键词匹配）"""
        query_words = set(query.lower().split())
        
        results = []
        for entry in self._knowledge_store.values():
            if knowledge_type and entry.knowledge_type != knowledge_type:
                continue
            
            if tags and not any(t in entry.tags for t in tags):
                continue
            
            content_words = set(
                (entry.title + " " + entry.content + " " + " ".join(entry.tags)).lower().split()
            )
            match_score = len(query_words & content_words) / len(query_words) if query_words else 0
            
            if match_score > 0:
                results.append({
                    "id": entry.knowledge_id,
                    "type": entry.knowledge_type.value,
                    "title": entry.title,
                    "content": entry.content,
                    "tags": entry.tags,
                    "confidence": entry.confidence,
                    "score": match_score,
                    "usage_count": entry.usage_count,
                    "created_at": entry.created_at.isoformat()
                })
        
        results.sort(key=lambda x: (x["score"], x["usage_count"]), reverse=True)
        return results[:k]
    
    def get_by_id(self, knowledge_id: str) -> Optional[KnowledgeEntry]:
        """根据ID获取知识"""
        return self._knowledge_store.get(knowledge_id)
    
    def get_by_type(self, knowledge_type: KnowledgeType) -> List[KnowledgeEntry]:
        """根据类型获取知识"""
        ids = self._type_index.get(knowledge_type.value, [])
        return [self._knowledge_store[id] for id in ids if id in self._knowledge_store]
    
    def get_by_tag(self, tag: str) -> List[KnowledgeEntry]:
        """根据标签获取知识"""
        ids = self._tag_index.get(tag, [])
        return [self._knowledge_store[id] for id in ids if id in self._knowledge_store]
    
    def get_stats(self) -> Dict[str, Any]:
        """获取知识库统计"""
        type_counts = {}
        for type_key, ids in self._type_index.items():
            type_counts[type_key] = len(ids)
        
        return {
            "total_knowledge": len(self._knowledge_store),
            "total_experiences": len(self._experience_store),
            "knowledge_by_type": type_counts,
            "total_tags": len(self._tag_index),
            "top_tags": sorted(
                [(tag, len(ids)) for tag, ids in self._tag_index.items()],
                key=lambda x: x[1],
                reverse=True
            )[:10]
        }
    
    async def update_usefulness(
        self,
        knowledge_id: str,
        useful: bool,
        feedback: Optional[str] = None
    ):
        """更新知识的有用性评分"""
        if knowledge_id not in self._knowledge_store:
            return
        
        entry = self._knowledge_store[knowledge_id]
        
        if useful:
            entry.usefulness_score = min(1.0, entry.usefulness_score + 0.1)
        else:
            entry.usefulness_score = max(-1.0, entry.usefulness_score - 0.2)
        
        entry.updated_at = datetime.now()
        
        if feedback:
            entry.metadata.setdefault("feedback", []).append({
                "useful": useful,
                "feedback": feedback,
                "timestamp": datetime.now().isoformat()
            })
        
        self._save_to_disk()
        logger.debug(f"更新知识有用性: {knowledge_id}, 有用: {useful}, 评分: {entry.usefulness_score}")


_knowledge_base_instance: Optional[KnowledgeBase] = None


def get_knowledge_base(config: Optional[KnowledgeConfig] = None) -> KnowledgeBase:
    """获取知识库单例"""
    return KnowledgeBase(config)
