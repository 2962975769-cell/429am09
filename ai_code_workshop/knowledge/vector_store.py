"""向量存储模块"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from loguru import logger


@dataclass
class VectorSearchResult:
    """向量搜索结果"""
    id: str
    text: str
    score: float
    metadata: Dict[str, Any]


class VectorStore(ABC):
    """向量存储基类"""
    
    @abstractmethod
    async def add(
        self,
        id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """添加向量"""
        pass
    
    @abstractmethod
    async def add_batch(
        self,
        items: List[Dict[str, Any]]
    ) -> bool:
        """批量添加"""
        pass
    
    @abstractmethod
    async def search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[VectorSearchResult]:
        """搜索相似向量"""
        pass
    
    @abstractmethod
    async def delete(self, id: str) -> bool:
        """删除向量"""
        pass
    
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        pass


class InMemoryVectorStore(VectorStore):
    """内存向量存储（基于简单相似度）"""
    
    def __init__(self):
        self._documents: Dict[str, Dict[str, Any]] = {}
        self._word_index: Dict[str, List[str]] = {}
        logger.info("内存向量存储初始化完成")
    
    async def add(
        self,
        id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        import re
        
        self._documents[id] = {
            "id": id,
            "text": text,
            "metadata": metadata or {}
        }
        
        words = re.findall(r'\b\w+\b', text.lower())
        for word in words:
            if word not in self._word_index:
                self._word_index[word] = []
            if id not in self._word_index[word]:
                self._word_index[word].append(id)
        
        return True
    
    async def add_batch(
        self,
        items: List[Dict[str, Any]]
    ) -> bool:
        for item in items:
            await self.add(
                id=item.get("id", uuid4().hex),
                text=item.get("text", ""),
                metadata=item.get("metadata")
            )
        return True
    
    async def search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[VectorSearchResult]:
        import re
        
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        
        if not query_words:
            return []
        
        candidate_ids = set()
        for word in query_words:
            if word in self._word_index:
                candidate_ids.update(self._word_index[word])
        
        if not candidate_ids:
            candidate_ids = set(self._documents.keys())
        
        results = []
        for doc_id in candidate_ids:
            doc = self._documents[doc_id]
            doc_words = set(re.findall(r'\b\w+\b', doc["text"].lower()))
            
            if not doc_words:
                continue
            
            intersection = query_words & doc_words
            union = query_words | doc_words
            
            jaccard_similarity = len(intersection) / len(union) if union else 0
            
            if filter:
                metadata = doc.get("metadata", {})
                matches_filter = True
                for key, value in filter.items():
                    if metadata.get(key) != value:
                        matches_filter = False
                        break
                if not matches_filter:
                    continue
            
            results.append(VectorSearchResult(
                id=doc_id,
                text=doc["text"],
                score=jaccard_similarity,
                metadata=doc.get("metadata", {})
            ))
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:k]
    
    async def delete(self, id: str) -> bool:
        if id in self._documents:
            doc = self._documents[id]
            import re
            words = re.findall(r'\b\w+\b', doc["text"].lower())
            
            for word in words:
                if word in self._word_index and id in self._word_index[word]:
                    self._word_index[word].remove(id)
            
            del self._documents[id]
            return True
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            "type": "in_memory",
            "document_count": len(self._documents),
            "unique_words": len(self._word_index)
        }


class ChromaVectorStore(VectorStore):
    """ChromaDB向量存储"""
    
    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "ai_code_workshop",
        embedding_function: Optional[Any] = None
    ):
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise ImportError("请安装chromadb: pip install chromadb")
        
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        if embedding_function:
            self.embedding_function = embedding_function
        else:
            self.embedding_function = self._create_default_embedding()
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function
        )
        
        logger.info(f"ChromaDB向量存储初始化完成: {collection_name}")
    
    def _create_default_embedding(self):
        """创建默认的嵌入函数"""
        try:
            from chromadb.utils import embedding_functions
            
            try:
                return embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name="all-MiniLM-L6-v2"
                )
            except:
                pass
            
            try:
                return embedding_functions.OpenAIEmbeddingFunction(
                    model_name="text-embedding-ada-002"
                )
            except:
                pass
            
            return embedding_functions.DefaultEmbeddingFunction()
            
        except Exception as e:
            logger.warning(f"创建嵌入函数失败: {e}")
            return None
    
    async def add(
        self,
        id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        try:
            import chromadb
            
            self.collection.add(
                ids=[id],
                documents=[text],
                metadatas=[metadata or {}]
            )
            return True
        except Exception as e:
            logger.error(f"添加向量失败: {e}")
            return False
    
    async def add_batch(
        self,
        items: List[Dict[str, Any]]
    ) -> bool:
        if not items:
            return True
        
        try:
            ids = [item.get("id") for item in items]
            documents = [item.get("text", "") for item in items]
            metadatas = [item.get("metadata", {}) for item in items]
            
            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas
            )
            return True
        except Exception as e:
            logger.error(f"批量添加向量失败: {e}")
            return False
    
    async def search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[VectorSearchResult]:
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=k,
                where=filter
            )
            
            search_results = []
            
            ids = results.get("ids", [[]])[0]
            documents = results.get("documents", [[]])[0]
            distances = results.get("distances", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            
            for i in range(len(ids)):
                distance = distances[i] if i < len(distances) else 0
                score = 1.0 - min(1.0, distance)
                
                search_results.append(VectorSearchResult(
                    id=ids[i],
                    text=documents[i] if i < len(documents) else "",
                    score=score,
                    metadata=metadatas[i] if i < len(metadatas) else {}
                ))
            
            return search_results
            
        except Exception as e:
            logger.error(f"向量搜索失败: {e}")
            return []
    
    async def delete(self, id: str) -> bool:
        try:
            self.collection.delete(ids=[id])
            return True
        except Exception as e:
            logger.error(f"删除向量失败: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        try:
            count = self.collection.count()
            return {
                "type": "chromadb",
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": self.persist_directory
            }
        except Exception as e:
            logger.error(f"获取统计信息失败: {e}")
            return {"type": "chromadb", "error": str(e)}
