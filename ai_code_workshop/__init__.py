"""自进化AI代码工坊 - 基于多智能体协作的智能编程系统"""

__version__ = "1.0.0"
__author__ = "AI Code Workshop Team"

from ai_code_workshop.core.orchestrator import Orchestrator
from ai_code_workshop.core.workflow import WorkflowManager
from ai_code_workshop.knowledge.knowledge_base import KnowledgeBase
from ai_code_workshop.reflection.reflection_engine import ReflectionEngine

__all__ = [
    "Orchestrator",
    "WorkflowManager", 
    "KnowledgeBase",
    "ReflectionEngine"
]
