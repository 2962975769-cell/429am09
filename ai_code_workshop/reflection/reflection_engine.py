"""反思引擎 - 实现自我进化的核心模块"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union
from uuid import uuid4

from loguru import logger

from ai_code_workshop.utils.config import ReflectionConfig, get_config
from ai_code_workshop.utils.llm_client import LLMClient, ChatMessage, get_llm_client
from ai_code_workshop.knowledge.knowledge_base import (
    KnowledgeBase,
    KnowledgeEntry,
    KnowledgeType,
    get_knowledge_base
)


class ReflectionDepth(Enum):
    """反思深度"""
    LIGHT = "light"
    NORMAL = "normal"
    DEEP = "deep"


@dataclass
class ReflectionResult:
    """反思结果"""
    reflection_id: str = field(default_factory=lambda: uuid4().hex)
    
    success_analysis: List[str] = field(default_factory=list)
    problem_analysis: List[str] = field(default_factory=list)
    improvement_suggestions: List[str] = field(default_factory=list)
    
    knowledge_to_extract: List[Dict[str, Any]] = field(default_factory=list)
    principles_to_update: List[Dict[str, Any]] = field(default_factory=list)
    
    confidence: float = 0.0
    overall_assessment: str = ""
    
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ImprovementPlan:
    """改进计划"""
    plan_id: str = field(default_factory=lambda: uuid4().hex)
    
    task_type: str = ""
    current_strategy: str = ""
    
    identified_weaknesses: List[str] = field(default_factory=list)
    proposed_improvements: List[Dict[str, Any]] = field(default_factory=list)
    
    priority_actions: List[Dict[str, Any]] = field(default_factory=list)
    
    estimated_improvement: float = 0.0
    
    created_at: datetime = field(default_factory=datetime.now)


class ReflectionEngine:
    """反思引擎"""
    
    _instance: Optional["ReflectionEngine"] = None
    
    def __new__(cls, config: Optional[ReflectionConfig] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(
        self,
        config: Optional[ReflectionConfig] = None,
        llm_client: Optional[LLMClient] = None,
        knowledge_base: Optional[KnowledgeBase] = None
    ):
        if self._initialized:
            return
        
        self.config = config or get_config().reflection
        self.llm_client = llm_client or get_llm_client()
        self.knowledge_base = knowledge_base or get_knowledge_base()
        
        self._reflection_history: List[ReflectionResult] = []
        self._improvement_plans: List[ImprovementPlan] = []
        
        self._principles: Dict[str, Dict[str, Any]] = {}
        
        self._load_principles()
        
        self._initialized = True
        logger.info("反思引擎初始化完成")
    
    def _load_principles(self):
        """加载优化原则"""
        default_principles = {
            "code_generation": {
                "name": "代码生成原则",
                "version": "1.0.0",
                "principles": [
                    "始终使用类型注解提高代码可读性",
                    "编写清晰的文档字符串",
                    "遵循SOLID原则",
                    "使用有意义的变量和函数命名",
                    "保持函数单一职责"
                ],
                "created_at": datetime.now().isoformat()
            },
            "code_review": {
                "name": "代码审查原则",
                "version": "1.0.0",
                "principles": [
                    "检查代码安全性",
                    "验证边界条件处理",
                    "确保异常处理完整",
                    "检查性能问题",
                    "评估代码可维护性"
                ],
                "created_at": datetime.now().isoformat()
            },
            "research": {
                "name": "技术调研原则",
                "version": "1.0.0",
                "principles": [
                    "评估技术成熟度",
                    "考虑社区活跃度",
                    "分析学习曲线",
                    "评估与现有技术栈的兼容性",
                    "考虑长期维护成本"
                ],
                "created_at": datetime.now().isoformat()
            },
            "general": {
                "name": "通用原则",
                "version": "1.0.0",
                "principles": [
                    "优先考虑简单性",
                    "为未来变化而设计",
                    "持续重构保持代码清洁",
                    "编写可测试的代码",
                    "关注用户体验"
                ],
                "created_at": datetime.now().isoformat()
            }
        }
        
        for key, principle in default_principles.items():
            if key not in self._principles:
                self._principles[key] = principle
    
    async def reflect(
        self,
        task_context: Dict[str, Any],
        execution_result: Dict[str, Any],
        depth: ReflectionDepth = ReflectionDepth.NORMAL,
        user_feedback: Optional[str] = None
    ) -> ReflectionResult:
        """
        执行反思
        
        Args:
            task_context: 任务上下文
            execution_result: 执行结果
            depth: 反思深度
            user_feedback: 用户反馈
        
        Returns:
            反思结果
        """
        logger.info(f"开始反思，深度: {depth.value}")
        
        task_description = task_context.get("description", task_context.get("name", "未命名任务"))
        task_type = task_context.get("task_type", "generic")
        agent_name = task_context.get("agent", "unknown")
        
        success = execution_result.get("success", False)
        output = execution_result.get("output", "")
        error = execution_result.get("error")
        
        reflection_prompt = self._build_reflection_prompt(
            task_description=task_description,
            task_type=task_type,
            agent_name=agent_name,
            success=success,
            output=output,
            error=error,
            user_feedback=user_feedback,
            depth=depth
        )
        
        messages = [
            ChatMessage(
                role="system",
                content=self._get_reflection_system_prompt()
            ),
            ChatMessage(
                role="user",
                content=reflection_prompt
            )
        ]
        
        try:
            response = await self.llm_client.chat(
                messages,
                temperature=0.3,
                max_tokens=4096
            )
            
            result = self._parse_reflection_response(response.content, task_type)
            
            await self._process_reflection_result(result, task_context, execution_result)
            
            self._reflection_history.append(result)
            
            logger.info(f"反思完成，发现 {len(result.problem_analysis)} 个问题，{len(result.improvement_suggestions)} 条改进建议")
            
            return result
            
        except Exception as e:
            logger.error(f"反思过程出错: {e}")
            return ReflectionResult(
                overall_assessment=f"反思过程出错: {e}",
                confidence=0.0
            )
    
    def _get_reflection_system_prompt(self) -> str:
        """获取反思系统提示"""
        return """你是一个经验丰富的技术反思专家，负责分析AI系统的执行过程并提出改进建议。

你的核心职责：
1. 客观分析执行过程中的成功和失败
2. 识别可以改进的模式和问题
3. 提取可以沉淀为知识的经验教训
4. 提出具体、可操作的改进建议

分析原则：
- 保持客观，不偏袒任何一方
- 关注根本原因，而非表面现象
- 提出的建议必须具体、可执行
- 考虑长期影响，而不仅仅是短期修复

请用JSON格式输出你的分析结果。"""
    
    def _build_reflection_prompt(
        self,
        task_description: str,
        task_type: str,
        agent_name: str,
        success: bool,
        output: Any,
        error: Optional[str],
        user_feedback: Optional[str],
        depth: ReflectionDepth
    ) -> str:
        """构建反思提示"""
        output_str = str(output)[:2000] if output else "无输出"
        
        prompt = f"""请分析以下任务执行过程：

**任务信息：**
- 任务类型: {task_type}
- 任务描述: {task_description}
- 执行智能体: {agent_name}
- 执行结果: {'成功' if success else '失败'}

**执行输出：**
{output_str}

**错误信息：**
{error if error else '无'}
"""
        
        if user_feedback:
            prompt += f"""
**用户反馈：**
{user_feedback}
"""
        
        current_principles = self._principles.get(task_type, self._principles.get("general", {}))
        if current_principles:
            principles_text = "\n".join([f"- {p}" for p in current_principles.get("principles", [])])
            prompt += f"""
**相关优化原则：**
{principles_text}
"""
        
        if depth == ReflectionDepth.DEEP:
            prompt += """
请进行深度分析，包括：
1. 识别成功的根本原因
2. 分析失败的根源问题
3. 找出潜在的系统性问题
4. 提出长期改进策略
"""
        elif depth == ReflectionDepth.LIGHT:
            prompt += """
请进行简要分析，重点关注：
1. 主要的成功因素
2. 关键的问题点
3. 最紧迫的改进建议
"""
        
        prompt += """

**请以JSON格式输出你的分析：**
{
    "success_analysis": ["成功因素1", "成功因素2"],
    "problem_analysis": ["问题1", "问题2"],
    "improvement_suggestions": ["改进建议1", "改进建议2"],
    "knowledge_to_extract": [
        {
            "type": "best_practice" 或 "lesson_learned" 或 "code_pattern",
            "title": "知识标题",
            "content": "详细内容",
            "tags": ["标签1", "标签2"]
        }
    ],
    "principles_to_update": [
        {
            "action": "add" 或 "modify" 或 "remove",
            "principle": "原则内容",
            "reason": "修改原因"
        }
    ],
    "overall_assessment": "整体评估总结",
    "confidence": 0.85
}
"""
        
        return prompt
    
    def _parse_reflection_response(
        self, 
        response: str, 
        task_type: str
    ) -> ReflectionResult:
        """解析反思响应"""
        from ai_code_workshop.utils.helpers import parse_json_response, safe_json_loads
        
        result = ReflectionResult()
        
        parsed, error = parse_json_response(response)
        
        if parsed:
            result.success_analysis = parsed.get("success_analysis", [])
            result.problem_analysis = parsed.get("problem_analysis", [])
            result.improvement_suggestions = parsed.get("improvement_suggestions", [])
            result.knowledge_to_extract = parsed.get("knowledge_to_extract", [])
            result.principles_to_update = parsed.get("principles_to_update", [])
            result.overall_assessment = parsed.get("overall_assessment", "")
            result.confidence = parsed.get("confidence", 0.7)
        else:
            result.overall_assessment = response
            result.confidence = 0.5
        
        return result
    
    async def _process_reflection_result(
        self,
        result: ReflectionResult,
        task_context: Dict[str, Any],
        execution_result: Dict[str, Any]
    ):
        """处理反思结果"""
        task_type = task_context.get("task_type", "generic")
        agent_name = task_context.get("agent", "unknown")
        
        for knowledge_data in result.knowledge_to_extract:
            try:
                knowledge_type_map = {
                    "best_practice": KnowledgeType.BEST_PRACTICE,
                    "lesson_learned": KnowledgeType.LESSON_LEARNED,
                    "code_pattern": KnowledgeType.CODE_PATTERN,
                    "error_pattern": KnowledgeType.ERROR_PATTERN,
                    "design_pattern": KnowledgeType.DESIGN_PATTERN
                }
                
                knowledge_type = knowledge_type_map.get(
                    knowledge_data.get("type", "experience"),
                    KnowledgeType.EXPERIENCE
                )
                
                await self.knowledge_base.add_knowledge(
                    title=knowledge_data.get("title", "从反思中提取的知识"),
                    content=knowledge_data.get("content", ""),
                    knowledge_type=knowledge_type,
                    tags=knowledge_data.get("tags", [task_type, agent_name]),
                    source_agent=agent_name,
                    source_task=task_context.get("description", "")[:100],
                    confidence=result.confidence
                )
                
                logger.info(f"从反思中提取知识: {knowledge_data.get('title')}")
                
            except Exception as e:
                logger.warning(f"提取知识失败: {e}")
        
        for principle_update in result.principles_to_update:
            try:
                action = principle_update.get("action")
                principle = principle_update.get("principle")
                reason = principle_update.get("reason", "")
                
                if task_type not in self._principles:
                    self._principles[task_type] = {
                        "name": f"{task_type}原则",
                        "version": "1.0.0",
                        "principles": [],
                        "created_at": datetime.now().isoformat()
                    }
                
                principles_list = self._principles[task_type].setdefault("principles", [])
                
                if action == "add":
                    if principle and principle not in principles_list:
                        principles_list.append(principle)
                        self._principles[task_type]["version"] = self._increment_version(
                            self._principles[task_type]["version"]
                        )
                        logger.info(f"添加新原则到 {task_type}: {principle}")
                
                elif action == "modify":
                    for i, p in enumerate(principles_list):
                        if principle in p or p in principle:
                            principles_list[i] = principle
                            self._principles[task_type]["version"] = self._increment_version(
                                self._principles[task_type]["version"]
                            )
                            logger.info(f"修改原则: {p} -> {principle}")
                            break
                
                elif action == "remove":
                    if principle in principles_list:
                        principles_list.remove(principle)
                        self._principles[task_type]["version"] = self._increment_version(
                            self._principles[task_type]["version"]
                        )
                        logger.info(f"移除原则: {principle}")
                        
            except Exception as e:
                logger.warning(f"更新原则失败: {e}")
    
    def _increment_version(self, version: str) -> str:
        """递增版本号"""
        parts = version.split(".")
        if len(parts) >= 3:
            try:
                major = int(parts[0])
                minor = int(parts[1])
                patch = int(parts[2])
                return f"{major}.{minor}.{patch + 1}"
            except:
                pass
        return version
    
    async def generate_improvement_plan(
        self,
        task_type: str,
        recent_results: List[Dict[str, Any]]
    ) -> ImprovementPlan:
        """
        生成改进计划
        
        Args:
            task_type: 任务类型
            recent_results: 最近的执行结果
        
        Returns:
            改进计划
        """
        if not recent_results:
            return ImprovementPlan(
                task_type=task_type,
                current_strategy="无历史数据",
                identified_weaknesses=[],
                proposed_improvements=[]
            )
        
        successes = [r for r in recent_results if r.get("success")]
        failures = [r for r in recent_results if not r.get("success")]
        
        success_rate = len(successes) / len(recent_results) if recent_results else 0.0
        
        problems = []
        for failure in failures:
            error = failure.get("error", "未知错误")
            if error not in problems:
                problems.append(error)
        
        current_principles = self._principles.get(
            task_type, 
            self._principles.get("general", {})
        )
        
        plan = ImprovementPlan(
            task_type=task_type,
            current_strategy=f"成功率: {success_rate:.2%}",
            identified_weaknesses=problems,
            proposed_improvements=[
                {
                    "area": "原则优化",
                    "current": current_principles.get("principles", [])[:3],
                    "suggestion": "根据执行历史更新优化原则"
                }
            ]
        )
        
        if success_rate < 0.7:
            plan.priority_actions.append({
                "priority": "high",
                "action": "分析失败模式",
                "description": f"成功率仅为 {success_rate:.2%}，需要深入分析失败原因"
            })
        
        self._improvement_plans.append(plan)
        
        return plan
    
    def get_principles(self, task_type: Optional[str] = None) -> Dict[str, Any]:
        """获取优化原则"""
        if task_type:
            return self._principles.get(task_type, self._principles.get("general", {}))
        return self._principles.copy()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取反思引擎统计"""
        return {
            "total_reflections": len(self._reflection_history),
            "total_improvement_plans": len(self._improvement_plans),
            "active_principles": len(self._principles),
            "principle_types": list(self._principles.keys())
        }


_reflection_engine_instance: Optional[ReflectionEngine] = None


def get_reflection_engine(
    config: Optional[ReflectionConfig] = None,
    llm_client: Optional[LLMClient] = None,
    knowledge_base: Optional[KnowledgeBase] = None
) -> ReflectionEngine:
    """获取反思引擎单例"""
    return ReflectionEngine(config, llm_client, knowledge_base)
