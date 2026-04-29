"""技术调研智能体"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from loguru import logger

from ai_code_workshop.agents.base_agent import (
    BaseAgent,
    AgentConfig,
    AgentCapability
)
from ai_code_workshop.utils.llm_client import ChatMessage


@dataclass
class ResearchFinding:
    """调研发现"""
    title: str
    content: str
    source: Optional[str] = None
    confidence: float = 0.8
    categories: List[str] = field(default_factory=list)
    related_technologies: List[str] = field(default_factory=list)


@dataclass
class TechnologyAssessment:
    """技术评估"""
    technology: str
    description: str
    pros: List[str] = field(default_factory=list)
    cons: List[str] = field(default_factory=list)
    use_cases: List[str] = field(default_factory=list)
    alternatives: List[str] = field(default_factory=list)
    maturity: str = "unknown"  # emerging, growing, mature, declining
    community_activity: str = "unknown"  # low, medium, high
    learning_curve: str = "medium"  # easy, medium, hard
    overall_score: float = 0.5


@dataclass
class ResearchReport:
    """调研报告"""
    query: str
    summary: str = ""
    
    key_findings: List[ResearchFinding] = field(default_factory=list)
    technology_assessments: List[TechnologyAssessment] = field(default_factory=list)
    
    recommended_approach: str = ""
    recommended_technologies: List[str] = field(default_factory=list)
    
    risks: List[str] = field(default_factory=list)
    next_steps: List[str] = field(default_factory=list)
    
    confidence: float = 0.7
    research_depth: str = "medium"  # light, medium, deep
    
    created_at: datetime = field(default_factory=datetime.now)


class ResearchAgent(BaseAgent):
    """技术调研智能体"""
    
    def __init__(
        self,
        name: str = "Researcher",
        llm_client=None,
        knowledge_base=None
    ):
        config = AgentConfig(
            name=name,
            role="researcher",
            description="负责技术调研、最佳实践分析和技术选型建议",
            system_prompt=self._get_system_prompt(),
            max_iterations=3,
            enable_knowledge_retrieval=True,
            enable_reflection=True
        )
        
        super().__init__(config, llm_client, knowledge_base)
    
    def _get_system_prompt(self) -> str:
        return """你是一个资深的技术研究员，擅长进行深入的技术调研和分析。

你的核心能力：
1. 分析用户需求，确定需要调研的技术领域
2. 评估各种技术方案的优劣
3. 提供基于证据的技术选型建议
4. 识别潜在的技术风险和挑战
5. 推荐最佳实践和设计模式

调研原则：
- 保持客观中立，不偏向特定技术
- 考虑技术的成熟度、社区支持、学习曲线
- 评估与现有技术栈的兼容性
- 考虑长期维护成本
- 提供多个备选方案供选择

输出要求：
- 结构化的调研报告
- 清晰的技术评估
- 具体的推荐建议
- 风险提示和应对措施"""
    
    def _setup_capabilities(self):
        self.capabilities = [
            AgentCapability(
                name="technical_research",
                description="进行技术调研和分析",
                input_types=["query", "requirements"],
                output_types=["research_report", "technology_assessment"],
                confidence=0.9,
                tags=["research", "analysis", "technology"]
            ),
            AgentCapability(
                name="technology_selection",
                description="进行技术选型评估",
                input_types=["requirements", "technologies"],
                output_types=["selection_recommendation", "comparison"],
                confidence=0.85,
                tags=["selection", "evaluation", "comparison"]
            ),
            AgentCapability(
                name="best_practice_research",
                description="研究最佳实践和设计模式",
                input_types=["domain", "problem"],
                output_types=["best_practices", "patterns"],
                confidence=0.85,
                tags=["best_practices", "patterns", "architecture"]
            )
        ]
    
    async def _execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行调研任务"""
        task_type = task.get("task_type", "research")
        
        if task_type == "technology_selection":
            return await self._do_technology_selection(task)
        elif task_type == "best_practice_research":
            return await self._do_best_practice_research(task)
        else:
            return await self._do_general_research(task)
    
    async def _do_general_research(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行通用调研"""
        query = task.get("query", task.get("description", ""))
        context = task.get("context", "")
        depth = task.get("depth", "medium")
        
        if not query:
            return {
                "success": False,
                "error": "没有提供调研查询",
                "agent": self.config.name
            }
        
        research_prompt = self._build_research_prompt(query, context, depth)
        
        response = await self._chat_with_llm(research_prompt)
        
        report = self._parse_research_response(response, query, depth)
        
        await self._save_research_to_knowledge(report)
        
        return {
            "success": True,
            "output": {
                "report": {
                    "query": report.query,
                    "summary": report.summary,
                    "key_findings": [
                        {"title": f.title, "content": f.content, "confidence": f.confidence}
                        for f in report.key_findings
                    ],
                    "technology_assessments": [
                        {
                            "technology": t.technology,
                            "pros": t.pros,
                            "cons": t.cons,
                            "overall_score": t.overall_score
                        }
                        for t in report.technology_assessments
                    ],
                    "recommended_approach": report.recommended_approach,
                    "recommended_technologies": report.recommended_technologies,
                    "risks": report.risks,
                    "next_steps": report.next_steps,
                    "confidence": report.confidence
                }
            },
            "confidence": report.confidence,
            "agent": self.config.name
        }
    
    def _build_research_prompt(self, query: str, context: str, depth: str) -> str:
        """构建调研提示"""
        prompt = f"""请进行技术调研，回答以下问题：

**调研主题：**
{query}
"""
        
        if context:
            prompt += f"""
**上下文信息：**
{context}
"""
        
        if depth == "deep":
            prompt += """
**调研深度：** 深度调研

请提供：
1. 详细的技术分析
2. 多种技术方案的全面比较
3. 实际案例分析
4. 长期技术趋势预测
"""
        elif depth == "light":
            prompt += """
**调研深度：** 简要调研

请提供：
1. 核心技术要点
2. 主要方案概览
3. 快速推荐建议
"""
        
        prompt += """

**请以JSON格式输出调研报告：**
{
    "summary": "调研总结",
    "key_findings": [
        {
            "title": "发现标题",
            "content": "详细内容",
            "confidence": 0.9,
            "categories": ["分类1", "分类2"]
        }
    ],
    "technology_assessments": [
        {
            "technology": "技术名称",
            "description": "技术描述",
            "pros": ["优点1", "优点2"],
            "cons": ["缺点1", "缺点2"],
            "use_cases": ["适用场景1"],
            "alternatives": ["替代方案1"],
            "maturity": "mature",
            "learning_curve": "medium",
            "overall_score": 0.8
        }
    ],
    "recommended_approach": "推荐的技术方案",
    "recommended_technologies": ["技术1", "技术2"],
    "risks": ["风险1", "风险2"],
    "next_steps": ["下一步1", "下一步2"],
    "confidence": 0.85
}
"""
        
        return prompt
    
    def _parse_research_response(self, response: str, query: str, depth: str) -> ResearchReport:
        """解析调研响应"""
        from ai_code_workshop.utils.helpers import parse_json_response
        
        report = ResearchReport(query=query, research_depth=depth)
        
        parsed, error = parse_json_response(response)
        
        if parsed:
            report.summary = parsed.get("summary", "")
            report.recommended_approach = parsed.get("recommended_approach", "")
            report.recommended_technologies = parsed.get("recommended_technologies", [])
            report.risks = parsed.get("risks", [])
            report.next_steps = parsed.get("next_steps", [])
            report.confidence = parsed.get("confidence", 0.7)
            
            for finding_data in parsed.get("key_findings", []):
                finding = ResearchFinding(
                    title=finding_data.get("title", "未命名发现"),
                    content=finding_data.get("content", ""),
                    confidence=finding_data.get("confidence", 0.8),
                    categories=finding_data.get("categories", [])
                )
                report.key_findings.append(finding)
            
            for tech_data in parsed.get("technology_assessments", []):
                assessment = TechnologyAssessment(
                    technology=tech_data.get("technology", "未知技术"),
                    description=tech_data.get("description", ""),
                    pros=tech_data.get("pros", []),
                    cons=tech_data.get("cons", []),
                    use_cases=tech_data.get("use_cases", []),
                    alternatives=tech_data.get("alternatives", []),
                    maturity=tech_data.get("maturity", "unknown"),
                    learning_curve=tech_data.get("learning_curve", "medium"),
                    overall_score=tech_data.get("overall_score", 0.5)
                )
                report.technology_assessments.append(assessment)
        else:
            report.summary = response[:500]
            report.confidence = 0.5
        
        return report
    
    async def _do_technology_selection(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行技术选型"""
        requirements = task.get("requirements", "")
        candidates = task.get("candidates", [])
        
        prompt = f"""请根据以下需求评估技术方案：

**需求：**
{requirements}

**候选技术：**
{', '.join(candidates) if candidates else '请根据需求推荐合适的技术'}

请分析每种技术的优缺点、适用场景，并给出最终推荐。"""
        
        response = await self._chat_with_llm(prompt)
        
        return {
            "success": True,
            "output": {
                "analysis": response,
                "requirements": requirements,
                "candidates": candidates
            },
            "confidence": 0.75,
            "agent": self.config.name
        }
    
    async def _do_best_practice_research(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行最佳实践调研"""
        domain = task.get("domain", "")
        problem = task.get("problem", "")
        
        prompt = f"""请研究以下领域的最佳实践：

**领域：** {domain}

**具体问题：** {problem}

请提供：
1. 相关的设计模式
2. 行业最佳实践
3. 常见陷阱和规避方法
4. 推荐的实现方式"""
        
        response = await self._chat_with_llm(prompt)
        
        return {
            "success": True,
            "output": {
                "best_practices": response,
                "domain": domain,
                "problem": problem
            },
            "confidence": 0.8,
            "agent": self.config.name
        }
    
    async def _save_research_to_knowledge(self, report: ResearchReport):
        """将调研结果保存到知识库"""
        try:
            for finding in report.key_findings:
                if len(finding.content) > 50:
                    await self.knowledge_base.add_knowledge(
                        title=f"调研发现: {finding.title}",
                        content=finding.content,
                        knowledge_type=self.knowledge_base.knowledge_types.BEST_PRACTICE if hasattr(self.knowledge_base.knowledge_types, 'BEST_PRACTICE') else "best_practice",
                        tags=finding.categories + ["research", "finding"],
                        source_agent=self.config.name,
                        confidence=finding.confidence
                    )
            
            if report.recommended_approach and len(report.recommended_approach) > 50:
                await self.knowledge_base.add_knowledge(
                    title=f"技术方案推荐: {report.query[:50]}",
                    content=report.recommended_approach,
                    knowledge_type="best_practice",
                    tags=["recommendation", "technology"] + report.recommended_technologies,
                    source_agent=self.config.name,
                    confidence=report.confidence
                )
            
            logger.debug(f"已将调研结果保存到知识库")
            
        except Exception as e:
            logger.warning(f"保存调研结果到知识库失败: {e}")
