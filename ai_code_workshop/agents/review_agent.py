"""质量审查智能体 - 重构后的版本，使用模块化架构

这个版本整合了：
- AST静态分析
- 规则引擎
- 独立的审查器模块（安全、性能、质量、合规）
- LLM增强分析
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from ai_code_workshop.agents.base_agent import (
    BaseAgent,
    AgentConfig,
    AgentCapability
)
from ai_code_workshop.utils.llm_client import LLMClient, ChatMessage, get_llm_client
from ai_code_workshop.utils.helpers import parse_json_response

from ai_code_workshop.agents.review.base_reviewer import (
    BaseReviewer,
    CompositeReviewer,
    ReviewContext,
    ReviewReport,
    ReviewIssue,
    ReviewFinding
)
from ai_code_workshop.agents.review.ast_analyzer import (
    ASTAnalyzer,
    CodeStructure,
    FunctionInfo,
    ClassInfo,
    get_ast_analyzer
)
from ai_code_workshop.agents.review.rule_engine import (
    RuleEngine,
    RuleMatch,
    RuleCategory,
    RuleSeverity,
    get_rule_engine
)
from ai_code_workshop.agents.review.security_reviewer import SecurityReviewer
from ai_code_workshop.agents.review.performance_reviewer import PerformanceReviewer
from ai_code_workshop.agents.review.quality_reviewer import QualityReviewer
from ai_code_workshop.agents.review.compliance_reviewer import ComplianceReviewer


class IssueSeverity(Enum):
    """问题严重程度"""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class IssueCategory(Enum):
    """问题类别"""
    SECURITY = "security"
    PERFORMANCE = "performance"
    CORRECTNESS = "correctness"
    STYLE = "style"
    DOCUMENTATION = "documentation"
    MAINTAINABILITY = "maintainability"
    BEST_PRACTICE = "best_practice"
    COMPATIBILITY = "compatibility"


@dataclass
class CodeIssue:
    """代码问题"""
    issue_id: str = field(default_factory=lambda: f"issue_{datetime.now().strftime('%Y%m%d%H%M%S')}_{id(datetime.now())}")
    
    severity: IssueSeverity = IssueSeverity.MEDIUM
    category: IssueCategory = IssueCategory.BEST_PRACTICE
    
    title: str = ""
    description: str = ""
    
    location: Optional[str] = None
    line_number: Optional[int] = None
    code_snippet: Optional[str] = None
    
    suggested_fix: str = ""
    fix_code: Optional[str] = None
    
    references: List[str] = field(default_factory=list)
    
    confidence: float = 0.8
    auto_fixable: bool = False
    
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ReviewResult:
    """审查结果"""
    success: bool = True
    
    total_issues: int = 0
    critical_issues: int = 0
    high_issues: int = 0
    medium_issues: int = 0
    low_issues: int = 0
    
    issues: List[CodeIssue] = field(default_factory=list)
    
    code_quality_score: float = 0.0
    security_score: float = 0.0
    performance_score: float = 0.0
    maintainability_score: float = 0.0
    
    summary: str = ""
    recommendations: List[str] = field(default_factory=list)
    positive_findings: List[str] = field(default_factory=list)
    
    confidence: float = 0.7
    error: Optional[str] = None


@dataclass
class CodeMetrics:
    """代码度量"""
    lines_of_code: int = 0
    comment_lines: int = 0
    blank_lines: int = 0
    
    functions_count: int = 0
    classes_count: int = 0
    modules_count: int = 0
    
    average_function_length: float = 0.0
    cyclomatic_complexity: float = 0.0
    
    import_count: int = 0
    external_dependencies: List[str] = field(default_factory=list)


class ReviewAgent(BaseAgent):
    """质量审查智能体 - 重构后的模块化版本
    
    这个版本使用组合模式整合多个专门的审查器：
    - SecurityReviewer: 安全审查
    - PerformanceReviewer: 性能审查
    - QualityReviewer: 代码质量审查
    - ComplianceReviewer: 合规审查
    
    同时结合：
    - AST静态分析
    - 规则引擎
    - LLM增强分析
    """
    
    def __init__(
        self,
        name: str = "Reviewer",
        llm_client: Optional[LLMClient] = None,
        knowledge_base=None,
        ast_analyzer: Optional[ASTAnalyzer] = None,
        rule_engine: Optional[RuleEngine] = None
    ):
        config = AgentConfig(
            name=name,
            role="reviewer",
            description="负责代码质量审查、安全扫描和最佳实践检查",
            system_prompt=self._get_system_prompt(),
            max_iterations=3,
            enable_knowledge_retrieval=True,
            enable_reflection=True,
            temperature=0.3
        )
        
        super().__init__(config, llm_client, knowledge_base)
        
        self.llm_client = llm_client or get_llm_client()
        self.ast_analyzer = ast_analyzer or get_ast_analyzer()
        self.rule_engine = rule_engine or get_rule_engine()
        
        self._composite_reviewer = CompositeReviewer()
        
        self._security_reviewer = SecurityReviewer(
            ast_analyzer=self.ast_analyzer,
            rule_engine=self.rule_engine,
            llm_client=self.llm_client
        )
        
        self._performance_reviewer = PerformanceReviewer(
            ast_analyzer=self.ast_analyzer,
            rule_engine=self.rule_engine,
            llm_client=self.llm_client
        )
        
        self._quality_reviewer = QualityReviewer(
            ast_analyzer=self.ast_analyzer,
            rule_engine=self.rule_engine,
            llm_client=self.llm_client
        )
        
        self._compliance_reviewer = ComplianceReviewer(
            ast_analyzer=self.ast_analyzer,
            rule_engine=self.rule_engine,
            llm_client=self.llm_client
        )
        
        self._composite_reviewer.add_reviewer(self._security_reviewer)
        self._composite_reviewer.add_reviewer(self._performance_reviewer)
        self._composite_reviewer.add_reviewer(self._quality_reviewer)
        self._composite_reviewer.add_reviewer(self._compliance_reviewer)
        
        self._enable_static_analysis = True
        self._enable_rule_engine = True
        self._enable_llm_analysis = True
        self._enable_composite_review = True
        
        self.review_history: List[Dict[str, Any]] = []
        
        logger.info(f"审查智能体初始化完成，整合了 {len(self._composite_reviewer._reviewers)} 个审查器")
    
    def _get_system_prompt(self) -> str:
        return """你是一个资深的代码审查专家，擅长发现代码中的问题并提出改进建议。

你的核心能力：
1. 识别代码中的安全漏洞和风险
2. 发现性能瓶颈和优化机会
3. 检查代码逻辑的正确性
4. 评估代码的可维护性和可读性
5. 确保代码符合最佳实践和编码规范
6. 审查文档的完整性和准确性

审查原则：
- 安全第一：优先发现高风险的安全问题
- 实用性：提出的建议必须具体且可执行
- 建设性：以帮助改进的态度进行审查
- 全面性：覆盖功能、性能、安全、可维护性等多个维度
- 优先级：区分问题的严重程度，聚焦高优先级问题

你将结合：
- 静态代码分析（AST解析）
- 规则引擎检查
- 多个专门的审查器模块
- LLM增强分析

输出要求：
- 清晰的问题分类和严重程度
- 具体的位置信息和代码片段
- 详细的问题描述和影响分析
- 可行的修复建议和示例代码
- 整体质量评分和改进建议"""
    
    def _setup_capabilities(self):
        self.capabilities = [
            AgentCapability(
                name="security_review",
                description="审查代码安全性",
                input_types=["code", "requirements"],
                output_types=["security_issues", "vulnerabilities"],
                confidence=0.95,
                tags=["security", "review", "vulnerability"]
            ),
            AgentCapability(
                name="code_quality_review",
                description="审查代码质量",
                input_types=["code", "architecture"],
                output_types=["quality_issues", "improvements"],
                confidence=0.95,
                tags=["quality", "review", "maintainability"]
            ),
            AgentCapability(
                name="performance_review",
                description="审查代码性能",
                input_types=["code", "performance_requirements"],
                output_types=["performance_issues", "optimizations"],
                confidence=0.9,
                tags=["performance", "review", "optimization"]
            ),
            AgentCapability(
                name="compliance_review",
                description="审查代码合规性",
                input_types=["code", "standards"],
                output_types=["compliance_issues", "recommendations"],
                confidence=0.9,
                tags=["compliance", "standards", "review"]
            ),
            AgentCapability(
                name="static_analysis",
                description="静态代码分析",
                input_types=["code"],
                output_types=["analysis_report", "metrics"],
                confidence=0.95,
                tags=["static_analysis", "ast", "metrics"]
            )
        ]
    
    async def _execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行审查任务"""
        task_type = task.get("task_type", "code_review")
        
        if task_type == "security_review":
            return await self._do_security_review(task)
        elif task_type == "performance_review":
            return await self._do_performance_review(task)
        elif task_type == "compliance_review":
            return await self._do_compliance_review(task)
        elif task_type == "static_analysis":
            return await self._do_static_analysis(task)
        else:
            return await self._do_complete_review(task)
    
    async def _do_complete_review(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行完整审查（使用模块化架构）"""
        code = task.get("code", "")
        requirements = task.get("requirements", "")
        context_info = task.get("context", {})
        filename = task.get("filename", "<string>")
        
        if not code:
            return {
                "success": False,
                "error": "没有提供待审查的代码",
                "agent": self.config.name
            }
        
        review_context = ReviewContext(
            source_code=code,
            filename=filename,
            requirements=requirements,
            context_info=context_info,
            user_config={}
        )
        
        all_issues: List[ReviewIssue] = []
        all_findings: List[ReviewFinding] = []
        all_recommendations: List[str] = []
        scores: Dict[str, float] = {}
        
        if self._enable_static_analysis:
            static_result = await self._run_static_analysis(review_context)
            all_issues.extend(static_result.get("issues", []))
            all_recommendations.extend(static_result.get("recommendations", []))
        
        if self._enable_rule_engine:
            rule_result = await self._run_rule_engine(review_context)
            all_issues.extend(rule_result.get("issues", []))
        
        if self._enable_composite_review:
            composite_report = await self._composite_reviewer.review(review_context)
            all_issues.extend(self._convert_review_issues(composite_report.issues))
            all_findings.extend(self._convert_review_findings(composite_report.findings))
            all_recommendations.extend(composite_report.recommendations)
            scores.update(composite_report.scores)
        
        if self._enable_llm_analysis and len(all_issues) < 30:
            llm_result = await self._run_llm_analysis(review_context)
            all_issues = self._merge_issues(all_issues, llm_result.get("issues", []))
        
        structure = review_context.structure
        metrics = self._calculate_metrics_from_structure(structure)
        
        final_result = self._build_final_result(
            issues=all_issues,
            findings=all_findings,
            recommendations=all_recommendations,
            scores=scores,
            metrics=metrics,
            structure=structure,
            code=code
        )
        
        self.review_history.append({
            "code_preview": code[:500],
            "issues_count": final_result.total_issues,
            "quality_score": final_result.code_quality_score,
            "timestamp": datetime.now().isoformat()
        })
        
        return self._format_output(final_result, metrics)
    
    async def _run_static_analysis(self, context: ReviewContext) -> Dict[str, Any]:
        """运行静态分析"""
        issues: List[ReviewIssue] = []
        recommendations: List[str] = []
        
        try:
            if context.structure is None:
                context.structure = self.ast_analyzer.analyze(
                    context.source_code,
                    context.filename
                )
            
            structure = context.structure
            lines = context.source_code.split('\n')
            
            if structure.parse_errors:
                for error in structure.parse_errors:
                    issue = ReviewIssue(
                        severity="high",
                        category="correctness",
                        title="代码解析错误",
                        description=error,
                        confidence=1.0,
                        source="static_analysis"
                    )
                    issues.append(issue)
            
            security_hotspots = self.ast_analyzer.get_security_hotspots(structure)
            for hotspot in security_hotspots:
                issue = ReviewIssue(
                    severity=hotspot.get("severity", "high"),
                    category="security",
                    title=f"安全热点: {hotspot.get('type', 'unknown')}",
                    description=hotspot.get("description", ""),
                    line_number=hotspot.get("line_number"),
                    code_snippet=self._get_code_snippet(lines, hotspot.get("line_number", 0)) if hotspot.get("line_number") else None,
                    suggested_fix="请审查此代码是否存在安全风险",
                    confidence=0.8,
                    source="static_analysis"
                )
                issues.append(issue)
            
            performance_hotspots = self.ast_analyzer.get_performance_hotspots(structure)
            for hotspot in performance_hotspots:
                issue = ReviewIssue(
                    severity=hotspot.get("severity", "medium"),
                    category="performance",
                    title=f"性能热点: {hotspot.get('type', 'unknown')}",
                    description=hotspot.get("description", ""),
                    line_number=hotspot.get("line_number"),
                    code_snippet=self._get_code_snippet(lines, hotspot.get("line_number", 0)) if hotspot.get("line_number") else None,
                    confidence=0.7,
                    source="static_analysis"
                )
                issues.append(issue)
            
            quality_issues = self.ast_analyzer.get_quality_issues(structure)
            for q_issue in quality_issues:
                issue = ReviewIssue(
                    severity=q_issue.get("severity", "low"),
                    category="maintainability",
                    title=f"质量问题: {q_issue.get('type', 'unknown')}",
                    description=q_issue.get("description", ""),
                    line_number=q_issue.get("line_number"),
                    confidence=0.7,
                    source="static_analysis"
                )
                issues.append(issue)
            
            if structure.has_docstring_coverage < 0.3:
                recommendations.append(f"文档字符串覆盖率较低 ({structure.has_docstring_coverage:.1%})，建议添加更多文档。")
            
            if structure.type_annotation_coverage < 0.2 and structure.total_functions > 3:
                recommendations.append(f"类型注解覆盖率较低 ({structure.type_annotation_coverage:.1%})，建议添加类型注解。")
            
        except Exception as e:
            logger.warning(f"静态分析出错: {e}")
        
        return {
            "issues": issues,
            "recommendations": recommendations
        }
    
    async def _run_rule_engine(self, context: ReviewContext) -> Dict[str, Any]:
        """运行规则引擎"""
        issues: List[ReviewIssue] = []
        
        try:
            rule_matches = self.rule_engine.check(
                source_code=context.source_code,
                filename=context.filename
            )
            
            for match in rule_matches:
                issue = self._convert_rule_match_to_issue(match)
                issues.append(issue)
                
        except Exception as e:
            logger.warning(f"规则引擎分析出错: {e}")
        
        return {"issues": issues}
    
    async def _run_llm_analysis(self, context: ReviewContext) -> Dict[str, Any]:
        """运行LLM增强分析"""
        issues: List[ReviewIssue] = []
        
        try:
            code_preview = context.source_code[:8000]
            
            prompt = self._build_llm_review_prompt(context, code_preview)
            
            messages = [
                ChatMessage(
                    role="system",
                    content=self._get_llm_review_prompt()
                ),
                ChatMessage(
                    role="user",
                    content=prompt
                )
            ]
            
            response = await self.llm_client.chat(
                messages,
                temperature=0.3,
                max_tokens=4096
            )
            
            issues = self._parse_llm_response(response.content)
            
        except Exception as e:
            logger.warning(f"LLM分析出错: {e}")
        
        return {"issues": issues}
    
    def _get_llm_review_prompt(self) -> str:
        return """你是一位资深的代码审查专家。请仔细审查以下代码，找出潜在的问题。

请关注：
1. 逻辑错误和边界条件
2. 异常处理
3. 并发问题
4. 资源泄漏
5. 代码可维护性

以JSON格式输出：
{
    "issues": [
        {
            "title": "问题标题",
            "description": "详细描述",
            "severity": "critical/high/medium/low/info",
            "category": "security/performance/correctness/style/maintainability/best_practice",
            "line_number": 1,
            "suggested_fix": "修复建议",
            "confidence": 0.9
        }
    ]
}
"""
    
    def _build_llm_review_prompt(self, context: ReviewContext, code_preview: str) -> str:
        prompt = f"""请审查以下Python代码：

**文件名：** {context.filename}

**代码：**
```python
{code_preview}
```
"""
        
        if context.requirements:
            prompt += f"""
**需求说明：**
{context.requirements}
"""
        
        if context.context_info:
            prompt += f"""
**上下文信息：**
{context.context_info}
"""
        
        prompt += """

请找出代码中的问题，以JSON格式输出。"""
        
        return prompt
    
    def _parse_llm_response(self, response: str) -> List[ReviewIssue]:
        """解析LLM响应"""
        issues: List[ReviewIssue] = []
        
        parsed, error = parse_json_response(response)
        
        if parsed and "issues" in parsed:
            for issue_data in parsed.get("issues", []):
                severity_map = {
                    "critical": "critical",
                    "high": "high",
                    "medium": "medium",
                    "low": "low",
                    "info": "info"
                }
                
                category_map = {
                    "security": "security",
                    "performance": "performance",
                    "correctness": "correctness",
                    "style": "style",
                    "maintainability": "maintainability",
                    "best_practice": "best_practice",
                    "documentation": "documentation",
                    "compatibility": "compatibility"
                }
                
                issue = ReviewIssue(
                    severity=severity_map.get(issue_data.get("severity", "medium").lower(), "medium"),
                    category=category_map.get(issue_data.get("category", "best_practice").lower(), "best_practice"),
                    title=issue_data.get("title", "未命名问题"),
                    description=issue_data.get("description", ""),
                    line_number=issue_data.get("line_number"),
                    suggested_fix=issue_data.get("suggested_fix", ""),
                    confidence=issue_data.get("confidence", 0.7),
                    source="llm_analysis"
                )
                issues.append(issue)
        
        return issues
    
    def _convert_rule_match_to_issue(self, match: RuleMatch) -> ReviewIssue:
        """将规则匹配转换为审查问题"""
        return ReviewIssue(
            severity=match.severity.value if hasattr(match.severity, 'value') else str(match.severity),
            category=match.category.value if hasattr(match.category, 'value') else str(match.category),
            title=match.message,
            description=match.description,
            line_number=match.line_number,
            code_snippet=match.code_snippet,
            suggested_fix=match.suggested_fix,
            fix_code=match.fix_code,
            confidence=match.confidence,
            auto_fixable=match.auto_fixable,
            source="rule_engine"
        )
    
    def _convert_review_issues(self, issues: List[ReviewIssue]) -> List[ReviewIssue]:
        """转换审查问题（保持兼容）"""
        return issues
    
    def _convert_review_findings(self, findings: List[ReviewFinding]) -> List[ReviewFinding]:
        """转换审查发现（保持兼容）"""
        return findings
    
    def _merge_issues(
        self,
        existing_issues: List[ReviewIssue],
        new_issues: List[ReviewIssue]
    ) -> List[ReviewIssue]:
        """合并问题，避免重复"""
        seen = set()
        merged = []
        
        for issue in existing_issues:
            key = (
                issue.category,
                issue.line_number,
                issue.title[:50] if issue.title else ""
            )
            if key not in seen:
                seen.add(key)
                merged.append(issue)
        
        for issue in new_issues:
            key = (
                issue.category,
                issue.line_number,
                issue.title[:50] if issue.title else ""
            )
            if key not in seen:
                seen.add(key)
                merged.append(issue)
        
        return merged
    
    def _calculate_metrics_from_structure(self, structure: Optional[CodeStructure]) -> CodeMetrics:
        """从代码结构计算度量"""
        metrics = CodeMetrics()
        
        if not structure:
            return metrics
        
        metrics.lines_of_code = structure.line_count
        metrics.comment_lines = structure.comment_count
        metrics.blank_lines = structure.blank_line_count
        metrics.functions_count = structure.total_functions
        metrics.classes_count = structure.total_classes
        metrics.import_count = len(structure.imports)
        
        return metrics
    
    def _build_final_result(
        self,
        issues: List[ReviewIssue],
        findings: List[ReviewFinding],
        recommendations: List[str],
        scores: Dict[str, float],
        metrics: CodeMetrics,
        structure: Optional[CodeStructure],
        code: str
    ) -> ReviewResult:
        """构建最终结果"""
        result = ReviewResult(
            issues=self._convert_to_legacy_issues(issues),
            positive_findings=[f.title for f in findings],
            recommendations=list(set(recommendations))
        )
        
        severity_counts = {
            "critical": 0,
            "high": 0,
            "medium": 0,
            "low": 0,
            "info": 0
        }
        
        for issue in issues:
            sev = issue.severity if isinstance(issue.severity, str) else issue.severity.value
            if sev in severity_counts:
                severity_counts[sev] += 1
        
        result.total_issues = len(issues)
        result.critical_issues = severity_counts["critical"]
        result.high_issues = severity_counts["high"]
        result.medium_issues = severity_counts["medium"]
        result.low_issues = severity_counts["low"] + severity_counts["info"]
        
        result.code_quality_score = scores.get("quality_code_quality", scores.get("quality_maintainability", 0.7))
        result.security_score = scores.get("security_security", 0.8)
        result.performance_score = scores.get("performance_performance", 0.8)
        result.maintainability_score = scores.get("quality_maintainability", 0.7)
        
        if structure:
            if structure.has_docstring_coverage > 0.5:
                result.positive_findings.append(f"文档字符串覆盖率良好 ({structure.has_docstring_coverage:.1%})")
            
            if structure.type_annotation_coverage > 0.3:
                result.positive_findings.append(f"类型注解覆盖率良好 ({structure.type_annotation_coverage:.1%})")
        
        base_score = 100.0
        base_score -= result.critical_issues * 20
        base_score -= result.high_issues * 10
        base_score -= result.medium_issues * 5
        base_score -= result.low_issues * 2
        
        if metrics.functions_count > 0:
            avg_length = metrics.lines_of_code / metrics.functions_count
            if avg_length > 50:
                base_score -= min(10, (avg_length - 50) * 0.2)
        
        result.code_quality_score = max(0.0, min(100.0, base_score)) / 100.0
        
        summary_parts = [
            f"审查完成，共发现 {result.total_issues} 个问题。"
        ]
        
        if result.critical_issues > 0:
            summary_parts.append(f"⚠️ {result.critical_issues} 个严重问题。")
        
        if result.high_issues > 0:
            summary_parts.append(f"⚡ {result.high_issues} 个高危问题。")
        
        result.summary = " ".join(summary_parts)
        
        result.confidence = 0.85
        
        return result
    
    def _convert_to_legacy_issues(self, issues: List[ReviewIssue]) -> List[CodeIssue]:
        """转换为旧版问题格式（保持向后兼容）"""
        legacy_issues = []
        
        severity_map = {
            "critical": IssueSeverity.CRITICAL,
            "high": IssueSeverity.HIGH,
            "medium": IssueSeverity.MEDIUM,
            "low": IssueSeverity.LOW,
            "info": IssueSeverity.INFO
        }
        
        category_map = {
            "security": IssueCategory.SECURITY,
            "performance": IssueCategory.PERFORMANCE,
            "correctness": IssueCategory.CORRECTNESS,
            "style": IssueCategory.STYLE,
            "documentation": IssueCategory.DOCUMENTATION,
            "maintainability": IssueCategory.MAINTAINABILITY,
            "best_practice": IssueCategory.BEST_PRACTICE,
            "compatibility": IssueCategory.COMPATIBILITY
        }
        
        for issue in issues:
            sev = issue.severity if isinstance(issue.severity, str) else issue.severity.value
            cat = issue.category if isinstance(issue.category, str) else issue.category.value
            
            legacy_issue = CodeIssue(
                severity=severity_map.get(sev, IssueSeverity.MEDIUM),
                category=category_map.get(cat, IssueCategory.BEST_PRACTICE),
                title=issue.title,
                description=issue.description,
                line_number=issue.line_number,
                code_snippet=issue.code_snippet,
                suggested_fix=issue.suggested_fix,
                fix_code=issue.fix_code,
                confidence=issue.confidence,
                auto_fixable=issue.auto_fixable
            )
            legacy_issues.append(legacy_issue)
        
        return legacy_issues
    
    def _format_output(self, result: ReviewResult, metrics: CodeMetrics) -> Dict[str, Any]:
        """格式化输出（保持向后兼容的API）"""
        return {
            "success": result.success,
            "output": {
                "review": {
                    "summary": result.summary,
                    "total_issues": result.total_issues,
                    "issues_by_severity": {
                        "critical": result.critical_issues,
                        "high": result.high_issues,
                        "medium": result.medium_issues,
                        "low": result.low_issues
                    },
                    "scores": {
                        "code_quality": result.code_quality_score,
                        "security": result.security_score,
                        "performance": result.performance_score,
                        "maintainability": result.maintainability_score
                    },
                    "issues": [
                        {
                            "id": i.issue_id,
                            "severity": i.severity.value,
                            "category": i.category.value,
                            "title": i.title,
                            "description": i.description,
                            "location": i.location,
                            "line_number": i.line_number,
                            "code_snippet": i.code_snippet,
                            "suggested_fix": i.suggested_fix,
                            "fix_code": i.fix_code,
                            "confidence": i.confidence,
                            "auto_fixable": i.auto_fixable
                        }
                        for i in result.issues
                    ],
                    "recommendations": result.recommendations,
                    "positive_findings": result.positive_findings
                },
                "metrics": {
                    "lines_of_code": metrics.lines_of_code,
                    "comment_lines": metrics.comment_lines,
                    "blank_lines": metrics.blank_lines,
                    "functions_count": metrics.functions_count,
                    "classes_count": metrics.classes_count,
                    "import_count": metrics.import_count
                }
            },
            "confidence": result.confidence,
            "agent": self.config.name
        }
    
    def _get_code_snippet(self, lines: List[str], line_number: int, context: int = 2) -> str:
        """获取代码片段"""
        if line_number is None or line_number < 1 or line_number > len(lines):
            return ""
        
        start = max(0, line_number - 1 - context)
        end = min(len(lines), line_number + context)
        
        snippet_lines = []
        for i in range(start, end):
            marker = ">>>" if i == line_number - 1 else "   "
            snippet_lines.append(f"{marker} {i + 1:4d}: {lines[i]}")
        
        return "\n".join(snippet_lines)
    
    async def _do_security_review(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行专门的安全审查"""
        code = task.get("code", "")
        context = task.get("context", "")
        
        review_context = ReviewContext(
            source_code=code,
            filename=task.get("filename", "<string>"),
            context_info={"context": context}
        )
        
        report = await self._security_reviewer.review(review_context)
        
        return {
            "success": True,
            "output": {
                "security_review": {
                    "summary": report.summary,
                    "issues": [
                        {
                            "title": i.title,
                            "description": i.description,
                            "severity": i.severity,
                            "line_number": i.line_number
                        }
                        for i in report.issues
                    ],
                    "scores": report.scores,
                    "recommendations": report.recommendations
                },
                "code_preview": code[:500]
            },
            "confidence": 0.85,
            "agent": self.config.name
        }
    
    async def _do_performance_review(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行专门的性能审查"""
        code = task.get("code", "")
        performance_requirements = task.get("performance_requirements", "")
        
        review_context = ReviewContext(
            source_code=code,
            filename=task.get("filename", "<string>"),
            context_info={"performance_requirements": performance_requirements}
        )
        
        report = await self._performance_reviewer.review(review_context)
        
        return {
            "success": True,
            "output": {
                "performance_review": {
                    "summary": report.summary,
                    "issues": [
                        {
                            "title": i.title,
                            "description": i.description,
                            "severity": i.severity,
                            "line_number": i.line_number
                        }
                        for i in report.issues
                    ],
                    "scores": report.scores,
                    "recommendations": report.recommendations
                },
                "code_preview": code[:500]
            },
            "confidence": 0.8,
            "agent": self.config.name
        }
    
    async def _do_compliance_review(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行专门的合规审查"""
        code = task.get("code", "")
        standards = task.get("standards", "PEP 8")
        
        review_context = ReviewContext(
            source_code=code,
            filename=task.get("filename", "<string>"),
            context_info={"standards": standards}
        )
        
        report = await self._compliance_reviewer.review(review_context)
        
        return {
            "success": True,
            "output": {
                "compliance_review": {
                    "summary": report.summary,
                    "issues": [
                        {
                            "title": i.title,
                            "description": i.description,
                            "severity": i.severity,
                            "line_number": i.line_number
                        }
                        for i in report.issues
                    ],
                    "scores": report.scores,
                    "recommendations": report.recommendations,
                    "standards": standards
                },
                "code_preview": code[:500]
            },
            "confidence": 0.8,
            "agent": self.config.name
        }
    
    async def _do_static_analysis(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行静态分析"""
        code = task.get("code", "")
        filename = task.get("filename", "<string>")
        
        structure = self.ast_analyzer.analyze(code, filename)
        
        metrics = {
            "lines_of_code": structure.line_count,
            "comment_lines": structure.comment_count,
            "blank_lines": structure.blank_line_count,
            "functions_count": structure.total_functions,
            "classes_count": structure.total_classes,
            "imports_count": len(structure.imports),
            "docstring_coverage": structure.has_docstring_coverage,
            "type_annotation_coverage": structure.type_annotation_coverage
        }
        
        functions = []
        for func in structure.functions:
            functions.append({
                "name": func.name,
                "line_number": func.line_number,
                "parameters": [p.name for p in func.parameters],
                "has_docstring": func.has_docstring,
                "has_type_annotations": func.has_type_annotations,
                "complexity": func.complexity_score
            })
        
        classes = []
        for cls in structure.classes:
            classes.append({
                "name": cls.name,
                "line_number": cls.line_number,
                "bases": cls.bases,
                "has_docstring": cls.has_docstring,
                "methods_count": len(cls.methods)
            })
        
        return {
            "success": True,
            "output": {
                "static_analysis": {
                    "metrics": metrics,
                    "functions": functions,
                    "classes": classes,
                    "imports": [
                        {
                            "module": imp.module_name,
                            "alias": imp.alias,
                            "is_from_import": imp.is_from_import,
                            "line_number": imp.line_number
                        }
                        for imp in structure.imports
                    ],
                    "parse_errors": structure.parse_errors
                }
            },
            "confidence": 0.95,
            "agent": self.config.name
        }
    
    def get_reviewer_status(self) -> Dict[str, Any]:
        """获取审查器状态"""
        return {
            "agent": self.config.name,
            "enabled_reviewers": [
                {
                    "name": r.reviewer_name,
                    "type": r.reviewer_type,
                    "enabled": r.enabled
                }
                for r in self._composite_reviewer._reviewers
            ],
            "static_analysis_enabled": self._enable_static_analysis,
            "rule_engine_enabled": self._enable_rule_engine,
            "llm_analysis_enabled": self._enable_llm_analysis,
            "review_history_count": len(self.review_history)
        }
