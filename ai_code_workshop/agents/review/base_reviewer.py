"""审查器基类 - 定义所有审查器的公共接口"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Type, Union

from loguru import logger

from ai_code_workshop.agents.review.ast_analyzer import (
    ASTAnalyzer,
    CodeStructure,
    get_ast_analyzer
)
from ai_code_workshop.agents.review.rule_engine import (
    RuleEngine,
    RuleMatch,
    RuleCategory,
    RuleSeverity,
    get_rule_engine
)


@dataclass
class ReviewContext:
    """审查上下文"""
    source_code: str
    filename: str = "<string>"
    
    structure: Optional[CodeStructure] = None
    requirements: Optional[str] = None
    context_info: Dict[str, Any] = field(default_factory=dict)
    
    user_config: Dict[str, Any] = field(default_factory=dict)
    
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    
    def get_duration(self) -> float:
        """获取执行时长（秒）"""
        if self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return (datetime.now() - self.start_time).total_seconds()


@dataclass
class ReviewIssue:
    """审查问题"""
    issue_id: str = field(default_factory=lambda: f"issue_{datetime.now().strftime('%Y%m%d%H%M%S')}_{id(datetime.now())}")
    
    severity: str = "medium"
    category: str = "best_practice"
    
    title: str = ""
    description: str = ""
    
    line_number: Optional[int] = None
    col_offset: Optional[int] = None
    code_snippet: Optional[str] = None
    
    suggested_fix: str = ""
    fix_code: Optional[str] = None
    
    references: List[str] = field(default_factory=list)
    
    confidence: float = 0.8
    auto_fixable: bool = False
    
    source: str = "static_analysis"
    
    created_at: datetime = field(default_factory=datetime.now)
    
    @classmethod
    def from_rule_match(cls, match: RuleMatch, source: str = "static_analysis") -> "ReviewIssue":
        """从规则匹配创建问题"""
        return cls(
            severity=match.severity.value,
            category=match.category.value,
            title=match.message,
            description=match.description,
            line_number=match.line_number,
            col_offset=match.col_offset,
            code_snippet=match.code_snippet,
            suggested_fix=match.suggested_fix,
            fix_code=match.fix_code,
            confidence=match.confidence,
            auto_fixable=match.auto_fixable,
            source=source
        )


@dataclass
class ReviewFinding:
    """审查发现（正面）"""
    finding_id: str = field(default_factory=lambda: f"finding_{datetime.now().strftime('%Y%m%d%H%M%S')}")
    
    title: str = ""
    description: str = ""
    line_number: Optional[int] = None
    confidence: float = 0.9
    
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ReviewReport:
    """审查报告"""
    success: bool = True
    
    reviewer_name: str = ""
    reviewer_type: str = ""
    
    issues: List[ReviewIssue] = field(default_factory=list)
    findings: List[ReviewFinding] = field(default_factory=list)
    
    scores: Dict[str, float] = field(default_factory=dict)
    summary: str = ""
    recommendations: List[str] = field(default_factory=list)
    
    total_issues: int = 0
    critical_issues: int = 0
    high_issues: int = 0
    medium_issues: int = 0
    low_issues: int = 0
    
    duration_seconds: float = 0.0
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def calculate_statistics(self):
        """计算统计数据"""
        self.total_issues = len(self.issues)
        
        severity_counts = {
            "critical": 0,
            "high": 0,
            "medium": 0,
            "low": 0,
            "info": 0
        }
        
        for issue in self.issues:
            sev = issue.severity.lower()
            if sev in severity_counts:
                severity_counts[sev] += 1
        
        self.critical_issues = severity_counts["critical"]
        self.high_issues = severity_counts["high"]
        self.medium_issues = severity_counts["medium"]
        self.low_issues = severity_counts["low"] + severity_counts["info"]
    
    def calculate_score(self, base_score: float = 100.0) -> float:
        """计算质量分数"""
        score = base_score
        
        score -= self.critical_issues * 20
        score -= self.high_issues * 10
        score -= self.medium_issues * 5
        score -= self.low_issues * 2
        
        return max(0.0, min(100.0, score)) / 100.0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "success": self.success,
            "reviewer_name": self.reviewer_name,
            "reviewer_type": self.reviewer_type,
            "summary": self.summary,
            "total_issues": self.total_issues,
            "issues_by_severity": {
                "critical": self.critical_issues,
                "high": self.high_issues,
                "medium": self.medium_issues,
                "low": self.low_issues
            },
            "scores": self.scores,
            "issues": [
                {
                    "id": issue.issue_id,
                    "severity": issue.severity,
                    "category": issue.category,
                    "title": issue.title,
                    "description": issue.description,
                    "line_number": issue.line_number,
                    "code_snippet": issue.code_snippet,
                    "suggested_fix": issue.suggested_fix,
                    "fix_code": issue.fix_code,
                    "confidence": issue.confidence,
                    "auto_fixable": issue.auto_fixable,
                    "source": issue.source
                }
                for issue in self.issues
            ],
            "findings": [
                {
                    "id": f.finding_id,
                    "title": f.title,
                    "description": f.description,
                    "line_number": f.line_number,
                    "confidence": f.confidence
                }
                for f in self.findings
            ],
            "recommendations": self.recommendations,
            "duration_seconds": self.duration_seconds,
            "metadata": self.metadata
        }


class BaseReviewer(ABC):
    """审查器基类"""
    
    reviewer_name: str = "BaseReviewer"
    reviewer_type: str = "base"
    
    def __init__(
        self,
        ast_analyzer: Optional[ASTAnalyzer] = None,
        rule_engine: Optional[RuleEngine] = None
    ):
        self.ast_analyzer = ast_analyzer or get_ast_analyzer()
        self.rule_engine = rule_engine or get_rule_engine()
        
        self._enabled: bool = True
        self._config: Dict[str, Any] = {}
        
        logger.debug(f"审查器初始化: {self.reviewer_name}")
    
    @property
    def enabled(self) -> bool:
        return self._enabled
    
    @enabled.setter
    def enabled(self, value: bool):
        self._enabled = value
    
    def configure(self, **kwargs):
        """配置审查器"""
        self._config.update(kwargs)
    
    @abstractmethod
    async def review(self, context: ReviewContext) -> ReviewReport:
        """
        执行审查（抽象方法）
        
        Args:
            context: 审查上下文
        
        Returns:
            审查报告
        """
        pass
    
    async def _prepare_context(self, context: ReviewContext):
        """准备审查上下文"""
        if context.structure is None:
            context.structure = self.ast_analyzer.analyze(
                context.source_code,
                context.filename
            )
    
    def _create_report(
        self,
        issues: List[ReviewIssue],
        findings: Optional[List[ReviewFinding]] = None,
        summary: str = ""
    ) -> ReviewReport:
        """创建审查报告"""
        report = ReviewReport(
            reviewer_name=self.reviewer_name,
            reviewer_type=self.reviewer_type,
            issues=issues,
            findings=findings or [],
            summary=summary
        )
        
        report.calculate_statistics()
        
        return report
    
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
    
    def _merge_issues(
        self,
        static_issues: List[ReviewIssue],
        llm_issues: List[ReviewIssue]
    ) -> List[ReviewIssue]:
        """合并静态分析和LLM审查的问题"""
        seen = set()
        merged = []
        
        for issue in static_issues:
            key = (issue.category, issue.line_number, issue.title[:50] if issue.title else "")
            if key not in seen:
                seen.add(key)
                merged.append(issue)
        
        for issue in llm_issues:
            key = (issue.category, issue.line_number, issue.title[:50] if issue.title else "")
            if key not in seen:
                seen.add(key)
                merged.append(issue)
        
        return merged
    
    def _scan_patterns(
        self,
        source_code: str,
        patterns: Dict[str, Dict[str, Any]],
        default_category: str = "best_practice"
    ) -> List[ReviewIssue]:
        """
        通用的模式扫描方法
        
        Args:
            source_code: 源代码字符串
            patterns: 模式字典，格式为 {pattern_id: {pattern, severity, title, description, suggested_fix}}
            default_category: 默认类别
        
        Returns:
            匹配到的问题列表
        """
        import re
        
        issues: List[ReviewIssue] = []
        lines = source_code.split('\n')
        
        for pattern_id, pattern_info in patterns.items():
            try:
                pattern_str = pattern_info.get("pattern", "")
                if not pattern_str:
                    continue
                
                regex = re.compile(pattern_str, re.MULTILINE)
                
                for match in regex.finditer(source_code):
                    line_number = self._get_line_number(source_code, match.start())
                    
                    issue = ReviewIssue(
                        severity=pattern_info.get("severity", "medium"),
                        category=pattern_info.get("category", default_category),
                        title=pattern_info.get("title", f"模式匹配: {pattern_id}"),
                        description=pattern_info.get("description", ""),
                        line_number=line_number,
                        code_snippet=self._get_code_snippet(lines, line_number) if line_number else None,
                        suggested_fix=pattern_info.get("suggested_fix", ""),
                        confidence=pattern_info.get("confidence", 0.8),
                        source="pattern_matching"
                    )
                    issues.append(issue)
                    
            except re.error as e:
                logger.warning(f"模式 {pattern_id} 正则表达式错误: {e}")
            except Exception as e:
                logger.warning(f"扫描模式 {pattern_id} 时出错: {e}")
        
        return issues
    
    def _get_line_number(self, source_code: str, char_index: int) -> Optional[int]:
        """
        根据字符索引获取行号
        
        Args:
            source_code: 源代码
            char_index: 字符索引
        
        Returns:
            行号（从1开始）
        """
        if char_index < 0 or char_index >= len(source_code):
            return None
        
        lines = source_code[:char_index + 1].split('\n')
        return len(lines)
    
    def _count_lines(self, source_code: str) -> Tuple[int, int, int]:
        """
        计算代码行数统计
        
        Returns:
            (代码行数, 注释行数, 空行数)
        """
        import re
        
        code_lines = 0
        comment_lines = 0
        blank_lines = 0
        
        in_docstring = False
        docstring_quote = None
        
        lines = source_code.split('\n')
        
        for line in lines:
            stripped = line.strip()
            
            if not stripped:
                blank_lines += 1
                continue
            
            if not in_docstring:
                if stripped.startswith('"""') or stripped.startswith("'''"):
                    quote = stripped[0:3]
                    if stripped.endswith(quote) and len(stripped) > 3:
                        comment_lines += 1
                    else:
                        in_docstring = True
                        docstring_quote = quote
                        comment_lines += 1
                elif '#' in stripped:
                    comment_lines += 1
                else:
                    code_lines += 1
            else:
                comment_lines += 1
                if docstring_quote in stripped:
                    in_docstring = False
        
        return code_lines, comment_lines, blank_lines
    
    def _calculate_severity_score(self, issues: List[ReviewIssue]) -> float:
        """
        根据问题计算严重程度分数
        
        Returns:
            0.0 - 100.0 的分数，越高越好
        """
        severity_weights = {
            "critical": 20,
            "high": 10,
            "medium": 5,
            "low": 2,
            "info": 1
        }
        
        total_penalty = 0
        for issue in issues:
            sev = issue.severity.lower() if isinstance(issue.severity, str) else issue.severity.value.lower()
            total_penalty += severity_weights.get(sev, 5)
        
        base_score = 100.0
        score = max(0.0, min(100.0, base_score - total_penalty))
        
        return score


class CompositeReviewer(BaseReviewer):
    """组合审查器 - 组合多个审查器"""
    
    reviewer_name: str = "CompositeReviewer"
    reviewer_type: str = "composite"
    
    def __init__(
        self,
        reviewers: Optional[List[BaseReviewer]] = None,
        ast_analyzer: Optional[ASTAnalyzer] = None,
        rule_engine: Optional[RuleEngine] = None
    ):
        super().__init__(ast_analyzer, rule_engine)
        
        self._reviewers: List[BaseReviewer] = reviewers or []
    
    def add_reviewer(self, reviewer: BaseReviewer):
        """添加审查器"""
        self._reviewers.append(reviewer)
    
    def remove_reviewer(self, reviewer_name: str):
        """移除审查器"""
        self._reviewers = [r for r in self._reviewers if r.reviewer_name != reviewer_name]
    
    def get_reviewer(self, reviewer_name: str) -> Optional[BaseReviewer]:
        """获取审查器"""
        for reviewer in self._reviewers:
            if reviewer.reviewer_name == reviewer_name:
                return reviewer
        return None
    
    async def review(self, context: ReviewContext) -> ReviewReport:
        """执行所有审查器的审查"""
        await self._prepare_context(context)
        
        all_issues: List[ReviewIssue] = []
        all_findings: List[ReviewFinding] = []
        all_recommendations: List[str] = []
        
        scores: Dict[str, float] = {}
        
        for reviewer in self._reviewers:
            if not reviewer.enabled:
                continue
            
            try:
                logger.debug(f"执行审查器: {reviewer.reviewer_name}")
                
                sub_report = await reviewer.review(context)
                
                all_issues.extend(sub_report.issues)
                all_findings.extend(sub_report.findings)
                all_recommendations.extend(sub_report.recommendations)
                
                for key, value in sub_report.scores.items():
                    scores[f"{reviewer.reviewer_type}_{key}"] = value
                
            except Exception as e:
                logger.error(f"审查器 {reviewer.reviewer_name} 执行出错: {e}")
        
        context.end_time = datetime.now()
        
        report = self._create_report(
            issues=all_issues,
            findings=all_findings,
            summary=f"组合审查完成，共 {len(all_issues)} 个问题"
        )
        
        report.scores = scores
        report.recommendations = all_recommendations
        report.duration_seconds = context.get_duration()
        
        logger.info(f"组合审查完成: {report.total_issues} 个问题")
        
        return report


_reviewer_registry: Dict[str, Type[BaseReviewer]] = {}


def register_reviewer(reviewer_class: Type[BaseReviewer]) -> Type[BaseReviewer]:
    """注册审查器装饰器"""
    _reviewer_registry[reviewer_class.reviewer_type] = reviewer_class
    return reviewer_class


def get_reviewer(reviewer_type: str) -> Optional[Type[BaseReviewer]]:
    """获取注册的审查器类"""
    return _reviewer_registry.get(reviewer_type)


def get_available_reviewers() -> Dict[str, Type[BaseReviewer]]:
    """获取所有可用的审查器"""
    return _reviewer_registry.copy()
