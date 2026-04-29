"""质量审查智能体"""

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
from ai_code_workshop.utils.llm_client import ChatMessage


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
    """质量审查智能体"""
    
    def __init__(
        self,
        name: str = "Reviewer",
        llm_client=None,
        knowledge_base=None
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
        
        self.review_history: List[Dict[str, Any]] = []
    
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

审查维度：
1. 安全性：安全漏洞、注入风险、敏感数据处理
2. 性能：时间复杂度、空间复杂度、资源使用
3. 正确性：逻辑错误、边界条件、异常处理
4. 可维护性：代码结构、命名、复杂度、注释
5. 最佳实践：设计模式、编码规范、API使用
6. 兼容性：版本兼容性、平台差异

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
                confidence=0.9,
                tags=["security", "review", "vulnerability"]
            ),
            AgentCapability(
                name="code_quality_review",
                description="审查代码质量",
                input_types=["code", "architecture"],
                output_types=["quality_issues", "improvements"],
                confidence=0.9,
                tags=["quality", "review", "maintainability"]
            ),
            AgentCapability(
                name="performance_review",
                description="审查代码性能",
                input_types=["code", "performance_requirements"],
                output_types=["performance_issues", "optimizations"],
                confidence=0.85,
                tags=["performance", "review", "optimization"]
            ),
            AgentCapability(
                name="compliance_review",
                description="审查代码合规性",
                input_types=["code", "standards"],
                output_types=["compliance_issues", "recommendations"],
                confidence=0.85,
                tags=["compliance", "standards", "review"]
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
        else:
            return await self._do_complete_review(task)
    
    async def _do_complete_review(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行完整审查"""
        code = task.get("code", "")
        requirements = task.get("requirements", "")
        context = task.get("context", "")
        
        if not code:
            return {
                "success": False,
                "error": "没有提供待审查的代码",
                "agent": self.config.name
            }
        
        metrics = self._calculate_metrics(code)
        
        review_prompt = self._build_review_prompt(code, requirements, context)
        
        response = await self._chat_with_llm(review_prompt)
        
        result = self._parse_review_response(response, code)
        
        result.code_quality_score = self._calculate_quality_score(result, metrics)
        
        self.review_history.append({
            "code_preview": code[:500],
            "issues_count": len(result.issues),
            "quality_score": result.code_quality_score,
            "timestamp": datetime.now().isoformat()
        })
        
        return {
            "success": True,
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
                            "suggested_fix": i.suggested_fix,
                            "fix_code": i.fix_code,
                            "confidence": i.confidence
                        }
                        for i in result.issues
                    ],
                    "recommendations": result.recommendations,
                    "positive_findings": result.positive_findings
                },
                "metrics": {
                    "lines_of_code": metrics.lines_of_code,
                    "comment_lines": metrics.comment_lines,
                    "functions_count": metrics.functions_count,
                    "classes_count": metrics.classes_count,
                    "average_function_length": metrics.average_function_length
                }
            },
            "confidence": result.confidence,
            "agent": self.config.name
        }
    
    def _calculate_metrics(self, code: str) -> CodeMetrics:
        """计算代码度量"""
        metrics = CodeMetrics()
        
        lines = code.split('\n')
        metrics.lines_of_code = len(lines)
        
        for line in lines:
            stripped = line.strip()
            if not stripped:
                metrics.blank_lines += 1
            elif stripped.startswith('#'):
                metrics.comment_lines += 1
        
        import re
        
        def_count = len(re.findall(r'^def\s+\w+', code, re.MULTILINE))
        class_count = len(re.findall(r'^class\s+\w+', code, re.MULTILINE))
        async_def_count = len(re.findall(r'^async\s+def\s+\w+', code, re.MULTILINE))
        
        metrics.functions_count = def_count + async_def_count
        metrics.classes_count = class_count
        
        import_count = len(re.findall(r'^(import|from)\s+\w+', code, re.MULTILINE))
        metrics.import_count = import_count
        
        return metrics
    
    def _build_review_prompt(self, code: str, requirements: str, context: str) -> str:
        """构建审查提示"""
        prompt = f"""请审查以下代码，进行全面的质量分析：

**待审查代码：**
```python
{code}
```
"""
        
        if requirements:
            prompt += f"""
**需求说明：**
{requirements}
"""
        
        if context:
            prompt += f"""
**上下文信息：**
{context}
"""
        
        prompt += """

**请从以下维度进行审查：**

1. **安全性**
   - 是否存在安全漏洞（注入、XSS、CSRF等）
   - 敏感数据处理是否安全
   - 权限验证是否完善
   - 输入验证是否充分

2. **性能**
   - 时间复杂度是否合理
   - 是否存在不必要的计算
   - 资源使用是否高效
   - 缓存策略是否合适

3. **正确性**
   - 逻辑是否正确
   - 边界条件是否处理
   - 异常处理是否完善
   - 并发情况是否考虑

4. **可维护性**
   - 代码结构是否清晰
   - 命名是否规范
   - 注释和文档是否充分
   - 函数/类是否过大

5. **最佳实践**
   - 是否遵循编码规范
   - 是否使用了合适的设计模式
   - API使用是否正确
   - 是否有代码重复

**请以JSON格式输出审查结果：**
{
    "summary": "整体审查总结",
    "positive_findings": ["优点1", "优点2"],
    "issues": [
        {
            "severity": "critical/high/medium/low/info",
            "category": "security/performance/correctness/style/documentation/maintainability/best_practice/compatibility",
            "title": "问题标题",
            "description": "详细描述",
            "location": "文件位置（如有）",
            "line_number": 1,
            "code_snippet": "相关代码片段",
            "suggested_fix": "修复建议",
            "fix_code": "修复后的代码（如有）",
            "confidence": 0.9,
            "auto_fixable": false
        }
    ],
    "recommendations": ["建议1", "建议2"],
    "scores": {
        "code_quality": 0.85,
        "security": 0.9,
        "performance": 0.75,
        "maintainability": 0.8
    },
    "confidence": 0.85
}
"""
        
        return prompt
    
    def _parse_review_response(self, response: str, code: str) -> ReviewResult:
        """解析审查响应"""
        from ai_code_workshop.utils.helpers import parse_json_response
        
        result = ReviewResult()
        
        parsed, error = parse_json_response(response)
        
        if parsed:
            result.summary = parsed.get("summary", "")
            result.positive_findings = parsed.get("positive_findings", [])
            result.recommendations = parsed.get("recommendations", [])
            result.confidence = parsed.get("confidence", 0.7)
            
            scores = parsed.get("scores", {})
            result.code_quality_score = scores.get("code_quality", 0.0)
            result.security_score = scores.get("security", 0.0)
            result.performance_score = scores.get("performance", 0.0)
            result.maintainability_score = scores.get("maintainability", 0.0)
            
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
            
            for issue_data in parsed.get("issues", []):
                severity_str = issue_data.get("severity", "medium").lower()
                category_str = issue_data.get("category", "best_practice").lower()
                
                issue = CodeIssue(
                    severity=severity_map.get(severity_str, IssueSeverity.MEDIUM),
                    category=category_map.get(category_str, IssueCategory.BEST_PRACTICE),
                    title=issue_data.get("title", "未命名问题"),
                    description=issue_data.get("description", ""),
                    location=issue_data.get("location"),
                    line_number=issue_data.get("line_number"),
                    code_snippet=issue_data.get("code_snippet"),
                    suggested_fix=issue_data.get("suggested_fix", ""),
                    fix_code=issue_data.get("fix_code"),
                    confidence=issue_data.get("confidence", 0.8),
                    auto_fixable=issue_data.get("auto_fixable", False)
                )
                
                result.issues.append(issue)
            
            result.total_issues = len(result.issues)
            result.critical_issues = sum(1 for i in result.issues if i.severity == IssueSeverity.CRITICAL)
            result.high_issues = sum(1 for i in result.issues if i.severity == IssueSeverity.HIGH)
            result.medium_issues = sum(1 for i in result.issues if i.severity == IssueSeverity.MEDIUM)
            result.low_issues = sum(1 for i in result.issues if i.severity in [IssueSeverity.LOW, IssueSeverity.INFO])
        else:
            result.summary = response[:500]
            result.confidence = 0.5
        
        return result
    
    def _calculate_quality_score(self, result: ReviewResult, metrics: CodeMetrics) -> float:
        """计算质量分数"""
        base_score = 100.0
        
        base_score -= result.critical_issues * 20
        base_score -= result.high_issues * 10
        base_score -= result.medium_issues * 5
        base_score -= result.low_issues * 2
        
        if metrics.functions_count > 0:
            avg_length = metrics.lines_of_code / metrics.functions_count
            if avg_length > 50:
                base_score -= min(10, (avg_length - 50) * 0.2)
        
        comment_ratio = metrics.comment_lines / max(1, metrics.lines_of_code - metrics.blank_lines)
        if comment_ratio < 0.05:
            base_score -= 5
        
        return max(0.0, min(100.0, base_score)) / 100.0
    
    async def _do_security_review(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行安全审查"""
        code = task.get("code", "")
        context = task.get("context", "")
        
        prompt = f"""请专门审查以下代码的安全性：

**代码：**
```python
{code}
```

**上下文：**
{context or '无'}

请重点关注：
1. 注入漏洞（SQL注入、命令注入、代码注入等）
2. 敏感数据处理（密码、密钥、个人信息等）
3. 身份验证和授权
4. 输入验证和输出编码
5. 不安全的配置和默认值
6. 已知的CVE漏洞

请以JSON格式输出安全问题和修复建议。"""
        
        response = await self._chat_with_llm(prompt)
        
        return {
            "success": True,
            "output": {
                "security_review": response,
                "code_preview": code[:500]
            },
            "confidence": 0.8,
            "agent": self.config.name
        }
    
    async def _do_performance_review(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行性能审查"""
        code = task.get("code", "")
        performance_requirements = task.get("performance_requirements", "")
        
        prompt = f"""请审查以下代码的性能：

**代码：**
```python
{code}
```

**性能要求：**
{performance_requirements or '无特殊要求'}

请分析：
1. 时间复杂度和空间复杂度
2. 不必要的计算和重复操作
3. 低效的数据结构和算法
4. 资源泄漏和释放问题
5. 并发和同步问题
6. 缓存策略

请提供优化建议。"""
        
        response = await self._chat_with_llm(prompt)
        
        return {
            "success": True,
            "output": {
                "performance_review": response,
                "code_preview": code[:500]
            },
            "confidence": 0.75,
            "agent": self.config.name
        }
    
    async def _do_compliance_review(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行合规审查"""
        code = task.get("code", "")
        standards = task.get("standards", "PEP 8")
        
        prompt = f"""请审查以下代码的合规性：

**代码：**
```python
{code}
```

**参考标准：**
{standards}

请检查：
1. 编码规范符合性
2. 命名约定
3. 代码格式化
4. 文档标准
5. 测试覆盖率要求

请列出不符合项和修复建议。"""
        
        response = await self._chat_with_llm(prompt)
        
        return {
            "success": True,
            "output": {
                "compliance_review": response,
                "standards": standards,
                "code_preview": code[:500]
            },
            "confidence": 0.8,
            "agent": self.config.name
        }
