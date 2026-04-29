"""代码质量审查器 - 专门负责代码质量和可维护性分析"""

from typing import List, Optional, Dict, Any
import re

from loguru import logger

from ai_code_workshop.agents.review.base_reviewer import (
    BaseReviewer,
    ReviewContext,
    ReviewReport,
    ReviewIssue,
    ReviewFinding,
    register_reviewer
)
from ai_code_workshop.agents.review.rule_engine import (
    RuleCategory,
    RuleSeverity
)
from ai_code_workshop.utils.llm_client import LLMClient, ChatMessage, get_llm_client


@register_reviewer
class QualityReviewer(BaseReviewer):
    """代码质量审查器"""
    
    reviewer_name: str = "QualityReviewer"
    reviewer_type: str = "quality"
    
    CODE_QUALITY_PATTERNS = {
        "print_statement": {
            "pattern": r'^\s*print\s*\(',
            "severity": "low",
            "title": "检测到print语句",
            "description": "在生产代码中使用print语句通常不是最佳实践。print语句会直接输出到stdout，难以控制和捕获。",
            "suggested_fix": "使用logging模块替代print语句，可以更好地控制日志级别和输出位置。"
        },
        "bare_except": {
            "pattern": r'except\s*:',
            "severity": "high",
            "title": "检测到裸except语句",
            "description": "使用裸except会捕获所有异常，包括KeyboardInterrupt和SystemExit，这可能隐藏真正的问题并使调试变得困难。",
            "suggested_fix": "使用具体的异常类型，如except Exception: 或更好的，捕获你预期的特定异常类型。"
        },
        "too_broad_exception": {
            "pattern": r'except\s+Exception\s*:',
            "severity": "medium",
            "title": "捕获过于宽泛的异常",
            "description": "捕获Exception可能隐藏真正的问题。应该只捕获你预期会发生的特定异常。",
            "suggested_fix": "捕获更具体的异常类型，如ValueError, TypeError等。"
        },
        "unused_import": {
            "pattern": r'^(?:import|from)\s+(\w+)(?:\s+import\s+[\w, ]+)?\s*(?:#.*)?$',
            "severity": "low",
            "title": "可能存在未使用的导入",
            "description": "未使用的导入会增加代码复杂度和导入时间，应该被清理。",
            "suggested_fix": "移除未使用的导入语句，或在大型代码库中使用工具如autoflake自动清理。"
        },
        "wildcard_import": {
            "pattern": r'from\s+\w+\s+import\s+\*',
            "severity": "medium",
            "title": "检测到通配符导入",
            "description": "通配符导入（from module import *）会导致命名空间污染，难以追踪哪些名称来自哪个模块，也可能导致名称冲突。",
            "suggested_fix": "使用明确的导入列表，或导入模块后通过模块访问。"
        },
        "relative_import": {
            "pattern": r'from\s+\.\.+\w+',
            "severity": "low",
            "title": "检测到相对导入",
            "description": "相对导入（使用.和..）在某些情况下可能导致问题，特别是当脚本被直接运行时。",
            "suggested_fix": "考虑使用绝对导入，或者确保包结构正确设置。"
        },
        "mutable_default_arg": {
            "pattern": r'def\s+\w+\s*\([^)]*=\s*(\[\]|\{\})\s*[,)]',
            "severity": "high",
            "title": "检测到可变默认参数",
            "description": "使用可变对象（如列表或字典）作为默认参数是一个常见的Python陷阱。默认参数在函数定义时只计算一次，后续调用会共享同一个对象。",
            "suggested_fix": "使用None作为默认值，在函数内部创建可变对象。例如：def func(arg=None): if arg is None: arg = []"
        },
        "no_docstring": {
            "pattern": r'^(async\s+)?def\s+\w+[^_]\w*\s*\([^)]*\)\s*(?:->[^:]+)?:\s*\n\s*(?!(?:\'\'\'|\"\"\"))',
            "severity": "low",
            "title": "函数缺少文档字符串",
            "description": "公共函数应该有文档字符串说明其用途、参数和返回值。",
            "suggested_fix": "添加文档字符串，使用Google风格、NumPy风格或reStructuredText风格。"
        },
        "single_letter_variable": {
            "pattern": r'\b(?:for\s+|,\s*|=\s*)([a-zA-Z])\s*(?:=|,|:|\n)',
            "severity": "low",
            "title": "检测到单字母变量名",
            "description": "单字母变量名（除了常见的i, j, k用于循环索引）可能降低代码可读性。",
            "suggested_fix": "使用更有描述性的变量名，使代码自文档化。"
        },
        "line_too_long": {
            "pattern": r'.{80,}',
            "severity": "low",
            "title": "行过长",
            "description": "行长度超过80字符（或PEP 8建议的79字符）可能降低可读性。",
            "suggested_fix": "将长行拆分为多行，使用括号隐式续行或使用反斜杠（不推荐）。"
        },
        "todo_comment": {
            "pattern": r'(?:#\s*TODO|#\s*FIXME|#\s*HACK)',
            "severity": "info",
            "title": "检测到TODO/FIXME注释",
            "description": "代码中存在待办事项，应该跟踪并在合适的时候处理。",
            "suggested_fix": "记录这些待办事项，制定计划处理。"
        },
        "assert_usage": {
            "pattern": r'\bassert\s*\(',
            "severity": "medium",
            "title": "检测到assert语句",
            "description": "assert语句在Python解释器使用-O优化标志时会被移除。不应该依赖assert进行运行时验证。",
            "suggested_fix": "对于关键的运行时检查，使用显式的条件检查和异常抛出。"
        },
        "global_keyword": {
            "pattern": r'\bglobal\s+\w+',
            "severity": "medium",
            "title": "检测到global关键字使用",
            "description": "使用global关键字通常表示设计问题。过度使用全局变量会使代码难以理解和测试。",
            "suggested_fix": "考虑使用类来封装状态，或使用参数传递数据。"
        },
        "nonlocal_keyword": {
            "pattern": r'\bnonlocal\s+\w+',
            "severity": "low",
            "title": "检测到nonlocal关键字使用",
            "description": "nonlocal关键字用于嵌套函数中修改外层函数的变量。虽然这在某些情况下有用，但可能增加代码复杂度。",
            "suggested_fix": "考虑是否可以通过返回值或使用类来避免使用nonlocal。"
        },
        "eval_in_docstring": {
            "pattern": r'(?:\'\'\'|\"\"\").*?eval\s*\(.*?(?:\'\'\'|\"\"\"|\n)',
            "severity": "info",
            "title": "文档字符串中提到eval",
            "description": "虽然不是安全问题，但文档字符串中提到eval可能表示需要审查相关代码。",
            "suggested_fix": "确认这只是文档说明，不是实际的eval使用。"
        },
        "deprecated_method": {
            "pattern": r'\b(?:deprecated|DeprecationWarning)\b',
            "severity": "low",
            "title": "检测到已弃用的方法或警告",
            "description": "代码中提到了已弃用的方法或DeprecationWarning，应该更新到新的API。",
            "suggested_fix": "查找文档更新代码，使用推荐的新API。"
        }
    }
    
    NAMING_CONVENTIONS = {
        "class_name": r'^[A-Z][a-zA-Z0-9]*$',
        "function_name": r'^[a-z_][a-z0-9_]*$',
        "constant_name": r'^[A-Z_][A-Z0-9_]*$',
        "module_name": r'^[a-z_][a-z0-9_]*$'
    }
    
    def __init__(
        self,
        ast_analyzer=None,
        rule_engine=None,
        llm_client: Optional[LLMClient] = None
    ):
        super().__init__(ast_analyzer, rule_engine)
        
        self.llm_client = llm_client or get_llm_client()
        
        self._enable_pattern_check = True
        self._enable_naming_check = True
        self._enable_docstring_check = True
        self._enable_complexity_check = True
        self._enable_llm_analysis = False
        
        self._min_docstring_coverage = 0.3
    
    async def review(self, context: ReviewContext) -> ReviewReport:
        """执行代码质量审查"""
        await self._prepare_context(context)
        
        all_issues: List[ReviewIssue] = []
        
        if self._enable_pattern_check:
            pattern_issues = self._pattern_based_analysis(context)
            all_issues.extend(pattern_issues)
        
        if context.structure:
            if self._enable_naming_check:
                naming_issues = self._naming_convention_check(context)
                all_issues.extend(naming_issues)
            
            if self._enable_docstring_check:
                docstring_issues = self._docstring_coverage_check(context)
                all_issues.extend(docstring_issues)
            
            quality_issues = self._quality_hotspot_check(context)
            all_issues.extend(quality_issues)
        
        if self._enable_llm_analysis and len(all_issues) < 50:
            llm_issues = await self._llm_analysis(context)
            all_issues = self._merge_issues(all_issues, llm_issues)
        
        findings = self._generate_findings(context, all_issues)
        
        report = self._create_report(
            issues=all_issues,
            findings=findings,
            summary=self._generate_summary(context, all_issues)
        )
        
        quality_score = self._calculate_quality_score(report, context)
        report.scores = {
            "code_quality": quality_score,
            "maintainability": quality_score
        }
        
        if context.structure:
            report.scores["docstring_coverage"] = context.structure.has_docstring_coverage
            report.scores["type_annotation_coverage"] = context.structure.type_annotation_coverage
        
        report.recommendations = self._generate_recommendations(all_issues, context)
        
        logger.info(f"代码质量审查完成: {report.total_issues} 个质量问题")
        
        return report
    
    def _pattern_based_analysis(self, context: ReviewContext) -> List[ReviewIssue]:
        """基于模式的分析"""
        issues: List[ReviewIssue] = []
        
        lines = context.source_code.split('\n')
        
        for pattern_name, pattern_info in self.CODE_QUALITY_PATTERNS.items():
            try:
                pattern = pattern_info["pattern"]
                flags = re.MULTILINE if '^' in pattern or '$' in pattern else 0
                
                matches = list(re.finditer(pattern, context.source_code, flags))
                
                for match in matches:
                    line_number = context.source_code[:match.start()].count('\n') + 1
                    
                    if pattern_name == "bare_except":
                        matched_text = match.group(0)
                        if 'except' in matched_text and not re.search(r'except\s+\w+', matched_text):
                            pass
                        else:
                            continue
                    
                    if pattern_name == "line_too_long":
                        line_content = match.group(0)
                        if len(line_content.strip()) < 80:
                            continue
                    
                    if pattern_name == "single_letter_variable":
                        var_name = match.group(1)
                        common_loop_vars = ['i', 'j', 'k', 'n', 'm', 'x', 'y', 'z', '_']
                        if var_name in common_loop_vars:
                            continue
                    
                    issue = ReviewIssue(
                        severity=pattern_info["severity"],
                        category="best_practice",
                        title=pattern_info["title"],
                        description=pattern_info["description"],
                        line_number=line_number,
                        code_snippet=self._get_code_snippet(lines, line_number),
                        suggested_fix=pattern_info["suggested_fix"],
                        confidence=0.8,
                        source="pattern_analysis"
                    )
                    issues.append(issue)
                    
            except Exception as e:
                logger.warning(f"模式 {pattern_name} 分析出错: {e}")
        
        return issues
    
    def _naming_convention_check(self, context: ReviewContext) -> List[ReviewIssue]:
        """命名规范检查"""
        issues: List[ReviewIssue] = []
        
        if not context.structure:
            return issues
        
        lines = context.source_code.split('\n')
        
        import re
        
        for cls in context.structure.classes:
            class_name = cls.name
            if not re.match(self.NAMING_CONVENTIONS["class_name"], class_name):
                issue = ReviewIssue(
                    severity="low",
                    category="style",
                    title=f"类名 '{class_name}' 不符合PEP 8命名规范",
                    description="类名应该使用PascalCase（大驼峰命名法），每个单词首字母大写，不使用下划线。",
                    line_number=cls.line_number,
                    code_snippet=self._get_code_snippet(lines, cls.line_number),
                    suggested_fix="将类名改为PascalCase格式，例如 'MyClass' 而非 'my_class' 或 'myClass'。",
                    confidence=0.9,
                    source="naming_check"
                )
                issues.append(issue)
        
        def check_function_names(functions, prefix: str = ""):
            for func in functions:
                func_name = func.name
                
                if func_name.startswith('_') and not func_name.startswith('__'):
                    continue
                
                if func_name.startswith('__') and func_name.endswith('__'):
                    continue
                
                if not re.match(self.NAMING_CONVENTIONS["function_name"], func_name):
                    issue = ReviewIssue(
                        severity="low",
                        category="style",
                        title=f"{prefix}函数名 '{func_name}' 不符合PEP 8命名规范",
                        description="函数名应该使用snake_case（小写下划线命名法），全部小写，单词之间用下划线分隔。",
                        line_number=func.line_number,
                        code_snippet=self._get_code_snippet(lines, func.line_number),
                        suggested_fix="将函数名改为snake_case格式，例如 'my_function' 而非 'myFunction' 或 'MyFunction'。",
                        confidence=0.9,
                        source="naming_check"
                    )
                    issues.append(issue)
                
                check_function_names(func.nested_functions, f"嵌套函数{prefix}")
        
        check_function_names(context.structure.functions)
        
        for cls in context.structure.classes:
            check_function_names(cls.methods, f"类{cls.name}的")
        
        return issues
    
    def _docstring_coverage_check(self, context: ReviewContext) -> List[ReviewIssue]:
        """文档字符串覆盖率检查"""
        issues: List[ReviewIssue] = []
        
        if not context.structure:
            return issues
        
        lines = context.source_code.split('\n')
        
        if not context.structure.module_docstring:
            issue = ReviewIssue(
                severity="low",
                category="documentation",
                title="模块缺少文档字符串",
                description="模块应该有文档字符串说明其用途和内容。",
                line_number=1,
                code_snippet=self._get_code_snippet(lines, 1),
                suggested_fix="在文件开头添加模块文档字符串，说明模块的用途、主要类和函数。",
                confidence=0.9,
                source="docstring_check"
            )
            issues.append(issue)
        
        def check_func_docstrings(functions, prefix: str = ""):
            for func in functions:
                if func.name.startswith('_'):
                    continue
                
                if not func.has_docstring:
                    issue = ReviewIssue(
                        severity="low",
                        category="documentation",
                        title=f"{prefix}函数 '{func.name}' 缺少文档字符串",
                        description="公共函数应该有文档字符串说明其用途、参数和返回值。",
                        line_number=func.line_number,
                        code_snippet=self._get_code_snippet(lines, func.line_number),
                        suggested_fix="添加文档字符串，说明函数的用途、参数（类型、含义）、返回值（类型、含义）以及可能抛出的异常。",
                        confidence=0.9,
                        source="docstring_check"
                    )
                    issues.append(issue)
                
                check_func_docstrings(func.nested_functions, f"嵌套函数{prefix}")
        
        check_func_docstrings(context.structure.functions)
        
        for cls in context.structure.classes:
            if not cls.has_docstring and not cls.name.startswith('_'):
                issue = ReviewIssue(
                    severity="low",
                    category="documentation",
                    title=f"类 '{cls.name}' 缺少文档字符串",
                    description="公共类应该有文档字符串说明其用途和主要方法。",
                    line_number=cls.line_number,
                    code_snippet=self._get_code_snippet(lines, cls.line_number),
                    suggested_fix="添加文档字符串，说明类的用途、属性和主要方法。",
                    confidence=0.9,
                    source="docstring_check"
                )
                issues.append(issue)
            
            check_func_docstrings(cls.methods, f"类{cls.name}的")
        
        return issues
    
    def _quality_hotspot_check(self, context: ReviewContext) -> List[ReviewIssue]:
        """质量热点检查"""
        issues: List[ReviewIssue] = []
        
        if not context.structure:
            return issues
        
        quality_hotspots = self.ast_analyzer.get_quality_issues(context.structure)
        lines = context.source_code.split('\n')
        
        for hotspot in quality_hotspots:
            issue = ReviewIssue(
                severity=hotspot.get("severity", "low"),
                category="maintainability",
                title=f"质量问题: {hotspot.get('type', 'unknown')}",
                description=hotspot.get("description", ""),
                line_number=hotspot.get("line_number"),
                code_snippet=self._get_code_snippet(lines, hotspot.get("line_number", 0)) if hotspot.get("line_number") else None,
                suggested_fix="请审查并改进此代码的质量",
                confidence=0.7,
                source="quality_hotspot_analysis"
            )
            issues.append(issue)
        
        return issues
    
    async def _llm_analysis(self, context: ReviewContext) -> List[ReviewIssue]:
        """LLM增强分析"""
        issues: List[ReviewIssue] = []
        
        try:
            code_preview = context.source_code[:6000]
            
            prompt = f"""请审查以下Python代码的质量和可维护性：

**代码：**
```python
{code_preview}
```

请从以下方面审查：
1. 代码结构和组织
2. 可读性和命名
3. 错误处理
4. 代码重复
5. 设计模式使用
6. 可测试性

以JSON格式输出：
{{
    "issues": [
        {{
            "title": "问题标题",
            "description": "详细描述",
            "severity": "high/medium/low",
            "line_number": 1,
            "suggested_fix": "改进建议"
        }}
    ]
}}
"""
            
            messages = [
                ChatMessage(
                    role="system",
                    content="你是一位资深代码审查专家，擅长评估代码质量和可维护性。"
                ),
                ChatMessage(role="user", content=prompt)
            ]
            
            response = await self.llm_client.chat(
                messages,
                temperature=0.3,
                max_tokens=2048
            )
            
            from ai_code_workshop.utils.helpers import parse_json_response
            
            parsed, error = parse_json_response(response.content)
            
            if parsed and "issues" in parsed:
                for issue_data in parsed.get("issues", []):
                    issue = ReviewIssue(
                        severity=issue_data.get("severity", "medium").lower(),
                        category="best_practice",
                        title=issue_data.get("title", "未命名质量问题"),
                        description=issue_data.get("description", ""),
                        line_number=issue_data.get("line_number"),
                        suggested_fix=issue_data.get("suggested_fix", ""),
                        confidence=0.6,
                        source="llm_analysis"
                    )
                    issues.append(issue)
                    
        except Exception as e:
            logger.warning(f"LLM质量分析出错: {e}")
        
        return issues
    
    def _generate_findings(
        self,
        context: ReviewContext,
        issues: List[ReviewIssue]
    ) -> List[ReviewFinding]:
        """生成正面发现"""
        findings: List[ReviewFinding] = []
        
        high_count = sum(1 for i in issues if i.severity == "high")
        critical_count = sum(1 for i in issues if i.severity == "critical")
        
        if critical_count == 0 and high_count < 3:
            findings.append(ReviewFinding(
                title="代码质量整体良好",
                description="没有发现严重的质量问题",
                confidence=0.7
            ))
        
        if context.structure:
            docstring_coverage = context.structure.has_docstring_coverage
            if docstring_coverage >= 0.5:
                findings.append(ReviewFinding(
                    title="文档覆盖率良好",
                    description=f"文档字符串覆盖率为 {docstring_coverage:.1%}",
                    confidence=0.8
                ))
        
        return findings
    
    def _generate_summary(
        self,
        context: ReviewContext,
        issues: List[ReviewIssue]
    ) -> str:
        """生成审查摘要"""
        critical_count = sum(1 for i in issues if i.severity == "critical")
        high_count = sum(1 for i in issues if i.severity == "high")
        medium_count = sum(1 for i in issues if i.severity == "medium")
        low_count = sum(1 for i in issues if i.severity in ["low", "info"])
        
        parts = [f"代码质量审查完成，共发现 {len(issues)} 个问题。"]
        
        if critical_count > 0:
            parts.append(f"🚨 {critical_count} 个严重问题需要立即处理。")
        
        if high_count > 0:
            parts.append(f"⚡ {high_count} 个高危问题。")
        
        if medium_count > 0:
            parts.append(f"📝 {medium_count} 个中等问题。")
        
        if low_count > 0:
            parts.append(f"💡 {low_count} 个低优先级问题。")
        
        if context.structure:
            parts.append(f"文档覆盖率: {context.structure.has_docstring_coverage:.1%}")
            parts.append(f"类型注解覆盖率: {context.structure.type_annotation_coverage:.1%}")
        
        return " ".join(parts)
    
    def _generate_recommendations(
        self,
        issues: List[ReviewIssue],
        context: ReviewContext
    ) -> List[str]:
        """生成建议"""
        recommendations: List[str] = []
        
        critical_issues = [i for i in issues if i.severity == "critical"]
        if critical_issues:
            recommendations.append(f"立即处理 {len(critical_issues)} 个严重问题。")
        
        bare_except_issues = [i for i in issues if "裸except" in i.title or "bare except" in i.title.lower()]
        if bare_except_issues:
            recommendations.append("将所有裸except语句改为捕获具体的异常类型。")
        
        mutable_default_issues = [i for i in issues if "可变默认参数" in i.title or "mutable default" in i.title.lower()]
        if mutable_default_issues:
            recommendations.append("修复所有可变默认参数，使用None作为默认值，在函数内部创建可变对象。")
        
        wildcard_import_issues = [i for i in issues if "通配符导入" in i.title or "wildcard import" in i.title.lower()]
        if wildcard_import_issues:
            recommendations.append("将通配符导入改为明确的导入列表。")
        
        docstring_issues = [i for i in issues if i.category == "documentation"]
        if docstring_issues:
            recommendations.append(f"为 {len(docstring_issues)} 个缺少文档的元素添加文档字符串。")
        
        print_issues = [i for i in issues if "print" in i.title.lower()]
        if print_issues:
            recommendations.append("考虑使用logging模块替代print语句进行生产环境日志记录。")
        
        if context.structure:
            if context.structure.has_docstring_coverage < self._min_docstring_coverage:
                recommendations.append("提高文档字符串覆盖率，目标至少30%。")
        
        if not issues:
            recommendations.append("代码质量状况良好，建议定期进行代码审查。")
        
        return recommendations
    
    def _calculate_quality_score(self, report: ReviewReport, context: ReviewContext) -> float:
        """计算质量分数"""
        base_score = 100.0
        
        base_score -= report.critical_issues * 20
        base_score -= report.high_issues * 10
        base_score -= report.medium_issues * 5
        base_score -= report.low_issues * 2
        
        if context.structure:
            docstring_coverage = context.structure.has_docstring_coverage
            if docstring_coverage < 0.3:
                base_score -= 10
            elif docstring_coverage > 0.7:
                base_score += 5
        
        return max(0.0, min(100.0, base_score)) / 100.0
