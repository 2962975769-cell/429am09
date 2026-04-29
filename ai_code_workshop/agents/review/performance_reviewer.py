"""性能审查器 - 专门负责代码性能分析"""

from typing import List, Optional, Dict, Any, Tuple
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
class PerformanceReviewer(BaseReviewer):
    """性能审查器"""
    
    reviewer_name: str = "PerformanceReviewer"
    reviewer_type: str = "performance"
    
    PERFORMANCE_PATTERNS = {
        "nested_loops": {
            "pattern": r'for\s+\w+\s+in\s+[^:]+:\s*\n\s+for\s+\w+\s+in\s+[^:]+:\s*\n\s+for\s+\w+\s+in',
            "severity": "high",
            "title": "检测到多层嵌套循环",
            "description": "三层或更多层嵌套循环可能导致O(n³)或更高的时间复杂度，在大数据集上性能会很差。",
            "suggested_fix": "考虑使用更高效的算法、向量化操作或数据结构优化。"
        },
        "list_append_in_loop": {
            "pattern": r'for\s+\w+\s+in\s+[^:]+:\s*\n\s+\w+\.append\s*\(',
            "severity": "low",
            "title": "在循环中使用list.append",
            "description": "在循环中频繁使用append虽然在Python中已经优化，但对于大量数据可以考虑使用列表推导式或预分配列表。",
            "suggested_fix": "考虑使用列表推导式替代，或使用extend一次添加多个元素。"
        },
        "global_variable_in_loop": {
            "pattern": r'for\s+\w+\s+in\s+[^:]+:\s*\n\s+.*global\s+\w+',
            "severity": "medium",
            "title": "在循环中访问全局变量",
            "description": "在循环中访问全局变量比访问局部变量慢，因为Python需要在每次迭代时进行名称查找。",
            "suggested_fix": "将全局变量赋值给局部变量，在循环中使用局部变量。"
        },
        "inefficient_string_concat": {
            "pattern": r'for\s+\w+\s+in\s+[^:]+:\s*\n\s+\w+\s*\+=\s*[\'"]',
            "severity": "medium",
            "title": "在循环中使用字符串拼接",
            "description": "在循环中使用+=进行字符串拼接效率低下，因为字符串是不可变的，每次拼接都会创建新字符串。",
            "suggested_fix": "使用列表收集所有字符串片段，最后用str.join()一次性拼接。"
        },
        "try_except_in_loop": {
            "pattern": r'for\s+\w+\s+in\s+[^:]+:\s*\n\s+try\s*:',
            "severity": "low",
            "title": "在循环内部使用try-except",
            "description": "在循环内部使用try-except块会增加每次迭代的开销，特别是当异常频繁发生时。",
            "suggested_fix": "如果可能，将try-except移到循环外部，或使用条件判断替代异常处理。"
        },
        "attribute_lookup_in_loop": {
            "pattern": r'for\s+\w+\s+in\s+[^:]+:\s*\n\s+\w+\.\w+\.\w+',
            "severity": "low",
            "title": "在循环中进行深层属性访问",
            "description": "在循环中进行多次属性查找（如obj.attr.subattr）会增加开销。",
            "suggested_fix": "在循环外部将常用属性缓存到局部变量中。"
        },
        "range_len_pattern": {
            "pattern": r'for\s+\w+\s+in\s+range\s*\(\s*len\s*\(',
            "severity": "low",
            "title": "使用range(len())模式",
            "description": "使用range(len(sequence))不如直接迭代序列或使用enumerate()高效和Pythonic。",
            "suggested_fix": "使用for item in sequence或for index, item in enumerate(sequence)替代。"
        },
        "dot_star_import": {
            "pattern": r'from\s+\w+\s+import\s+\*',
            "severity": "low",
            "title": "使用通配符导入",
            "description": "通配符导入（from module import *）会导致命名空间污染，并且可能影响导入时的性能。",
            "suggested_fix": "使用明确的导入列表，或导入模块后通过模块访问。"
        },
        "recursive_function": {
            "pattern": r'def\s+(\w+)\s*\([^)]*\):\s*\n(?:\s+.*\n)*?\s+\1\s*\(',
            "severity": "medium",
            "title": "检测到递归函数",
            "description": "递归函数可能导致栈溢出，并且在Python中递归深度有限制。对于大输入可能效率不如迭代。",
            "suggested_fix": "考虑将递归转换为迭代，或使用lru_cache装饰器缓存结果（如果适用）。"
        },
        "unoptimized_comprehension": {
            "pattern": r'\[.*for.*for.*for.*\]',
            "severity": "medium",
            "title": "检测到多层嵌套的列表推导式",
            "description": "多层嵌套的列表推导式难以理解，并且可能效率低下。",
            "suggested_fix": "考虑拆分为多个步骤，或使用生成器表达式节省内存。"
        }
    }
    
    COMPLEXITY_THRESHOLDS = {
        "cyclomatic_complexity": 10,
        "function_length": 100,
        "nested_depth": 3,
        "parameter_count": 5
    }
    
    def __init__(
        self,
        ast_analyzer=None,
        rule_engine=None,
        llm_client: Optional[LLMClient] = None
    ):
        super().__init__(ast_analyzer, rule_engine)
        
        self.llm_client = llm_client or get_llm_client()
        
        self._enable_static_analysis = True
        self._enable_complexity_analysis = True
        self._enable_llm_analysis = False
    
    async def review(self, context: ReviewContext) -> ReviewReport:
        """执行性能审查"""
        await self._prepare_context(context)
        
        all_issues: List[ReviewIssue] = []
        
        if self._enable_static_analysis:
            pattern_issues = self._pattern_based_analysis(context)
            all_issues.extend(pattern_issues)
        
        if self._enable_complexity_analysis and context.structure:
            complexity_issues = self._complexity_analysis(context)
            all_issues.extend(complexity_issues)
            
            hotspot_issues = self._hotspot_analysis(context)
            all_issues.extend(hotspot_issues)
        
        if self._enable_llm_analysis and len(all_issues) < 30:
            llm_issues = await self._llm_analysis(context)
            all_issues = self._merge_issues(all_issues, llm_issues)
        
        findings = self._generate_findings(context, all_issues)
        
        report = self._create_report(
            issues=all_issues,
            findings=findings,
            summary=self._generate_summary(context, all_issues)
        )
        
        performance_score = self._calculate_performance_score(report)
        report.scores = {"performance": performance_score}
        
        report.recommendations = self._generate_recommendations(all_issues)
        
        logger.info(f"性能审查完成: {report.total_issues} 个性能问题")
        
        return report
    
    def _pattern_based_analysis(self, context: ReviewContext) -> List[ReviewIssue]:
        """基于模式的分析"""
        issues: List[ReviewIssue] = []
        
        lines = context.source_code.split('\n')
        
        for pattern_name, pattern_info in self.PERFORMANCE_PATTERNS.items():
            try:
                pattern = pattern_info["pattern"]
                matches = list(re.finditer(pattern, context.source_code, re.MULTILINE))
                
                for match in matches:
                    line_number = context.source_code[:match.start()].count('\n') + 1
                    
                    issue = ReviewIssue(
                        severity=pattern_info["severity"],
                        category="performance",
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
    
    def _complexity_analysis(self, context: ReviewContext) -> List[ReviewIssue]:
        """复杂度分析"""
        issues: List[ReviewIssue] = []
        
        if not context.structure:
            return issues
        
        lines = context.source_code.split('\n')
        
        def check_functions(functions, prefix: str = ""):
            for func in functions:
                if func.complexity_score > self.COMPLEXITY_THRESHOLDS["cyclomatic_complexity"]:
                    issue = ReviewIssue(
                        severity="medium",
                        category="performance",
                        title=f"{prefix}函数 '{func.name}' 圈复杂度过高",
                        description=f"圈复杂度为 {func.complexity_score}，超过阈值 {self.COMPLEXITY_THRESHOLDS['cyclomatic_complexity']}。高复杂度的函数难以测试和维护，也可能影响性能。",
                        line_number=func.line_number,
                        code_snippet=self._get_code_snippet(lines, func.line_number),
                        suggested_fix="考虑将函数拆分为多个职责单一的小函数，或简化条件逻辑。",
                        confidence=0.9,
                        source="complexity_analysis"
                    )
                    issues.append(issue)
                
                if func.body_line_count > self.COMPLEXITY_THRESHOLDS["function_length"]:
                    issue = ReviewIssue(
                        severity="low",
                        category="maintainability",
                        title=f"{prefix}函数 '{func.name}' 过长",
                        description=f"函数有 {func.body_line_count} 行代码，超过阈值 {self.COMPLEXITY_THRESHOLDS['function_length']}。",
                        line_number=func.line_number,
                        code_snippet=self._get_code_snippet(lines, func.line_number),
                        suggested_fix="根据单一职责原则，将函数拆分为多个小函数。",
                        confidence=0.9,
                        source="complexity_analysis"
                    )
                    issues.append(issue)
                
                if len(func.parameters) > self.COMPLEXITY_THRESHOLDS["parameter_count"]:
                    issue = ReviewIssue(
                        severity="low",
                        category="maintainability",
                        title=f"{prefix}函数 '{func.name}' 参数过多",
                        description=f"函数有 {len(func.parameters)} 个参数，超过阈值 {self.COMPLEXITY_THRESHOLDS['parameter_count']}。",
                        line_number=func.line_number,
                        code_snippet=self._get_code_snippet(lines, func.line_number),
                        suggested_fix="考虑使用数据类(dataclass)或关键字参数来组织参数。",
                        confidence=0.9,
                        source="complexity_analysis"
                    )
                    issues.append(issue)
                
                if func.nested_functions:
                    check_functions(func.nested_functions, f"嵌套函数{prefix}")
        
        check_functions(context.structure.functions)
        
        for cls in context.structure.classes:
            check_functions(cls.methods, f"类{cls.name}的")
            
            if len(cls.methods) > 20:
                issue = ReviewIssue(
                    severity="medium",
                    category="maintainability",
                    title=f"类 '{cls.name}' 方法过多",
                    description=f"类有 {len(cls.methods)} 个方法，可能违反单一职责原则。",
                    line_number=cls.line_number,
                    code_snippet=self._get_code_snippet(lines, cls.line_number),
                    suggested_fix="考虑将类拆分为多个职责单一的类。",
                    confidence=0.8,
                    source="complexity_analysis"
                )
                issues.append(issue)
        
        for node in context.structure.control_flow_nodes:
            if node.nested_depth > self.COMPLEXITY_THRESHOLDS["nested_depth"]:
                issue = ReviewIssue(
                    severity="medium",
                    category="performance",
                    title=f"嵌套深度过高",
                    description=f"{node.node_type} 语句的嵌套深度为 {node.nested_depth}，超过阈值 {self.COMPLEXITY_THRESHOLDS['nested_depth']}。",
                    line_number=node.line_number,
                    code_snippet=self._get_code_snippet(lines, node.line_number),
                    suggested_fix="考虑提取逻辑到单独的函数，或使用提前返回简化嵌套。",
                    confidence=0.8,
                    source="complexity_analysis"
                )
                issues.append(issue)
        
        return issues
    
    def _hotspot_analysis(self, context: ReviewContext) -> List[ReviewIssue]:
        """热点分析"""
        issues: List[ReviewIssue] = []
        
        if not context.structure:
            return issues
        
        hotspots = self.ast_analyzer.get_performance_hotspots(context.structure)
        lines = context.source_code.split('\n')
        
        for hotspot in hotspots:
            issue = ReviewIssue(
                severity=hotspot.get("severity", "medium"),
                category="performance",
                title=f"性能热点: {hotspot.get('type', 'unknown')}",
                description=hotspot.get("description", ""),
                line_number=hotspot.get("line_number"),
                code_snippet=self._get_code_snippet(lines, hotspot.get("line_number", 0)) if hotspot.get("line_number") else None,
                suggested_fix="考虑优化此代码的性能",
                confidence=0.7,
                source="hotspot_analysis"
            )
            issues.append(issue)
        
        return issues
    
    async def _llm_analysis(self, context: ReviewContext) -> List[ReviewIssue]:
        """LLM增强分析"""
        issues: List[ReviewIssue] = []
        
        try:
            code_preview = context.source_code[:6000]
            
            prompt = f"""请分析以下Python代码的性能问题：

**代码：**
```python
{code_preview}
```

请找出性能瓶颈和优化机会，关注：
1. 时间复杂度问题
2. 空间复杂度问题
3. 不必要的计算
4. 低效的数据结构选择
5. 可以向量化或并行化的操作

以JSON格式输出：
{{
    "issues": [
        {{
            "title": "问题标题",
            "description": "详细描述",
            "severity": "high/medium/low",
            "line_number": 1,
            "suggested_fix": "优化建议"
        }}
    ]
}}
"""
            
            messages = [
                ChatMessage(
                    role="system",
                    content="你是一位性能优化专家，擅长识别Python代码中的性能瓶颈。"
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
                        category="performance",
                        title=issue_data.get("title", "未命名性能问题"),
                        description=issue_data.get("description", ""),
                        line_number=issue_data.get("line_number"),
                        suggested_fix=issue_data.get("suggested_fix", ""),
                        confidence=0.6,
                        source="llm_analysis"
                    )
                    issues.append(issue)
                    
        except Exception as e:
            logger.warning(f"LLM性能分析出错: {e}")
        
        return issues
    
    def _generate_findings(
        self,
        context: ReviewContext,
        issues: List[ReviewIssue]
    ) -> List[ReviewFinding]:
        """生成正面发现"""
        findings: List[ReviewFinding] = []
        
        high_count = sum(1 for i in issues if i.severity == "high")
        
        if high_count == 0:
            findings.append(ReviewFinding(
                title="没有发现严重的性能问题",
                description="代码没有明显的性能瓶颈",
                confidence=0.7
            ))
        
        if context.structure:
            avg_complexity = 0
            total_funcs = 0
            
            def count_complexity(functions):
                nonlocal avg_complexity, total_funcs
                for func in functions:
                    avg_complexity += func.complexity_score
                    total_funcs += 1
                    count_complexity(func.nested_functions)
            
            count_complexity(context.structure.functions)
            for cls in context.structure.classes:
                count_complexity(cls.methods)
            
            if total_funcs > 0:
                avg_complexity /= total_funcs
                if avg_complexity < 5:
                    findings.append(ReviewFinding(
                        title="代码复杂度控制良好",
                        description=f"平均圈复杂度为 {avg_complexity:.1f}，低于警戒值",
                        confidence=0.8
                    ))
        
        return findings
    
    def _generate_summary(
        self,
        context: ReviewContext,
        issues: List[ReviewIssue]
    ) -> str:
        """生成审查摘要"""
        high_count = sum(1 for i in issues if i.severity == "high")
        medium_count = sum(1 for i in issues if i.severity == "medium")
        low_count = sum(1 for i in issues if i.severity in ["low", "info"])
        
        parts = [f"性能审查完成，共发现 {len(issues)} 个潜在性能问题。"]
        
        if high_count > 0:
            parts.append(f"⚡ {high_count} 个高危问题可能显著影响性能。")
        
        if medium_count > 0:
            parts.append(f"📝 {medium_count} 个中等问题建议优化。")
        
        return " ".join(parts)
    
    def _generate_recommendations(self, issues: List[ReviewIssue]) -> List[str]:
        """生成建议"""
        recommendations: List[str] = []
        
        high_issues = [i for i in issues if i.severity == "high"]
        if high_issues:
            recommendations.append(f"优先优化 {len(high_issues)} 个高危性能问题，这些问题可能显著影响系统性能。")
        
        complexity_issues = [i for i in issues if "复杂度" in i.title or "complexity" in i.title.lower()]
        if complexity_issues:
            recommendations.append("考虑重构高复杂度的函数，拆分为多个职责单一的小函数。")
        
        loop_issues = [i for i in issues if "循环" in i.title or "loop" in i.title.lower() or "嵌套" in i.title]
        if loop_issues:
            recommendations.append("检查循环中的性能问题，考虑向量化或使用更高效的数据结构。")
        
        string_issues = [i for i in issues if "字符串" in i.title or "string" in i.title.lower()]
        if string_issues:
            recommendations.append("使用列表收集字符串片段，最后用str.join()一次性拼接，避免循环中的字符串拼接。")
        
        if not issues:
            recommendations.append("代码性能状况良好，建议定期进行性能基准测试。")
        
        return recommendations
    
    def _calculate_performance_score(self, report: ReviewReport) -> float:
        """计算性能分数"""
        base_score = 100.0
        
        base_score -= report.high_issues * 15
        base_score -= report.medium_issues * 7
        base_score -= report.low_issues * 3
        
        return max(0.0, min(100.0, base_score)) / 100.0
