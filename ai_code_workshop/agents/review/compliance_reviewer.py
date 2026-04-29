"""合规审查器 - 专门负责代码合规性和编码规范检查"""

from typing import List, Optional, Dict, Any, Set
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
class ComplianceReviewer(BaseReviewer):
    """合规审查器"""
    
    reviewer_name: str = "ComplianceReviewer"
    reviewer_type: str = "compliance"
    
    PEP8_STANDARDS = {
        "max_line_length": 79,
        "max_doc_line_length": 72,
        "indent_size": 4,
        "blank_lines_top_level": 2,
        "blank_lines_method": 1,
        "max_function_arguments": 5,
        "max_nesting_depth": 3
    }
    
    NAMING_STANDARDS = {
        "module_name": r'^[a-z_][a-z0-9_]*$',
        "class_name": r'^[A-Z][a-zA-Z0-9]*$',
        "function_name": r'^[a-z_][a-z0-9_]*$',
        "constant_name": r'^[A-Z_][A-Z0-9_]*$',
        "instance_var_name": r'^[a-z_][a-z0-9_]*$',
    }
    
    COMPLIANCE_PATTERNS = {
        "indentation_tabs": {
            "pattern": r'^\t',
            "severity": "medium",
            "title": "使用制表符而非空格",
            "description": "PEP 8建议使用4个空格进行缩进，而不是制表符。混合使用制表符和空格可能导致问题。",
            "suggested_fix": "将所有制表符替换为4个空格。大多数编辑器支持自动转换。"
        },
        "trailing_whitespace": {
            "pattern": r'[ \t]+$',
            "severity": "low",
            "title": "行尾有多余的空白字符",
            "description": "行尾的空白字符是不必要的，应该被移除。",
            "suggested_fix": "移除所有行尾的空白字符。"
        },
        "missing_final_newline": {
            "pattern": r'[^\n]$',
            "severity": "low",
            "title": "文件缺少末尾换行符",
            "description": "文件应该以单个换行符结尾。",
            "suggested_fix": "在文件末尾添加一个换行符。"
        },
        "multiple_blank_lines": {
            "pattern": r'\n{4,}',
            "severity": "low",
            "title": "过多的空行",
            "description": "PEP 8建议函数之间使用2个空行，方法之间使用1个空行。避免过多的空行。",
            "suggested_fix": "将多余的空行减少到符合PEP 8标准的数量。"
        },
        "space_after_comma": {
            "pattern": r',(?=[^\s\)])',
            "severity": "low",
            "title": "逗号后缺少空格",
            "description": "逗号后应该有一个空格，除非在行尾或在括号内。",
            "suggested_fix": "在逗号后添加空格。"
        },
        "space_around_operator": {
            "pattern": r'(?<![+\-*/%=<>!&|^~])([+\-*/%=<>!&|^~]+)(?![+\-*/%=<>!&|^~\s])',
            "severity": "low",
            "title": "运算符周围缺少空格",
            "description": "二元运算符周围应该有空格，如赋值运算符(=)、比较运算符(==, <, >)等。",
            "suggested_fix": "在二元运算符周围添加空格。"
        },
        "space_before_colon": {
            "pattern": r'[a-zA-Z0-9_]\s+:',
            "severity": "low",
            "title": "冒号前有多余空格",
            "description": "冒号前不应该有空格，除非在切片或字典中。",
            "suggested_fix": "移除冒号前的多余空格。"
        },
        "single_quote_docstring": {
            "pattern": r'(?:def|class)\s+\w+[^:]*:\s*\n\s+[^\'"]*?\'[^\']{3,}\'',
            "severity": "low",
            "title": "使用单引号的文档字符串",
            "description": "PEP 257建议对文档字符串使用三双引号(\"\"\")而非三单引号(''')。",
            "suggested_fix": "将文档字符串的引号改为三双引号。"
        },
        "comparison_with_none": {
            "pattern": r'==\s*None|\s*None\s*==',
            "severity": "low",
            "title": "使用==比较None",
            "description": "应该使用'is None'而非'== None'来比较None。",
            "suggested_fix": "将'== None'改为'is None'，将'!= None'改为'is not None'。"
        },
        "comparison_with_true_false": {
            "pattern": r'==\s*(True|False)|\s*(True|False)\s*==',
            "severity": "low",
            "title": "使用==比较布尔值",
            "description": "应该直接使用布尔值进行判断，而非与True/False比较。",
            "suggested_fix": "将'== True'改为更直接的条件判断，或使用'is True'。"
        },
        "not_is_comparison": {
            "pattern": r'not\s+\w+\s+is\s+|is\s+not\s+\w+',
            "severity": "low",
            "title": "使用'not x is y'而非'x is not y'",
            "description": "应该使用'is not'而非'not ... is'来提高可读性。",
            "suggested_fix": "将'not x is y'改为'x is not y'。"
        },
        "import_on_same_line": {
            "pattern": r'import\s+\w+,\s*\w+',
            "severity": "low",
            "title": "多个导入在同一行",
            "description": "PEP 8建议每个导入单独占一行。",
            "suggested_fix": "将多个导入拆分为单独的行。"
        },
        "import_order": {
            "pattern": r'from\s+\w+\s+import.*\nimport\s+\w+',
            "severity": "low",
            "title": "导入顺序不符合规范",
            "description": "PEP 8建议导入顺序为：标准库、第三方库、本地应用。每组之间应有空行。",
            "suggested_fix": "按标准库、第三方库、本地应用的顺序重新组织导入，每组之间添加空行。"
        },
        "bare_raise": {
            "pattern": r'raise\s*[^E]',
            "severity": "medium",
            "title": "可能存在裸raise或无效的raise",
            "description": "raise语句应该抛出具体的异常实例或类型。",
            "suggested_fix": "确保raise语句抛出具体的异常类型或实例，如raise ValueError('message')。"
        },
        "exception_too_broad": {
            "pattern": r'except\s+Exception\s*:',
            "severity": "medium",
            "title": "捕获过于宽泛的异常",
            "description": "捕获Exception可能隐藏真正的问题。应该只捕获你预期会发生的特定异常。",
            "suggested_fix": "捕获更具体的异常类型，如ValueError, TypeError等。"
        },
        "silent_exception": {
            "pattern": r'except[^:]*:\s*\n\s*(?:#.*\n\s*)*pass\s*(?:\n|$)',
            "severity": "medium",
            "title": "静默异常处理",
            "description": "空的except块会静默忽略异常，使调试变得困难。",
            "suggested_fix": "至少记录异常日志，或重新抛出异常。不要使用空的pass。"
        }
    }
    
    LINTER_MAPPING = {
        "E101": "indentation_tabs",
        "E111": "indentation",
        "E112": "expected_indented_block",
        "E113": "unexpected_indentation",
        "E121": "continuation_indentation",
        "E122": "missing_indentation",
        "E123": "closing_bracket_indentation",
        "E124": "closing_bracket_same_line",
        "E125": "continuation_indentation",
        "E126": "continuation_over_indentation",
        "E127": "continuation_over_indentation",
        "E128": "continuation_missing_indentation",
        "E129": "visual_indentation",
        "E131": "hanging_indentation",
        "E133": "closing_bracket_missing_indentation",
        "E201": "whitespace_after_bracket",
        "E202": "whitespace_before_bracket",
        "E203": "whitespace_before_colon",
        "E211": "whitespace_before_keyword",
        "E221": "multiple_spaces_before_operator",
        "E222": "multiple_spaces_after_operator",
        "E223": "tab_before_operator",
        "E224": "tab_after_operator",
        "E225": "missing_whitespace_around_operator",
        "E226": "missing_whitespace_around_arithmetic_operator",
        "E227": "missing_whitespace_around_bitwise_or_shift_operator",
        "E228": "missing_whitespace_around_modulo_operator",
        "E231": "missing_whitespace_after_comma_semicolon_colon",
        "E241": "multiple_spaces_after_colon",
        "E242": "tab_after_colon",
        "E251": "unexpected_spaces_around_keyword_or_equal",
        "E261": "at_least_two_spaces_before_inline_comment",
        "E262": "inline_comment_should_start_with_one_space",
        "E265": "block_comment_should_start_with_one_space",
        "E266": "too_many_leading_sharp_signs",
        "E271": "multiple_spaces_after_keyword",
        "E272": "multiple_spaces_before_keyword",
        "E273": "tab_after_keyword",
        "E274": "tab_before_keyword",
        "E275": "missing_whitespace_after_keyword",
        "E301": "expected_blank_line",
        "E302": "expected_2_blank_lines",
        "E303": "too_many_blank_lines",
        "E304": "blank_lines_after_decorator",
        "E305": "expected_2_blank_lines_after_class",
        "E306": "expected_1_blank_line",
        "E401": "multiple_imports_on_one_line",
        "E402": "module_level_import_not_at_top",
        "E501": "line_too_long",
        "E502": "backslash_continuation_missing_whitespace",
        "E701": "multiple_statements_on_one_line",
        "E702": "semicolon_missing_whitespace",
        "E703": "statement_ends_with_semicolon",
        "E704": "def_statement_without_newline_after_decorator",
        "E711": "comparison_to_none_should_be_using_is",
        "E712": "comparison_to_true_should_be_using_is_or_cond",
        "E713": "test_for_membership_should_be_using_in",
        "E714": "test_for_object_identity_should_be_using_is_not",
        "E721": "do_not_compare_types",
        "E722": "do_not_use_bare_except",
        "E731": "do_not_assign_lambda_expression_use_def",
        "E741": "ambiguous_variable_name",
        "E742": "ambiguous_class_name",
        "E743": "ambiguous_function_name",
        "W191": "indentation_contains_tabs",
        "W291": "trailing_whitespace",
        "W292": "no_newline_at_end_of_file",
        "W293": "blank_line_contains_whitespace",
        "W391": "blank_line_at_end_of_file",
        "W503": "line_break_before_binary_operator",
        "W504": "line_break_after_binary_operator",
        "W505": "docstring_line_too_long",
        "W601": "deprecated_has_key",
        "W602": "deprecated_raise_syntax",
        "W603": "deprecated_inequality_syntax",
        "W604": "deprecated_backticks",
        "W605": "invalid_escape_sequence",
        "W606": "deprecated_assert_equal",
    }
    
    def __init__(
        self,
        ast_analyzer=None,
        rule_engine=None,
        llm_client: Optional[LLMClient] = None
    ):
        super().__init__(ast_analyzer, rule_engine)
        
        self.llm_client = llm_client or get_llm_client()
        
        self._enable_pep8_check = True
        self._enable_naming_check = True
        self._enable_import_check = True
        self._enable_llm_analysis = False
        
        self._standard = "PEP 8"
    
    async def review(self, context: ReviewContext) -> ReviewReport:
        """执行合规审查"""
        await self._prepare_context(context)
        
        all_issues: List[ReviewIssue] = []
        
        if self._enable_pep8_check:
            pep8_issues = self._pep8_compliance_check(context)
            all_issues.extend(pep8_issues)
        
        if self._enable_naming_check:
            naming_issues = self._naming_compliance_check(context)
            all_issues.extend(naming_issues)
        
        if self._enable_import_check:
            import_issues = self._import_compliance_check(context)
            all_issues.extend(import_issues)
        
        pattern_issues = self._pattern_based_analysis(context)
        all_issues.extend(pattern_issues)
        
        findings = self._generate_findings(context, all_issues)
        
        report = self._create_report(
            issues=all_issues,
            findings=findings,
            summary=self._generate_summary(context, all_issues)
        )
        
        compliance_score = self._calculate_compliance_score(report)
        report.scores = {
            "compliance": compliance_score,
            "pep8_compliance": compliance_score
        }
        
        report.recommendations = self._generate_recommendations(all_issues)
        
        logger.info(f"合规审查完成: {report.total_issues} 个合规问题")
        
        return report
    
    def _pep8_compliance_check(self, context: ReviewContext) -> List[ReviewIssue]:
        """PEP 8合规性检查"""
        issues: List[ReviewIssue] = []
        
        lines = context.source_code.split('\n')
        
        for line_num, line in enumerate(lines, 1):
            if len(line) > self.PEP8_STANDARDS["max_line_length"]:
                if not line.lstrip().startswith('#'):
                    issue = ReviewIssue(
                        severity="low",
                        category="style",
                        title=f"行过长",
                        description=f"行长度为 {len(line)} 字符，超过PEP 8建议的 {self.PEP8_STANDARDS['max_line_length']} 字符。",
                        line_number=line_num,
                        code_snippet=self._get_code_snippet(lines, line_num),
                        suggested_fix="将长行拆分为多行，使用括号隐式续行或使用反斜杠（不推荐）。",
                        confidence=0.9,
                        source="pep8_check"
                    )
                    issues.append(issue)
            
            if line.lstrip().startswith('#') and len(line) > self.PEP8_STANDARDS["max_doc_line_length"]:
                issue = ReviewIssue(
                    severity="low",
                    category="style",
                    title=f"注释行过长",
                    description=f"注释行长度为 {len(line)} 字符，超过建议的 {self.PEP8_STANDARDS['max_doc_line_length']} 字符。",
                    line_number=line_num,
                    code_snippet=self._get_code_snippet(lines, line_num),
                    suggested_fix="将长注释拆分为多行。",
                    confidence=0.9,
                    source="pep8_check"
                )
                issues.append(issue)
            
            stripped = line.rstrip()
            if stripped != line and line.strip():
                issue = ReviewIssue(
                    severity="low",
                    category="style",
                    title="行尾有多余的空白字符",
                    description="行尾的空白字符是不必要的。",
                    line_number=line_num,
                    code_snippet=self._get_code_snippet(lines, line_num),
                    suggested_fix="移除行尾的空白字符。",
                    confidence=0.9,
                    source="pep8_check"
                )
                issues.append(issue)
        
        blank_line_count = 0
        in_comment = False
        
        for line_num, line in enumerate(lines, 1):
            if not line.strip():
                blank_line_count += 1
                continue
            
            if blank_line_count > 2:
                if 'def' in line or 'class' in line:
                    pass
                else:
                    if blank_line_count > 3:
                        issue = ReviewIssue(
                            severity="low",
                            category="style",
                            title=f"过多的空行",
                            description=f"有 {blank_line_count} 个连续空行，PEP 8建议函数之间使用2个空行，方法之间使用1个空行。",
                            line_number=max(1, line_num - blank_line_count),
                            code_snippet=self._get_code_snippet(lines, max(1, line_num - blank_line_count)),
                            suggested_fix="将多余的空行减少到符合PEP 8标准的数量。",
                            confidence=0.8,
                            source="pep8_check"
                        )
                        issues.append(issue)
            
            blank_line_count = 0
        
        return issues
    
    def _naming_compliance_check(self, context: ReviewContext) -> List[ReviewIssue]:
        """命名合规性检查"""
        issues: List[ReviewIssue] = []
        
        if not context.structure:
            return issues
        
        lines = context.source_code.split('\n')
        import re
        
        for cls in context.structure.classes:
            class_name = cls.name
            
            if not re.match(self.NAMING_STANDARDS["class_name"], class_name):
                if class_name.startswith('_'):
                    pass
                elif class_name.startswith('__') and class_name.endswith('__'):
                    pass
                else:
                    issue = ReviewIssue(
                        severity="low",
                        category="style",
                        title=f"类名 '{class_name}' 不符合PEP 8命名规范",
                        description="类名应该使用PascalCase（大驼峰命名法），每个单词首字母大写。",
                        line_number=cls.line_number,
                        code_snippet=self._get_code_snippet(lines, cls.line_number),
                        suggested_fix="将类名改为PascalCase格式。",
                        confidence=0.9,
                        source="naming_check"
                    )
                    issues.append(issue)
        
        def check_function_names(functions, prefix: str = ""):
            for func in functions:
                func_name = func.name
                
                if func_name.startswith('_'):
                    continue
                
                if func_name.startswith('__') and func_name.endswith('__'):
                    continue
                
                if not re.match(self.NAMING_STANDARDS["function_name"], func_name):
                    if func_name.isupper() and '_' in func_name:
                        pass
                    else:
                        issue = ReviewIssue(
                            severity="low",
                            category="style",
                            title=f"{prefix}函数名 '{func_name}' 不符合PEP 8命名规范",
                            description="函数名应该使用snake_case（小写下划线命名法），全部小写，单词之间用下划线分隔。",
                            line_number=func.line_number,
                            code_snippet=self._get_code_snippet(lines, func.line_number),
                            suggested_fix="将函数名改为snake_case格式。",
                            confidence=0.9,
                            source="naming_check"
                        )
                        issues.append(issue)
                
                check_function_names(func.nested_functions, f"嵌套函数{prefix}")
        
        check_function_names(context.structure.functions)
        
        for cls in context.structure.classes:
            check_function_names(cls.methods, f"类{cls.name}的")
        
        return issues
    
    def _import_compliance_check(self, context: ReviewContext) -> List[ReviewIssue]:
        """导入合规性检查"""
        issues: List[ReviewIssue] = []
        
        if not context.structure:
            return issues
        
        lines = context.source_code.split('\n')
        
        imports_by_type = {
            "stdlib": [],
            "third_party": [],
            "local": []
        }
        
        stdlib_modules = {
            'os', 'sys', 're', 'json', 'csv', 'datetime', 'time', 'math', 'random',
            'collections', 'itertools', 'functools', 'operator', 'copy', 'pickle',
            'sqlite3', 'logging', 'unittest', 'doctest', 'argparse', 'getopt',
            'configparser', 'hashlib', 'hmac', 'secrets', 'ssl', 'socket',
            'threading', 'multiprocessing', 'concurrent', 'asyncio', 'signal',
            'subprocess', 'shutil', 'tempfile', 'pathlib', 'glob', 'fnmatch',
            'linecache', 'traceback', 'warnings', 'abc', 'enum', 'typing',
            'dataclasses', 'contextlib', 'weakref', 'gc', 'inspect',
            'pkgutil', 'importlib', 'zipfile', 'tarfile', 'bz2', 'gzip',
            'lzma', 'struct', 'codecs', 'unicodedata', 'string', 'difflib',
            'textwrap', 'heapq', 'bisect', 'array', 'queue', 'sched',
            'dbm', 'msvcrt', 'termios', 'fcntl', 'pwd', 'grp', 'spwd',
            'resource', 'syslog', 'crypt', 'mmap', 'readline', 'rlcompleter'
        }
        
        for imp in context.structure.imports:
            module_parts = imp.module_name.split('.')
            root_module = module_parts[0]
            
            if root_module in stdlib_modules:
                imports_by_type["stdlib"].append(imp)
            elif root_module.startswith('_'):
                imports_by_type["local"].append(imp)
            else:
                imports_by_type["third_party"].append(imp)
        
        in_import_section = False
        current_type = None
        types_order = ["stdlib", "third_party", "local"]
        type_names = {"stdlib": "标准库", "third_party": "第三方库", "local": "本地模块"}
        
        for imp in context.structure.imports:
            pass
        
        for imp in context.structure.imports:
            if ',' in str(imp.names) or (not imp.is_from_import and ',' in imp.module_name):
                issue = ReviewIssue(
                    severity="low",
                    category="style",
                    title="多个导入在同一行",
                    description="PEP 8建议每个导入单独占一行。",
                    line_number=imp.line_number,
                    code_snippet=self._get_code_snippet(lines, imp.line_number),
                    suggested_fix="将多个导入拆分为单独的行。",
                    confidence=0.9,
                    source="import_check"
                )
                issues.append(issue)
        
        return issues
    
    def _pattern_based_analysis(self, context: ReviewContext) -> List[ReviewIssue]:
        """基于模式的分析"""
        issues: List[ReviewIssue] = []
        
        lines = context.source_code.split('\n')
        
        for pattern_name, pattern_info in self.COMPLIANCE_PATTERNS.items():
            try:
                pattern = pattern_info["pattern"]
                flags = re.MULTILINE if '^' in pattern or '$' in pattern else 0
                
                matches = list(re.finditer(pattern, context.source_code, flags))
                
                for match in matches:
                    line_number = context.source_code[:match.start()].count('\n') + 1
                    
                    if pattern_name == "multiple_blank_lines":
                        match_text = match.group(0)
                        if match_text.count('\n') <= 3:
                            continue
                    
                    issue = ReviewIssue(
                        severity=pattern_info["severity"],
                        category="style",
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
    
    def _generate_findings(
        self,
        context: ReviewContext,
        issues: List[ReviewIssue]
    ) -> List[ReviewFinding]:
        """生成正面发现"""
        findings: List[ReviewFinding] = []
        
        high_count = sum(1 for i in issues if i.severity == "high")
        critical_count = sum(1 for i in issues if i.severity == "critical")
        
        if critical_count == 0 and high_count == 0:
            findings.append(ReviewFinding(
                title="代码符合基本编码规范",
                description="没有发现严重的合规性问题",
                confidence=0.7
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
        
        parts = [f"合规审查完成，共发现 {len(issues)} 个合规性问题。"]
        
        if high_count > 0:
            parts.append(f"⚡ {high_count} 个高优先级问题。")
        
        if medium_count > 0:
            parts.append(f"📝 {medium_count} 个中等优先级问题。")
        
        if low_count > 0:
            parts.append(f"💡 {low_count} 个低优先级问题。")
        
        parts.append(f"参考标准: {self._standard}")
        
        return " ".join(parts)
    
    def _generate_recommendations(self, issues: List[ReviewIssue]) -> List[str]:
        """生成建议"""
        recommendations: List[str] = []
        
        pep8_issues = [i for i in issues if i.category == "style"]
        if pep8_issues:
            recommendations.append(f"修复 {len(pep8_issues)} 个PEP 8合规性问题。")
        
        naming_issues = [i for i in issues if "命名" in i.title or "naming" in i.title.lower()]
        if naming_issues:
            recommendations.append("统一命名规范，使用PascalCase命名类，snake_case命名函数和变量。")
        
        import_issues = [i for i in issues if "导入" in i.title or "import" in i.title.lower()]
        if import_issues:
            recommendations.append("按PEP 8标准组织导入顺序：标准库、第三方库、本地模块，每组之间空行。")
        
        whitespace_issues = [i for i in issues if "空白" in i.title or "whitespace" in i.title.lower() or "空格" in i.title]
        if whitespace_issues:
            recommendations.append("检查并修复缩进、行尾空白等格式化问题。")
        
        bare_except_issues = [i for i in issues if "裸except" in i.title or "bare except" in i.title.lower()]
        if bare_except_issues:
            recommendations.append("将所有裸except语句改为捕获具体的异常类型。")
        
        if not issues:
            recommendations.append("代码符合PEP 8编码规范。")
        
        recommendations.append("建议使用自动化工具如flake8、black、isort进行代码格式化检查。")
        
        return recommendations
    
    def _calculate_compliance_score(self, report: ReviewReport) -> float:
        """计算合规分数"""
        base_score = 100.0
        
        base_score -= report.critical_issues * 15
        base_score -= report.high_issues * 10
        base_score -= report.medium_issues * 5
        base_score -= report.low_issues * 2
        
        return max(0.0, min(100.0, base_score)) / 100.0
