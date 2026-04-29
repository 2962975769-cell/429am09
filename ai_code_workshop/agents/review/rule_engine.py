"""规则引擎模块 - 可配置的代码审查规则系统"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Pattern, Set, Type, Union

from loguru import logger

from ai_code_workshop.agents.review.ast_analyzer import (
    ASTAnalyzer,
    CodeStructure,
    FunctionInfo,
    ClassInfo,
    ImportInfo,
    CallInfo
)


class RuleSeverity(Enum):
    """规则严重程度"""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class RuleCategory(Enum):
    """规则类别"""
    SECURITY = "security"
    PERFORMANCE = "performance"
    CORRECTNESS = "correctness"
    STYLE = "style"
    DOCUMENTATION = "documentation"
    MAINTAINABILITY = "maintainability"
    BEST_PRACTICE = "best_practice"
    COMPATIBILITY = "compatibility"


@dataclass
class RuleMatch:
    """规则匹配结果"""
    match_id: str = field(default_factory=lambda: f"match_{datetime.now().strftime('%Y%m%d%H%M%S')}_{id(datetime.now())}")
    
    rule_id: str = ""
    rule_name: str = ""
    
    severity: RuleSeverity = RuleSeverity.MEDIUM
    category: RuleCategory = RuleCategory.BEST_PRACTICE
    
    message: str = ""
    description: str = ""
    
    line_number: Optional[int] = None
    col_offset: Optional[int] = None
    code_snippet: Optional[str] = None
    
    suggested_fix: str = ""
    fix_code: Optional[str] = None
    
    confidence: float = 0.9
    auto_fixable: bool = False
    
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseRule(ABC):
    """规则基类"""
    
    rule_id: str = ""
    rule_name: str = ""
    description: str = ""
    severity: RuleSeverity = RuleSeverity.MEDIUM
    category: RuleCategory = RuleCategory.BEST_PRACTICE
    
    enabled: bool = True
    version: str = "1.0.0"
    
    auto_fixable: bool = False
    
    def __init__(self):
        if not self.rule_id:
            self.rule_id = self.__class__.__name__.lower()
    
    @abstractmethod
    def check(self, context: "RuleContext") -> List[RuleMatch]:
        """
        执行规则检查
        
        Args:
            context: 规则上下文，包含代码结构和源码
        
        Returns:
            匹配结果列表
        """
        pass
    
    def fix(self, context: "RuleContext", match: RuleMatch) -> Optional[str]:
        """
        尝试自动修复
        
        Args:
            context: 规则上下文
            match: 匹配结果
        
        Returns:
            修复后的代码（如果支持自动修复）
        """
        return None
    
    def get_metadata(self) -> Dict[str, Any]:
        """获取规则元数据"""
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "description": self.description,
            "severity": self.severity.value,
            "category": self.category.value,
            "enabled": self.enabled,
            "version": self.version,
            "auto_fixable": self.auto_fixable
        }


@dataclass
class RuleContext:
    """规则上下文"""
    source_code: str
    structure: CodeStructure
    lines: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.lines:
            self.lines = self.source_code.split('\n')
    
    def get_line(self, line_number: int) -> str:
        """获取指定行的内容"""
        if 1 <= line_number <= len(self.lines):
            return self.lines[line_number - 1]
        return ""
    
    def get_snippet(self, line_number: int, context_lines: int = 3) -> str:
        """获取代码片段（包含上下文）"""
        start = max(1, line_number - context_lines)
        end = min(len(self.lines), line_number + context_lines)
        
        lines = []
        for i in range(start, end + 1):
            marker = ">>>" if i == line_number else "   "
            lines.append(f"{marker} {i:4d}: {self.lines[i-1]}")
        
        return "\n".join(lines)


class PatternRule(BaseRule):
    """基于正则表达式模式匹配的规则"""
    
    pattern: str = ""
    _compiled_pattern: Optional[Pattern] = None
    
    message_template: str = "发现潜在问题"
    suggested_fix_template: str = ""
    
    def __init__(self):
        super().__init__()
        if self.pattern:
            self._compiled_pattern = re.compile(self.pattern, re.MULTILINE)
    
    def check(self, context: RuleContext) -> List[RuleMatch]:
        matches = []
        
        if not self._compiled_pattern:
            return matches
        
        for match in self._compiled_pattern.finditer(context.source_code):
            line_number = context.source_code[:match.start()].count('\n') + 1
            
            rule_match = RuleMatch(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                severity=self.severity,
                category=self.category,
                message=self.message_template.format(match=match.group(0)),
                description=self.description,
                line_number=line_number,
                code_snippet=context.get_line(line_number),
                suggested_fix=self.suggested_fix_template.format(match=match.group(0)),
                auto_fixable=self.auto_fixable
            )
            matches.append(rule_match)
        
        return matches


class ImportRule(BaseRule):
    """导入检查规则"""
    
    dangerous_modules: List[str] = field(default_factory=list)
    safe_alternatives: Dict[str, str] = field(default_factory=dict)
    
    def check(self, context: RuleContext) -> List[RuleMatch]:
        matches = []
        
        for imp in context.structure.imports:
            module_name = imp.module_name.lower()
            
            for dangerous in self.dangerous_modules:
                if dangerous in module_name:
                    alternative = self.safe_alternatives.get(dangerous, "")
                    
                    rule_match = RuleMatch(
                        rule_id=self.rule_id,
                        rule_name=self.rule_name,
                        severity=self.severity,
                        category=self.category,
                        message=f"使用了潜在危险的模块: {imp.module_name}",
                        description=self.description,
                        line_number=imp.line_number,
                        code_snippet=context.get_line(imp.line_number),
                        suggested_fix=f"考虑使用替代方案: {alternative}" if alternative else "请谨慎使用此模块",
                        auto_fixable=False
                    )
                    matches.append(rule_match)
        
        return matches


class FunctionCallRule(BaseRule):
    """函数调用检查规则"""
    
    dangerous_functions: List[str] = field(default_factory=list)
    
    def check(self, context: RuleContext) -> List[RuleMatch]:
        matches = []
        
        for call in context.structure.all_calls:
            func_name = call.func_name.lower()
            
            for dangerous in self.dangerous_functions:
                if func_name == dangerous or func_name.endswith(f".{dangerous}"):
                    rule_match = RuleMatch(
                        rule_id=self.rule_id,
                        rule_name=self.rule_name,
                        severity=self.severity,
                        category=self.category,
                        message=f"调用了潜在危险的函数: {call.func_name}",
                        description=self.description,
                        line_number=call.line_number,
                        code_snippet=context.get_line(call.line_number),
                        suggested_fix=self.suggested_fix_template if hasattr(self, 'suggested_fix_template') else "",
                        auto_fixable=self.auto_fixable
                    )
                    matches.append(rule_match)
        
        return matches


class FunctionComplexityRule(BaseRule):
    """函数复杂度规则"""
    
    max_complexity: int = 10
    max_function_length: int = 100
    max_parameters: int = 5
    
    def check(self, context: RuleContext) -> List[RuleMatch]:
        matches = []
        
        def check_functions(functions: List[FunctionInfo]):
            for func in functions:
                if func.complexity_score > self.max_complexity:
                    rule_match = RuleMatch(
                        rule_id=f"{self.rule_id}_complexity",
                        rule_name=f"{self.rule_name} - 圈复杂度过高",
                        severity=RuleSeverity.MEDIUM,
                        category=RuleCategory.MAINTAINABILITY,
                        message=f"函数 '{func.name}' 圈复杂度为 {func.complexity_score}，超过阈值 {self.max_complexity}",
                        description="高复杂度的函数难以理解和维护，建议重构",
                        line_number=func.line_number,
                        code_snippet=context.get_line(func.line_number),
                        suggested_fix="考虑将函数拆分为多个职责单一的小函数，或简化逻辑",
                        auto_fixable=False
                    )
                    matches.append(rule_match)
                
                if func.body_line_count > self.max_function_length:
                    rule_match = RuleMatch(
                        rule_id=f"{self.rule_id}_length",
                        rule_name=f"{self.rule_name} - 函数过长",
                        severity=RuleSeverity.MEDIUM,
                        category=RuleCategory.MAINTAINABILITY,
                        message=f"函数 '{func.name}' 有 {func.body_line_count} 行代码，超过阈值 {self.max_function_length}",
                        description="过长的函数难以理解和维护，建议拆分",
                        line_number=func.line_number,
                        code_snippet=context.get_line(func.line_number),
                        suggested_fix="根据单一职责原则，将函数拆分为多个小函数",
                        auto_fixable=False
                    )
                    matches.append(rule_match)
                
                if len(func.parameters) > self.max_parameters:
                    rule_match = RuleMatch(
                        rule_id=f"{self.rule_id}_parameters",
                        rule_name=f"{self.rule_name} - 参数过多",
                        severity=RuleSeverity.LOW,
                        category=RuleCategory.MAINTAINABILITY,
                        message=f"函数 '{func.name}' 有 {len(func.parameters)} 个参数，超过阈值 {self.max_parameters}",
                        description="过多的参数降低了可读性和可测试性",
                        line_number=func.line_number,
                        code_snippet=context.get_line(func.line_number),
                        suggested_fix="考虑使用数据类(dataclass)或关键字参数(**kwargs)来组织参数",
                        auto_fixable=False
                    )
                    matches.append(rule_match)
                
                if func.nested_functions:
                    check_functions(func.nested_functions)
        
        check_functions(context.structure.functions)
        
        for cls in context.structure.classes:
            check_functions(cls.methods)
        
        return matches


class DocumentationRule(BaseRule):
    """文档检查规则"""
    
    min_docstring_coverage: float = 0.3
    
    def check(self, context: RuleContext) -> List[RuleMatch]:
        matches = []
        
        if not context.structure.module_docstring:
            rule_match = RuleMatch(
                rule_id=f"{self.rule_id}_module",
                rule_name=f"{self.rule_name} - 缺少模块文档",
                severity=RuleSeverity.LOW,
                category=RuleCategory.DOCUMENTATION,
                message="模块缺少文档字符串",
                description="模块应该有文档字符串说明其用途",
                line_number=1,
                code_snippet=context.get_line(1) if context.lines else "",
                suggested_fix="在文件开头添加模块文档字符串",
                auto_fixable=False
            )
            matches.append(rule_match)
        
        def check_func_docs(functions: List[FunctionInfo], prefix: str = ""):
            for func in functions:
                if not func.has_docstring and not func.name.startswith('_'):
                    rule_match = RuleMatch(
                        rule_id=f"{self.rule_id}_function",
                        rule_name=f"{self.rule_name} - 缺少函数文档",
                        severity=RuleSeverity.LOW,
                        category=RuleCategory.DOCUMENTATION,
                        message=f"{prefix}函数 '{func.name}' 缺少文档字符串",
                        description="公共函数应该有文档字符串说明其用途、参数和返回值",
                        line_number=func.line_number,
                        code_snippet=context.get_line(func.line_number),
                        suggested_fix="添加文档字符串，说明函数用途、参数和返回值",
                        auto_fixable=False
                    )
                    matches.append(rule_match)
                
                if func.nested_functions:
                    check_func_docs(func.nested_functions, f"嵌套函数{prefix}")
        
        check_func_docs(context.structure.functions)
        
        for cls in context.structure.classes:
            if not cls.has_docstring:
                rule_match = RuleMatch(
                    rule_id=f"{self.rule_id}_class",
                    rule_name=f"{self.rule_name} - 缺少类文档",
                    severity=RuleSeverity.LOW,
                    category=RuleCategory.DOCUMENTATION,
                    message=f"类 '{cls.name}' 缺少文档字符串",
                    description="类应该有文档字符串说明其用途",
                    line_number=cls.line_number,
                    code_snippet=context.get_line(cls.line_number),
                    suggested_fix="添加文档字符串说明类的用途和职责",
                    auto_fixable=False
                )
                matches.append(rule_match)
            
            check_func_docs(cls.methods, f"类{cls.name}的")
        
        return matches


class TypeAnnotationRule(BaseRule):
    """类型注解规则"""
    
    def check(self, context: RuleContext) -> List[RuleMatch]:
        matches = []
        
        def check_func_annotations(functions: List[FunctionInfo]):
            for func in functions:
                if not func.has_type_annotations and not func.name.startswith('_'):
                    rule_match = RuleMatch(
                        rule_id=self.rule_id,
                        rule_name=self.rule_name,
                        severity=RuleSeverity.LOW,
                        category=RuleCategory.BEST_PRACTICE,
                        message=f"函数 '{func.name}' 缺少类型注解",
                        description="类型注解可以提高代码可读性和IDE支持",
                        line_number=func.line_number,
                        code_snippet=context.get_line(func.line_number),
                        suggested_fix="为参数和返回值添加类型注解",
                        auto_fixable=False
                    )
                    matches.append(rule_match)
                
                if func.nested_functions:
                    check_func_annotations(func.nested_functions)
        
        check_func_annotations(context.structure.functions)
        
        for cls in context.structure.classes:
            check_func_annotations(cls.methods)
        
        return matches


BUILTIN_RULES: List[Type[BaseRule]] = []


def register_rule(rule_class: Type[BaseRule]) -> Type[BaseRule]:
    """注册规则装饰器"""
    BUILTIN_RULES.append(rule_class)
    return rule_class


@register_rule
class DangerousEvalRule(FunctionCallRule):
    """禁止使用eval规则"""
    rule_id = "dangerous_eval"
    rule_name = "禁止使用eval"
    description = "使用eval可能导致任意代码执行漏洞"
    severity = RuleSeverity.CRITICAL
    category = RuleCategory.SECURITY
    
    dangerous_functions = ["eval", "exec", "compile"]


@register_rule
class DangerousSubprocessRule(FunctionCallRule):
    """危险的subprocess调用规则"""
    rule_id = "dangerous_subprocess"
    rule_name = "危险的subprocess调用"
    description = "使用shell=True的subprocess调用可能导致命令注入"
    severity = RuleSeverity.HIGH
    category = RuleCategory.SECURITY
    
    dangerous_functions = [
        "subprocess.call",
        "subprocess.Popen",
        "subprocess.run",
        "subprocess.check_call",
        "subprocess.check_output"
    ]


@register_rule
class DangerousPickleRule(FunctionCallRule):
    """危险的pickle使用规则"""
    rule_id = "dangerous_pickle"
    rule_name = "危险的pickle使用"
    description = "反序列化不受信任的数据可能导致任意代码执行"
    severity = RuleSeverity.CRITICAL
    category = RuleCategory.SECURITY
    
    dangerous_functions = [
        "pickle.loads",
        "pickle.load",
        "marshal.loads",
        "marshal.load",
        "shelve.open"
    ]


@register_rule
class OsSystemRule(FunctionCallRule):
    """禁止使用os.system规则"""
    rule_id = "os_system"
    rule_name = "禁止使用os.system"
    description = "os.system存在命令注入风险"
    severity = RuleSeverity.HIGH
    category = RuleCategory.SECURITY
    
    dangerous_functions = ["os.system", "os.popen", "os.popen2", "os.popen3", "os.popen4"]


@register_rule
class FunctionComplexityCheckRule(FunctionComplexityRule):
    """函数复杂度检查规则"""
    rule_id = "function_complexity"
    rule_name = "函数复杂度检查"
    description = "检查函数的复杂度和长度"
    severity = RuleSeverity.MEDIUM
    category = RuleCategory.MAINTAINABILITY


@register_rule
class DocumentationCheckRule(DocumentationRule):
    """文档检查规则"""
    rule_id = "documentation"
    rule_name = "文档检查"
    description = "检查文档字符串覆盖率"
    severity = RuleSeverity.LOW
    category = RuleCategory.DOCUMENTATION


@register_rule
class TypeAnnotationCheckRule(TypeAnnotationRule):
    """类型注解检查规则"""
    rule_id = "type_annotation"
    rule_name = "类型注解检查"
    description = "检查类型注解使用情况"
    severity = RuleSeverity.LOW
    category = RuleCategory.BEST_PRACTICE


@register_rule
class HardcodedSecretRule(PatternRule):
    """硬编码密钥规则"""
    rule_id = "hardcoded_secret"
    rule_name = "硬编码密钥检测"
    description = "检测硬编码的敏感信息"
    severity = RuleSeverity.HIGH
    category = RuleCategory.SECURITY
    
    pattern = r'(?:password|secret|api_key|apikey|token|private_key|privatekey|credential)\s*[=:]\s*["\'][^"\']{8,}["\']'
    message_template = "发现可能的硬编码敏感信息: {match}"


@register_rule
class PrintStatementRule(PatternRule):
    """禁止使用print语句规则"""
    rule_id = "print_statement"
    rule_name = "生产代码中的print语句"
    description = "生产代码中应该使用logging而非print"
    severity = RuleSeverity.LOW
    category = RuleCategory.BEST_PRACTICE
    
    pattern = r'^\s*print\s*\('
    message_template = "发现print语句，请考虑使用logging模块"


@register_rule
class InsecureYamlLoadRule(PatternRule):
    """不安全的yaml.load规则"""
    rule_id = "insecure_yaml_load"
    rule_name = "不安全的yaml.load"
    description = "yaml.load在没有指定SafeLoader的情况下可能导致任意代码执行"
    severity = RuleSeverity.HIGH
    category = RuleCategory.SECURITY
    
    pattern = r'yaml\.load\s*\([^,)]+(?![^,)]*Loader\s*=\s*SafeLoader)'
    message_template = "发现不安全的yaml.load调用: {match}"
    suggested_fix_template = "使用yaml.safe_load或显式指定Loader=yaml.SafeLoader"


@register_rule
class TempfileMktempRule(FunctionCallRule):
    """不推荐使用tempfile.mktemp规则"""
    rule_id = "tempfile_mktemp"
    rule_name = "不推荐使用tempfile.mktemp"
    description = "tempfile.mktemp已被弃用，存在竞态条件漏洞"
    severity = RuleSeverity.MEDIUM
    category = RuleCategory.SECURITY
    
    dangerous_functions = ["tempfile.mktemp"]


@register_rule
class WeakCryptoRule(PatternRule):
    """弱加密算法规则"""
    rule_id = "weak_crypto"
    rule_name = "弱加密算法使用"
    description = "使用了被认为是不安全的加密算法"
    severity = RuleSeverity.HIGH
    category = RuleCategory.SECURITY
    
    pattern = r'(?:hashlib\.(?:md5|sha1)|Crypto\.Cipher\.(?:ARC2|ARC4|Blowfish|DES|CAST|RC2|RC4)\b)'
    message_template = "发现弱加密算法使用: {match}"
    suggested_fix_template = "使用更强的加密算法，如SHA-256、AES-256-GCM等"


@register_rule
class InsecureRequestsRule(PatternRule):
    """禁用SSL验证的请求规则"""
    rule_id = "insecure_requests"
    rule_name = "禁用SSL验证的请求"
    description = "设置verify=False会禁用SSL证书验证，容易受到中间人攻击"
    severity = RuleSeverity.HIGH
    category = RuleCategory.SECURITY
    
    pattern = r'requests\.(?:get|post|put|delete|patch|head|options|Session\.request)\s*\([^)]*verify\s*=\s*False'
    message_template = "发现禁用SSL验证的请求: {match}"
    suggested_fix_template = "不要设置verify=False。如果需要使用自签名证书，指定CA证书路径"


@register_rule
class BareExceptRule(PatternRule):
    """裸except规则"""
    rule_id = "bare_except"
    rule_name = "裸except语句"
    description = "使用裸except会捕获所有异常，包括KeyboardInterrupt和SystemExit"
    severity = RuleSeverity.HIGH
    category = RuleCategory.CORRECTNESS
    
    pattern = r'except\s*:'
    message_template = "发现裸except语句"
    suggested_fix_template = "使用具体的异常类型，如except Exception: 或更好的，捕获你预期的特定异常类型"


@register_rule
class MutableDefaultArgRule(PatternRule):
    """可变默认参数规则"""
    rule_id = "mutable_default_arg"
    rule_name = "可变默认参数"
    description = "使用可变对象（如列表或字典）作为默认参数是一个常见的Python陷阱"
    severity = RuleSeverity.HIGH
    category = RuleCategory.CORRECTNESS
    
    pattern = r'def\s+\w+\s*\([^)]*=\s*(\[\]|\{\})\s*[,)]'
    message_template = "发现可变默认参数: {match}"
    suggested_fix_template = "使用None作为默认值，在函数内部创建可变对象。例如：def func(arg=None): if arg is None: arg = []"


@register_rule
class WildcardImportRule(PatternRule):
    """通配符导入规则"""
    rule_id = "wildcard_import"
    rule_name = "通配符导入"
    description = "通配符导入（from module import *）会导致命名空间污染"
    severity = RuleSeverity.MEDIUM
    category = RuleCategory.STYLE
    
    pattern = r'from\s+\w+\s+import\s+\*'
    message_template = "发现通配符导入: {match}"
    suggested_fix_template = "使用明确的导入列表，或导入模块后通过模块访问"


@register_rule
class AssertUsageRule(PatternRule):
    """assert语句规则"""
    rule_id = "assert_usage"
    rule_name = "assert语句使用"
    description = "assert语句在Python解释器使用-O优化标志时会被移除"
    severity = RuleSeverity.MEDIUM
    category = RuleCategory.BEST_PRACTICE
    
    pattern = r'\bassert\s*\('
    message_template = "发现assert语句"
    suggested_fix_template = "对于关键的运行时检查，使用显式的条件检查和异常抛出"


@register_rule
class GlobalKeywordRule(PatternRule):
    """global关键字规则"""
    rule_id = "global_keyword"
    rule_name = "global关键字使用"
    description = "使用global关键字通常表示设计问题"
    severity = RuleSeverity.MEDIUM
    category = RuleCategory.MAINTAINABILITY
    
    pattern = r'\bglobal\s+\w+'
    message_template = "发现global关键字使用: {match}"
    suggested_fix_template = "考虑使用类来封装状态，或使用参数传递数据"


@register_rule
class NestedLoopsRule(PatternRule):
    """多层嵌套循环规则"""
    rule_id = "nested_loops"
    rule_name = "多层嵌套循环"
    description = "三层或更多层嵌套循环可能导致高时间复杂度"
    severity = RuleSeverity.MEDIUM
    category = RuleCategory.PERFORMANCE
    
    pattern = r'for\s+\w+\s+in\s+[^:]+:\s*\n\s+for\s+\w+\s+in\s+[^:]+:\s*\n\s+for\s+\w+\s+in'
    message_template = "发现三层或更多层嵌套循环"
    suggested_fix_template = "考虑使用更高效的算法、向量化操作或数据结构优化"


@register_rule
class InefficientStringConcatRule(PatternRule):
    """循环中字符串拼接规则"""
    rule_id = "inefficient_string_concat"
    rule_name = "循环中的字符串拼接"
    description = "在循环中使用+=进行字符串拼接效率低下"
    severity = RuleSeverity.MEDIUM
    category = RuleCategory.PERFORMANCE
    
    pattern = r'for\s+\w+\s+in\s+[^:]+:\s*\n\s+\w+\s*\+=\s*[\'"]'
    message_template = "发现循环中的字符串拼接"
    suggested_fix_template = "使用列表收集所有字符串片段，最后用str.join()一次性拼接"


@register_rule
class LineTooLongRule(PatternRule):
    """行过长规则"""
    rule_id = "line_too_long"
    rule_name = "行过长"
    description = "行长度超过80字符可能降低可读性"
    severity = RuleSeverity.LOW
    category = RuleCategory.STYLE
    
    pattern = r'.{81,}'
    message_template = "行长度超过80字符"
    suggested_fix_template = "将长行拆分为多行，使用括号隐式续行"


@register_rule
class TodoCommentRule(PatternRule):
    """TODO注释规则"""
    rule_id = "todo_comment"
    rule_name = "TODO/FIXME注释"
    description = "代码中存在待办事项"
    severity = RuleSeverity.INFO
    category = RuleCategory.DOCUMENTATION
    
    pattern = r'(?:#\s*TODO|#\s*FIXME|#\s*HACK|#\s*XXX)'
    message_template = "发现待办事项注释"
    suggested_fix_template = "记录这些待办事项，制定计划处理"


@register_rule
class RelativeImportRule(PatternRule):
    """相对导入规则"""
    rule_id = "relative_import"
    rule_name = "相对导入"
    description = "相对导入在某些情况下可能导致问题"
    severity = RuleSeverity.LOW
    category = RuleCategory.STYLE
    
    pattern = r'from\s+\.\.+\w+'
    message_template = "发现相对导入: {match}"
    suggested_fix_template = "考虑使用绝对导入，或者确保包结构正确设置"


@register_rule
class SingleLetterVariableRule(PatternRule):
    """单字母变量名规则"""
    rule_id = "single_letter_variable"
    rule_name = "单字母变量名"
    description = "单字母变量名（除了常见的i, j, k）可能降低代码可读性"
    severity = RuleSeverity.LOW
    category = RuleCategory.STYLE
    
    pattern = r'\b(?:for\s+|,\s*|=\s*)([a-df-zA-Z])\s*(?:=|,|:|\n)'
    message_template = "发现单字母变量名"
    suggested_fix_template = "使用更有描述性的变量名，使代码自文档化"


@register_rule
class RangeLenPatternRule(PatternRule):
    """range(len())模式规则"""
    rule_id = "range_len_pattern"
    rule_name = "range(len())模式"
    description = "使用range(len(sequence))不如直接迭代序列或使用enumerate()高效"
    severity = RuleSeverity.LOW
    category = RuleCategory.PERFORMANCE
    
    pattern = r'for\s+\w+\s+in\s+range\s*\(\s*len\s*\('
    message_template = "发现range(len())模式"
    suggested_fix_template = "使用for item in sequence或for index, item in enumerate(sequence)替代"


@dataclass
class RuleSet:
    """规则集"""
    name: str
    description: str = ""
    
    rules: List[BaseRule] = field(default_factory=list)
    
    enabled: bool = True
    
    def add_rule(self, rule: BaseRule):
        """添加规则"""
        self.rules.append(rule)
    
    def add_rules(self, rules: List[BaseRule]):
        """批量添加规则"""
        self.rules.extend(rules)
    
    def get_enabled_rules(self) -> List[BaseRule]:
        """获取启用的规则"""
        return [r for r in self.rules if r.enabled]
    
    def check(self, context: RuleContext) -> List[RuleMatch]:
        """执行所有规则检查"""
        all_matches = []
        
        for rule in self.get_enabled_rules():
            try:
                matches = rule.check(context)
                all_matches.extend(matches)
            except Exception as e:
                logger.warning(f"规则 {rule.rule_id} 执行出错: {e}")
        
        return all_matches


class RuleEngine:
    """规则引擎"""
    
    def __init__(self):
        self._rule_sets: Dict[str, RuleSet] = {}
        self._ast_analyzer = ASTAnalyzer()
        
        self._default_rule_set = self._create_default_rule_set()
        self._rule_sets["default"] = self._default_rule_set
        
        logger.info(f"规则引擎初始化完成，内置 {len(BUILTIN_RULES)} 条规则")
    
    def _create_default_rule_set(self) -> RuleSet:
        """创建默认规则集"""
        rule_set = RuleSet(
            name="默认规则集",
            description="包含所有内置规则"
        )
        
        for rule_class in BUILTIN_RULES:
            rule_set.add_rule(rule_class())
        
        return rule_set
    
    def create_rule_set(self, name: str, description: str = "") -> RuleSet:
        """创建规则集"""
        rule_set = RuleSet(name=name, description=description)
        self._rule_sets[name] = rule_set
        return rule_set
    
    def get_rule_set(self, name: str) -> Optional[RuleSet]:
        """获取规则集"""
        return self._rule_sets.get(name)
    
    def check(
        self,
        source_code: str,
        filename: str = "<string>",
        rule_set_name: str = "default",
        categories: Optional[List[RuleCategory]] = None,
        severities: Optional[List[RuleSeverity]] = None
    ) -> List[RuleMatch]:
        """
        执行规则检查
        
        Args:
            source_code: 源代码
            filename: 文件名
            rule_set_name: 规则集名称
            categories: 过滤规则类别
            severities: 过滤严重程度
        
        Returns:
            规则匹配结果列表
        """
        structure = self._ast_analyzer.analyze(source_code, filename)
        
        context = RuleContext(
            source_code=source_code,
            structure=structure,
            metadata={
                "filename": filename,
                "rule_set": rule_set_name
            }
        )
        
        rule_set = self.get_rule_set(rule_set_name)
        if not rule_set:
            logger.warning(f"规则集 '{rule_set_name}' 不存在，使用默认规则集")
            rule_set = self._default_rule_set
        
        all_matches = rule_set.check(context)
        
        if categories:
            category_values = [c.value for c in categories]
            all_matches = [m for m in all_matches if m.category.value in category_values]
        
        if severities:
            severity_values = [s.value for s in severities]
            all_matches = [m for m in all_matches if m.severity.value in severity_values]
        
        logger.debug(f"规则检查完成，发现 {len(all_matches)} 个问题")
        
        return all_matches
    
    def check_file(
        self,
        file_path: str,
        rule_set_name: str = "default",
        categories: Optional[List[RuleCategory]] = None,
        severities: Optional[List[RuleSeverity]] = None
    ) -> List[RuleMatch]:
        """检查文件"""
        from pathlib import Path
        
        file_path = Path(file_path)
        source_code = file_path.read_text(encoding='utf-8')
        
        return self.check(
            source_code=source_code,
            filename=str(file_path),
            rule_set_name=rule_set_name,
            categories=categories,
            severities=severities
        )
    
    def get_available_rules(self) -> List[Dict[str, Any]]:
        """获取所有可用规则"""
        return [
            {
                "rule_id": rule.rule_id,
                "rule_name": rule.rule_name,
                "description": rule.description,
                "severity": rule.severity.value,
                "category": rule.category.value,
                "enabled": rule.enabled
            }
            for rule in self._default_rule_set.rules
        ]
    
    def enable_rule(self, rule_id: str):
        """启用规则"""
        for rule in self._default_rule_set.rules:
            if rule.rule_id == rule_id:
                rule.enabled = True
                logger.info(f"启用规则: {rule_id}")
                return
        logger.warning(f"规则不存在: {rule_id}")
    
    def disable_rule(self, rule_id: str):
        """禁用规则"""
        for rule in self._default_rule_set.rules:
            if rule.rule_id == rule_id:
                rule.enabled = False
                logger.info(f"禁用规则: {rule_id}")
                return
        logger.warning(f"规则不存在: {rule_id}")


_rule_engine_instance: Optional[RuleEngine] = None


def get_rule_engine() -> RuleEngine:
    """获取规则引擎单例"""
    global _rule_engine_instance
    if _rule_engine_instance is None:
        _rule_engine_instance = RuleEngine()
    return _rule_engine_instance
