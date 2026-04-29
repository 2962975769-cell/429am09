"""规则引擎模块 - 可配置的代码审查规则系统（增强版）

增强功能：
- AST缓存机制：避免对同一代码多次解析
- 异步支持：支持并发检查多个文件
- 容错机制：单个规则失败不影响整体流程
"""

import asyncio
import hashlib
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from functools import lru_cache
from pathlib import Path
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


@dataclass
class RuleExecutionError:
    """规则执行错误记录"""
    error_id: str = field(default_factory=lambda: f"error_{datetime.now().strftime('%Y%m%d%H%M%S')}_{id(datetime.now())}")
    
    rule_id: str = ""
    rule_name: str = ""
    
    error_type: str = ""
    error_message: str = ""
    traceback: Optional[str] = None
    
    timestamp: datetime = field(default_factory=datetime.now)
    
    source_code_preview: str = ""
    filename: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_id": self.error_id,
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "timestamp": self.timestamp.isoformat(),
            "filename": self.filename
        }


@dataclass
class CacheStats:
    """缓存统计"""
    total_hits: int = 0
    total_misses: int = 0
    cache_size: int = 0
    cache_limit: Optional[int] = None
    evictions: int = 0
    
    @property
    def hit_rate(self) -> float:
        total = self.total_hits + self.total_misses
        return self.total_hits / total if total > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_hits": self.total_hits,
            "total_misses": self.total_misses,
            "hit_rate": f"{self.hit_rate:.2%}",
            "cache_size": self.cache_size,
            "cache_limit": self.cache_limit,
            "evictions": self.evictions
        }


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


@dataclass
class RuleSet:
    """规则集（增强版）
    
    增强功能：
    - 增强的错误处理：单个规则失败不影响整体
    - 错误记录：记录失败的规则信息
    - 执行统计：记录规则执行情况
    """
    name: str
    description: str = ""
    
    rules: List[BaseRule] = field(default_factory=list)
    
    enabled: bool = True
    
    _execution_errors: List[RuleExecutionError] = field(default_factory=list)
    _successful_rules: int = 0
    _failed_rules: int = 0
    
    def add_rule(self, rule: BaseRule):
        """添加规则"""
        self.rules.append(rule)
    
    def add_rules(self, rules: List[BaseRule]):
        """批量添加规则"""
        self.rules.extend(rules)
    
    def get_enabled_rules(self) -> List[BaseRule]:
        """获取启用的规则"""
        return [r for r in self.rules if r.enabled]
    
    def reset_execution_stats(self):
        """重置执行统计"""
        self._execution_errors = []
        self._successful_rules = 0
        self._failed_rules = 0
    
    def get_execution_errors(self) -> List[RuleExecutionError]:
        """获取执行错误记录"""
        return self._execution_errors.copy()
    
    def get_execution_stats(self) -> Dict[str, Any]:
        """获取执行统计"""
        return {
            "successful_rules": self._successful_rules,
            "failed_rules": self._failed_rules,
            "total_enabled_rules": len(self.get_enabled_rules()),
            "errors_count": len(self._execution_errors)
        }
    
    def check(self, context: RuleContext) -> List[RuleMatch]:
        """
        执行所有规则检查（增强版）
        
        单个规则执行失败时：
        1. 记录详细错误信息
        2. 继续执行后续规则
        3. 不中断整个流程
        
        Args:
            context: 规则上下文
            
        Returns:
            规则匹配结果列表
        """
        all_matches: List[RuleMatch] = []
        self.reset_execution_stats()
        
        enabled_rules = self.get_enabled_rules()
        
        for rule in enabled_rules:
            try:
                matches = rule.check(context)
                all_matches.extend(matches)
                self._successful_rules += 1
                
            except Exception as e:
                import traceback
                
                error = RuleExecutionError(
                    rule_id=rule.rule_id,
                    rule_name=rule.rule_name,
                    error_type=type(e).__name__,
                    error_message=str(e),
                    traceback=traceback.format_exc(),
                    source_code_preview=context.source_code[:200],
                    filename=context.metadata.get("filename", "<unknown>")
                )
                
                self._execution_errors.append(error)
                self._failed_rules += 1
                
                logger.warning(
                    f"规则 '{rule.rule_id}' 执行失败: {type(e).__name__}: {str(e)}"
                )
                logger.debug(f"规则执行失败的详细信息: {error.to_dict()}")
        
        if self._failed_rules > 0:
            logger.info(
                f"规则集 '{self.name}' 执行完成: "
                f"成功 {self._successful_rules}, 失败 {self._failed_rules}"
            )
        
        return all_matches
    
    async def check_async(
        self,
        context: RuleContext,
        executor=None
    ) -> List[RuleMatch]:
        """
        异步执行规则检查
        
        Args:
            context: 规则上下文
            executor: 线程池执行器（可选）
            
        Returns:
            规则匹配结果列表
        """
        import functools
        
        if executor:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                executor,
                functools.partial(self.check, context)
            )
        else:
            return self.check(context)


class RuleEngine:
    """规则引擎（增强版）
    
    增强功能：
    - AST缓存机制：避免对同一代码多次解析
    - 异步支持：check方法改为async
    - 并发处理：支持并发检查多个文件
    - 容错机制：单个规则失败不影响整体流程
    """
    
    DEFAULT_CACHE_LIMIT = 1000
    DEFAULT_CACHE_TTL_SECONDS = 3600
    
    def __init__(
        self,
        cache_limit: Optional[int] = None,
        enable_cache: bool = True
    ):
        self._rule_sets: Dict[str, RuleSet] = {}
        self._ast_analyzer = ASTAnalyzer()
        
        self._enable_cache = enable_cache
        self._cache_limit = cache_limit or self.DEFAULT_CACHE_LIMIT
        
        self._ast_cache: Dict[str, CodeStructure] = {}
        self._cache_stats = CacheStats(
            cache_limit=self._cache_limit
        )
        self._execution_errors: List[RuleExecutionError] = []
        
        self._default_rule_set = self._create_default_rule_set()
        self._rule_sets["default"] = self._default_rule_set
        
        logger.info(
            f"规则引擎初始化完成，内置 {len(BUILTIN_RULES)} 条规则。"
            f"缓存: {'启用' if enable_cache else '禁用'}, 限制: {self._cache_limit}"
        )
    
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
    
    def _calculate_cache_key(self, source_code: str, filename: str = "") -> str:
        """
        计算缓存键
        
        使用代码内容的哈希值作为缓存键，确保相同代码不会重复解析
        """
        content_to_hash = f"{filename}:{source_code}"
        return hashlib.sha256(content_to_hash.encode('utf-8')).hexdigest()
    
    def _get_from_cache(self, cache_key: str) -> Optional[CodeStructure]:
        """从缓存获取AST结构"""
        if not self._enable_cache:
            return None
        
        if cache_key in self._ast_cache:
            self._cache_stats.total_hits += 1
            return self._ast_cache[cache_key]
        
        self._cache_stats.total_misses += 1
        return None
    
    def _set_to_cache(self, cache_key: str, structure: CodeStructure):
        """将AST结构存入缓存"""
        if not self._enable_cache:
            return
        
        if len(self._ast_cache) >= self._cache_limit:
            self._evict_cache_entries()
        
        self._ast_cache[cache_key] = structure
        self._cache_stats.cache_size = len(self._ast_cache)
    
    def _evict_cache_entries(self, count: int = 50):
        """
        逐出缓存条目
        
        使用简单的LRU策略：移除最早添加的条目
        """
        if len(self._ast_cache) == 0:
            return
        
        keys = list(self._ast_cache.keys())
        to_remove = min(count, len(keys))
        
        for key in keys[:to_remove]:
            del self._ast_cache[key]
        
        self._cache_stats.evictions += to_remove
        self._cache_stats.cache_size = len(self._ast_cache)
        
        logger.debug(
            f"缓存逐出完成: 移除 {to_remove} 个条目, "
            f"剩余 {len(self._ast_cache)} 个条目"
        )
    
    def clear_cache(self):
        """清空缓存"""
        self._ast_cache.clear()
        self._cache_stats = CacheStats(cache_limit=self._cache_limit)
        logger.info("AST缓存已清空")
    
    def get_cache_stats(self) -> CacheStats:
        """获取缓存统计"""
        self._cache_stats.cache_size = len(self._ast_cache)
        return self._cache_stats
    
    def get_execution_errors(self) -> List[RuleExecutionError]:
        """获取执行错误记录"""
        return self._execution_errors.copy()
    
    def clear_execution_errors(self):
        """清空执行错误记录"""
        self._execution_errors.clear()
    
    async def check_async(
        self,
        source_code: str,
        filename: str = "<string>",
        rule_set_name: str = "default",
        categories: Optional[List[RuleCategory]] = None,
        severities: Optional[List[RuleSeverity]] = None
    ) -> List[RuleMatch]:
        """
        异步执行规则检查
        
        结合：
        - AST缓存机制：避免重复解析相同代码
        - 容错机制：单个规则失败不影响整体
        
        Args:
            source_code: 源代码
            filename: 文件名
            rule_set_name: 规则集名称
            categories: 过滤规则类别
            severities: 过滤严重程度
        
        Returns:
            规则匹配结果列表
        """
        cache_key = self._calculate_cache_key(source_code, filename)
        
        structure = self._get_from_cache(cache_key)
        
        if structure is None:
            try:
                structure = self._ast_analyzer.analyze(source_code, filename)
                self._set_to_cache(cache_key, structure)
                
            except Exception as e:
                import traceback
                
                error = RuleExecutionError(
                    rule_id="ast_parse",
                    rule_name="AST解析",
                    error_type=type(e).__name__,
                    error_message=str(e),
                    traceback=traceback.format_exc(),
                    source_code_preview=source_code[:200],
                    filename=filename
                )
                
                self._execution_errors.append(error)
                
                logger.error(
                    f"代码解析失败 [{filename}]: {type(e).__name__}: {str(e)}"
                )
                return []
        
        context = RuleContext(
            source_code=source_code,
            structure=structure,
            metadata={
                "filename": filename,
                "rule_set": rule_set_name,
                "cached": cache_key in self._ast_cache
            }
        )
        
        rule_set = self.get_rule_set(rule_set_name)
        if not rule_set:
            logger.warning(f"规则集 '{rule_set_name}' 不存在，使用默认规则集")
            rule_set = self._default_rule_set
        
        all_matches = await rule_set.check_async(context)
        
        if rule_set.get_execution_errors():
            self._execution_errors.extend(rule_set.get_execution_errors())
        
        if categories:
            category_values = [c.value for c in categories]
            all_matches = [m for m in all_matches if m.category.value in category_values]
        
        if severities:
            severity_values = [s.value for s in severities]
            all_matches = [m for m in all_matches if m.severity.value in severity_values]
        
        logger.debug(
            f"规则检查完成 [{filename}]: 发现 {len(all_matches)} 个问题, "
            f"缓存命中: {self._cache_stats.total_hits}, 缓存未命中: {self._cache_stats.total_misses}"
        )
        
        return all_matches
    
    def check(
        self,
        source_code: str,
        filename: str = "<string>",
        rule_set_name: str = "default",
        categories: Optional[List[RuleCategory]] = None,
        severities: Optional[List[RuleSeverity]] = None
    ) -> List[RuleMatch]:
        """
        同步执行规则检查（向后兼容）
        
        在异步环境中，推荐使用 check_async 方法
        """
        import asyncio
        
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import threading
                result = []
                
                def run_in_new_loop():
                    new_loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(new_loop)
                    try:
                        result.extend(
                            new_loop.run_until_complete(
                                self.check_async(
                                    source_code, filename, rule_set_name,
                                    categories, severities
                                )
                            )
                        )
                    finally:
                        new_loop.close()
                
                thread = threading.Thread(target=run_in_new_loop)
                thread.start()
                thread.join()
                return result
            else:
                return loop.run_until_complete(
                    self.check_async(
                        source_code, filename, rule_set_name,
                        categories, severities
                    )
                )
        except RuntimeError:
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(
                    self.check_async(
                        source_code, filename, rule_set_name,
                        categories, severities
                    )
                )
            finally:
                new_loop.close()
    
    async def check_file_async(
        self,
        file_path: str,
        rule_set_name: str = "default",
        categories: Optional[List[RuleCategory]] = None,
        severities: Optional[List[RuleSeverity]] = None
    ) -> Tuple[str, List[RuleMatch]]:
        """
        异步检查单个文件
        
        Args:
            file_path: 文件路径
            rule_set_name: 规则集名称
            categories: 过滤规则类别
            severities: 过滤严重程度
        
        Returns:
            (文件路径, 规则匹配结果列表)
        """
        try:
            path = Path(file_path)
            source_code = path.read_text(encoding='utf-8')
            
            matches = await self.check_async(
                source_code=source_code,
                filename=str(file_path),
                rule_set_name=rule_set_name,
                categories=categories,
                severities=severities
            )
            
            return (str(file_path), matches)
            
        except Exception as e:
            import traceback
            
            error = RuleExecutionError(
                rule_id="file_read",
                rule_name="文件读取",
                error_type=type(e).__name__,
                error_message=str(e),
                traceback=traceback.format_exc(),
                filename=str(file_path)
            )
            
            self._execution_errors.append(error)
            
            logger.error(
                f"文件读取失败 [{file_path}]: {type(e).__name__}: {str(e)}"
            )
            return (str(file_path), [])
    
    def check_file(
        self,
        file_path: str,
        rule_set_name: str = "default",
        categories: Optional[List[RuleCategory]] = None,
        severities: Optional[List[RuleSeverity]] = None
    ) -> List[RuleMatch]:
        """
        同步检查文件（向后兼容）
        """
        path = Path(file_path)
        source_code = path.read_text(encoding='utf-8')
        
        return self.check(
            source_code=source_code,
            filename=str(file_path),
            rule_set_name=rule_set_name,
            categories=categories,
            severities=severities
        )
    
    async def check_files_async(
        self,
        file_paths: List[str],
        rule_set_name: str = "default",
        categories: Optional[List[RuleCategory]] = None,
        severities: Optional[List[RuleSeverity]] = None,
        max_concurrency: int = 10
    ) -> Dict[str, List[RuleMatch]]:
        """
        并发检查多个文件
        
        使用 asyncio 并发执行，大幅提升处理大量文件时的吞吐量
        
        Args:
            file_paths: 文件路径列表
            rule_set_name: 规则集名称
            categories: 过滤规则类别
            severities: 过滤严重程度
            max_concurrency: 最大并发数
        
        Returns:
            字典: {文件路径: 规则匹配结果列表}
        """
        if not file_paths:
            return {}
        
        logger.info(
            f"开始并发检查 {len(file_paths)} 个文件，最大并发数: {max_concurrency}"
        )
        
        semaphore = asyncio.Semaphore(max_concurrency)
        
        async def check_with_semaphore(file_path: str) -> Tuple[str, List[RuleMatch]]:
            async with semaphore:
                return await self.check_file_async(
                    file_path=file_path,
                    rule_set_name=rule_set_name,
                    categories=categories,
                    severities=severities
                )
        
        tasks = [
            check_with_semaphore(file_path)
            for file_path in file_paths
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        output: Dict[str, List[RuleMatch]] = {}
        
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"并发检查时发生错误: {type(result).__name__}: {str(result)}")
                continue
            
            if isinstance(result, tuple) and len(result) == 2:
                file_path, matches = result
                output[file_path] = matches
        
        total_issues = sum(len(matches) for matches in output.values())
        
        logger.info(
            f"并发检查完成: 处理 {len(output)}/{len(file_paths)} 个文件, "
            f"共发现 {total_issues} 个问题"
        )
        
        return output
    
    async def check_directory_async(
        self,
        directory_path: str,
        pattern: str = "**/*.py",
        rule_set_name: str = "default",
        categories: Optional[List[RuleCategory]] = None,
        severities: Optional[List[RuleSeverity]] = None,
        max_concurrency: int = 10
    ) -> Dict[str, List[RuleMatch]]:
        """
        并发检查目录中的所有文件
        
        Args:
            directory_path: 目录路径
            pattern: 文件匹配模式（默认匹配所有Python文件）
            rule_set_name: 规则集名称
            categories: 过滤规则类别
            severities: 过滤严重程度
            max_concurrency: 最大并发数
        
        Returns:
            字典: {文件路径: 规则匹配结果列表}
        """
        dir_path = Path(directory_path)
        
        if not dir_path.exists():
            logger.error(f"目录不存在: {directory_path}")
            return {}
        
        if not dir_path.is_dir():
            logger.error(f"路径不是目录: {directory_path}")
            return {}
        
        file_paths = [
            str(p) for p in dir_path.glob(pattern)
            if p.is_file()
        ]
        
        if not file_paths:
            logger.warning(f"在目录中未找到匹配的文件: {directory_path}")
            return {}
        
        logger.info(
            f"在目录 '{directory_path}' 中找到 {len(file_paths)} 个文件"
        )
        
        return await self.check_files_async(
            file_paths=file_paths,
            rule_set_name=rule_set_name,
            categories=categories,
            severities=severities,
            max_concurrency=max_concurrency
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
    
    def get_status(self) -> Dict[str, Any]:
        """获取规则引擎状态"""
        return {
            "rule_sets": list(self._rule_sets.keys()),
            "total_rules": len(self._default_rule_set.rules),
            "enabled_rules": len(self._default_rule_set.get_enabled_rules()),
            "cache_enabled": self._enable_cache,
            "cache_stats": self.get_cache_stats().to_dict(),
            "execution_errors_count": len(self._execution_errors)
        }


_rule_engine_instance: Optional[RuleEngine] = None


def get_rule_engine() -> RuleEngine:
    """获取规则引擎单例"""
    global _rule_engine_instance
    if _rule_engine_instance is None:
        _rule_engine_instance = RuleEngine()
    return _rule_engine_instance
