"""AST静态分析模块 - 解析Python抽象语法树进行代码分析"""

import ast
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Type, Union

from loguru import logger


@dataclass
class ImportInfo:
    """导入信息"""
    module_name: str
    alias: Optional[str] = None
    names: List[str] = field(default_factory=list)
    is_from_import: bool = False
    is_relative: bool = False
    level: int = 0
    line_number: int = 0
    col_offset: int = 0
    
    @property
    def full_name(self) -> str:
        if self.alias:
            return self.alias
        return self.module_name


@dataclass
class VariableInfo:
    """变量信息"""
    name: str
    var_type: Optional[str] = None
    annotation: Optional[str] = None
    is_global: bool = False
    is_nonlocal: bool = False
    is_constant: bool = False
    value: Optional[str] = None
    line_number: int = 0
    col_offset: int = 0
    scope: str = "module"


@dataclass
class ParameterInfo:
    """参数信息"""
    name: str
    annotation: Optional[str] = None
    default_value: Optional[str] = None
    is_positional: bool = True
    is_keyword: bool = True
    is_varargs: bool = False
    is_kwargs: bool = False
    line_number: int = 0


@dataclass
class FunctionInfo:
    """函数信息"""
    name: str
    parameters: List[ParameterInfo] = field(default_factory=list)
    return_annotation: Optional[str] = None
    is_async: bool = False
    is_method: bool = False
    is_lambda: bool = False
    docstring: Optional[str] = None
    decorators: List[str] = field(default_factory=list)
    body_line_count: int = 0
    line_number: int = 0
    col_offset: int = 0
    end_line_number: int = 0
    
    variables: List[VariableInfo] = field(default_factory=list)
    calls: List["CallInfo"] = field(default_factory=list)
    nested_functions: List["FunctionInfo"] = field(default_factory=list)
    
    complexity_score: float = 0.0
    cognitive_complexity: int = 0
    
    @property
    def has_docstring(self) -> bool:
        return self.docstring is not None and len(self.docstring.strip()) > 0
    
    @property
    def has_type_annotations(self) -> bool:
        has_param_annotations = any(p.annotation for p in self.parameters)
        has_return_annotation = self.return_annotation is not None
        return has_param_annotations or has_return_annotation


@dataclass
class ClassInfo:
    """类信息"""
    name: str
    bases: List[str] = field(default_factory=list)
    decorators: List[str] = field(default_factory=list)
    docstring: Optional[str] = None
    line_number: int = 0
    col_offset: int = 0
    end_line_number: int = 0
    
    methods: List[FunctionInfo] = field(default_factory=list)
    attributes: List[VariableInfo] = field(default_factory=list)
    nested_classes: List["ClassInfo"] = field(default_factory=list)
    
    @property
    def has_docstring(self) -> bool:
        return self.docstring is not None and len(self.docstring.strip()) > 0
    
    @property
    def is_exception_class(self) -> bool:
        return any(
            base in ["Exception", "BaseException", "RuntimeError", "ValueError", "TypeError"]
            for base in self.bases
        )


@dataclass
class CallInfo:
    """函数调用信息"""
    func_name: str
    args: List[str] = field(default_factory=list)
    keywords: Dict[str, str] = field(default_factory=dict)
    line_number: int = 0
    col_offset: int = 0
    
    is_await: bool = False
    is_attribute_call: bool = False
    full_call_path: Optional[str] = None


@dataclass
class ControlFlowNode:
    """控制流节点"""
    node_type: str  # if, for, while, try, with, etc.
    line_number: int
    has_else: bool = False
    has_except: bool = False
    has_finally: bool = False
    nested_depth: int = 0


@dataclass
class CodeStructure:
    """代码结构信息"""
    filename: str = "<string>"
    source_code: str = ""
    
    imports: List[ImportInfo] = field(default_factory=list)
    functions: List[FunctionInfo] = field(default_factory=list)
    classes: List[ClassInfo] = field(default_factory=list)
    global_variables: List[VariableInfo] = field(default_factory=list)
    module_docstring: Optional[str] = None
    
    control_flow_nodes: List[ControlFlowNode] = field(default_factory=list)
    all_calls: List[CallInfo] = field(default_factory=list)
    
    line_count: int = 0
    comment_count: int = 0
    blank_line_count: int = 0
    
    parse_errors: List[str] = field(default_factory=list)
    
    @property
    def total_functions(self) -> int:
        count = len(self.functions)
        for cls in self.classes:
            count += len(cls.methods)
        return count
    
    @property
    def total_classes(self) -> int:
        return len(self.classes)
    
    @property
    def has_docstring_coverage(self) -> float:
        total = self.total_functions + self.total_classes + 1
        with_doc = 0
        
        if self.module_docstring and len(self.module_docstring.strip()) > 0:
            with_doc += 1
        
        def count_func_docs(functions: List[FunctionInfo]) -> int:
            count = 0
            for func in functions:
                if func.has_docstring:
                    count += 1
                count += count_func_docs(func.nested_functions)
            return count
        
        with_doc += count_func_docs(self.functions)
        
        for cls in self.classes:
            if cls.has_docstring:
                with_doc += 1
            with_doc += count_func_docs(cls.methods)
        
        return with_doc / max(total, 1)
    
    @property
    def type_annotation_coverage(self) -> float:
        total = self.total_functions
        with_annotations = 0
        
        def count_annotated_funcs(functions: List[FunctionInfo]) -> int:
            count = 0
            for func in functions:
                if func.has_type_annotations:
                    count += 1
                count += count_annotated_funcs(func.nested_functions)
            return count
        
        with_annotations += count_annotated_funcs(self.functions)
        
        for cls in self.classes:
            with_annotations += count_annotated_funcs(cls.methods)
        
        return with_annotations / max(total, 1)


class ASTNodeVisitor(ast.NodeVisitor):
    """AST节点访问器"""
    
    def __init__(self, source_code: str):
        self.source_code = source_code
        self.lines = source_code.split('\n')
        
        self.structure = CodeStructure(source_code=source_code)
        self.structure.line_count = len(self.lines)
        
        self._current_class: Optional[ClassInfo] = None
        self._current_function: Optional[FunctionInfo] = None
        self._scope_stack: List[str] = []
        self._nested_depth = 0
        
        self._analyze_lines()
    
    def _analyze_lines(self):
        """分析代码行"""
        for line in self.lines:
            stripped = line.strip()
            if not stripped:
                self.structure.blank_line_count += 1
            elif stripped.startswith('#'):
                self.structure.comment_count += 1
    
    def visit_Module(self, node: ast.Module):
        """访问模块节点"""
        if node.body and isinstance(node.body[0], ast.Expr):
            first_expr = node.body[0]
            if isinstance(first_expr.value, ast.Constant):
                if isinstance(first_expr.value.value, str):
                    self.structure.module_docstring = first_expr.value.value
        
        self.generic_visit(node)
    
    def visit_Import(self, node: ast.Import):
        """访问import语句"""
        for alias in node.names:
            import_info = ImportInfo(
                module_name=alias.name,
                alias=alias.asname,
                is_from_import=False,
                line_number=node.lineno,
                col_offset=node.col_offset
            )
            self.structure.imports.append(import_info)
        
        self.generic_visit(node)
    
    def visit_ImportFrom(self, node: ast.ImportFrom):
        """访问from...import语句"""
        for alias in node.names:
            import_info = ImportInfo(
                module_name=node.module or "",
                alias=alias.asname,
                names=[alias.name],
                is_from_import=True,
                is_relative=node.level > 0,
                level=node.level,
                line_number=node.lineno,
                col_offset=node.col_offset
            )
            self.structure.imports.append(import_info)
        
        self.generic_visit(node)
    
    def visit_FunctionDef(self, node: ast.FunctionDef):
        """访问函数定义"""
        self._handle_function(node, is_async=False)
    
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        """访问异步函数定义"""
        self._handle_function(node, is_async=True)
    
    def _handle_function(self, node: Union[ast.FunctionDef, ast.AsyncFunctionDef], is_async: bool):
        """处理函数定义"""
        parameters = []
        for arg in node.args.args:
            param = ParameterInfo(
                name=arg.arg,
                annotation=self._get_annotation_str(arg.annotation),
                line_number=node.lineno
            )
            parameters.append(param)
        
        if node.args.vararg:
            parameters.append(ParameterInfo(
                name=node.args.vararg.arg,
                annotation=self._get_annotation_str(node.args.vararg.annotation),
                is_varargs=True,
                line_number=node.lineno
            ))
        
        if node.args.kwarg:
            parameters.append(ParameterInfo(
                name=node.args.kwarg.arg,
                annotation=self._get_annotation_str(node.args.kwarg.annotation),
                is_kwargs=True,
                line_number=node.lineno
            ))
        
        defaults = node.args.defaults
        if defaults:
            default_start = len(parameters) - len(defaults)
            for i, default in enumerate(defaults):
                if default_start + i < len(parameters):
                    parameters[default_start + i].default_value = self._node_to_str(default)
        
        docstring = ast.get_docstring(node)
        
        decorators = []
        for decorator in node.decorator_list:
            decorators.append(self._node_to_str(decorator))
        
        func_info = FunctionInfo(
            name=node.name,
            parameters=parameters,
            return_annotation=self._get_annotation_str(node.returns),
            is_async=is_async,
            is_method=self._current_class is not None,
            docstring=docstring,
            decorators=decorators,
            line_number=node.lineno,
            col_offset=node.col_offset,
            body_line_count=self._get_body_line_count(node)
        )
        
        if self._current_function:
            self._current_function.nested_functions.append(func_info)
            self._scope_stack.append(f"function:{node.name}")
        elif self._current_class:
            self._current_class.methods.append(func_info)
            self._scope_stack.append(f"method:{node.name}")
        else:
            self.structure.functions.append(func_info)
            self._scope_stack.append(f"function:{node.name}")
        
        parent_function = self._current_function
        self._current_function = func_info
        
        self._nested_depth += 1
        self.generic_visit(node)
        self._nested_depth -= 1
        
        self._current_function = parent_function
        self._scope_stack.pop()
    
    def visit_ClassDef(self, node: ast.ClassDef):
        """访问类定义"""
        bases = []
        for base in node.bases:
            bases.append(self._node_to_str(base))
        
        docstring = ast.get_docstring(node)
        
        decorators = []
        for decorator in node.decorator_list:
            decorators.append(self._node_to_str(decorator))
        
        class_info = ClassInfo(
            name=node.name,
            bases=bases,
            decorators=decorators,
            docstring=docstring,
            line_number=node.lineno,
            col_offset=node.col_offset,
            end_line_number=self._get_end_line(node)
        )
        
        parent_class = self._current_class
        self._current_class = class_info
        self._scope_stack.append(f"class:{node.name}")
        
        self.structure.classes.append(class_info)
        
        self._nested_depth += 1
        self.generic_visit(node)
        self._nested_depth -= 1
        
        self._current_class = parent_class
        self._scope_stack.pop()
    
    def visit_Call(self, node: ast.Call):
        """访问函数调用"""
        func_name = self._node_to_str(node.func)
        
        args = []
        for arg in node.args:
            args.append(self._node_to_str(arg))
        
        keywords = {}
        for keyword in node.keywords:
            if keyword.arg:
                keywords[keyword.arg] = self._node_to_str(keyword.value)
        
        call_info = CallInfo(
            func_name=func_name,
            args=args,
            keywords=keywords,
            line_number=node.lineno,
            col_offset=node.col_offset,
            is_attribute_call=isinstance(node.func, ast.Attribute)
        )
        
        if self._current_function:
            self._current_function.calls.append(call_info)
        
        self.structure.all_calls.append(call_info)
        
        self.generic_visit(node)
    
    def visit_If(self, node: ast.If):
        """访问if语句"""
        self.structure.control_flow_nodes.append(ControlFlowNode(
            node_type="if",
            line_number=node.lineno,
            has_else=len(node.orelse) > 0,
            nested_depth=self._nested_depth
        ))
        self.generic_visit(node)
    
    def visit_For(self, node: ast.For):
        """访问for循环"""
        self.structure.control_flow_nodes.append(ControlFlowNode(
            node_type="for",
            line_number=node.lineno,
            has_else=len(node.orelse) > 0,
            nested_depth=self._nested_depth
        ))
        self.generic_visit(node)
    
    def visit_While(self, node: ast.While):
        """访问while循环"""
        self.structure.control_flow_nodes.append(ControlFlowNode(
            node_type="while",
            line_number=node.lineno,
            has_else=len(node.orelse) > 0,
            nested_depth=self._nested_depth
        ))
        self.generic_visit(node)
    
    def visit_Try(self, node: ast.Try):
        """访问try语句"""
        self.structure.control_flow_nodes.append(ControlFlowNode(
            node_type="try",
            line_number=node.lineno,
            has_except=len(node.handlers) > 0,
            has_finally=node.finalbody is not None and len(node.finalbody) > 0,
            nested_depth=self._nested_depth
        ))
        self.generic_visit(node)
    
    def visit_With(self, node: ast.With):
        """访问with语句"""
        self.structure.control_flow_nodes.append(ControlFlowNode(
            node_type="with",
            line_number=node.lineno,
            nested_depth=self._nested_depth
        ))
        self.generic_visit(node)
    
    def visit_Assign(self, node: ast.Assign):
        """访问赋值语句"""
        for target in node.targets:
            if isinstance(target, ast.Name):
                var_info = VariableInfo(
                    name=target.id,
                    value=self._node_to_str(node.value),
                    line_number=node.lineno,
                    col_offset=node.col_offset,
                    scope=".".join(self._scope_stack) if self._scope_stack else "module"
                )
                
                if self._current_function:
                    self._current_function.variables.append(var_info)
                elif not self._scope_stack:
                    self.structure.global_variables.append(var_info)
        
        self.generic_visit(node)
    
    def visit_AnnAssign(self, node: ast.AnnAssign):
        """访问带注解的赋值"""
        if isinstance(node.target, ast.Name):
            var_info = VariableInfo(
                name=node.target.id,
                annotation=self._get_annotation_str(node.annotation),
                value=self._node_to_str(node.value) if node.value else None,
                line_number=node.lineno,
                col_offset=node.col_offset,
                scope=".".join(self._scope_stack) if self._scope_stack else "module"
            )
            
            if self._current_function:
                self._current_function.variables.append(var_info)
            elif not self._scope_stack:
                self.structure.global_variables.append(var_info)
        
        self.generic_visit(node)
    
    def visit_Global(self, node: ast.Global):
        """访问global声明"""
        for name in node.names:
            var_info = VariableInfo(
                name=name,
                is_global=True,
                line_number=node.lineno,
                scope="global"
            )
            if self._current_function:
                self._current_function.variables.append(var_info)
        
        self.generic_visit(node)
    
    def visit_Nonlocal(self, node: ast.Nonlocal):
        """访问nonlocal声明"""
        for name in node.names:
            var_info = VariableInfo(
                name=name,
                is_nonlocal=True,
                line_number=node.lineno,
                scope="nonlocal"
            )
            if self._current_function:
                self._current_function.variables.append(var_info)
        
        self.generic_visit(node)
    
    def _node_to_str(self, node: Optional[ast.AST]) -> str:
        """将AST节点转换为字符串"""
        if node is None:
            return ""
        
        try:
            return ast.unparse(node)
        except (AttributeError, TypeError):
            try:
                return ast.dump(node)
            except:
                return str(node)
    
    def _get_annotation_str(self, node: Optional[ast.AST]) -> Optional[str]:
        """获取注解字符串"""
        if node is None:
            return None
        return self._node_to_str(node)
    
    def _get_body_line_count(self, node: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> int:
        """获取函数体行数"""
        if not node.body:
            return 0
        
        first_line = node.body[0].lineno
        last_line = self._get_end_line(node)
        return last_line - first_line + 1
    
    def _get_end_line(self, node: ast.AST) -> int:
        """获取节点结束行号"""
        if hasattr(node, 'end_lineno') and node.end_lineno:
            return node.end_lineno
        
        max_line = node.lineno
        for child in ast.iter_child_nodes(node):
            child_end = self._get_end_line(child)
            if child_end > max_line:
                max_line = child_end
        return max_line


class ASTAnalyzer:
    """AST静态分析器"""
    
    def __init__(self):
        logger.info("AST静态分析器初始化完成")
    
    def analyze(
        self,
        source_code: str,
        filename: str = "<string>"
    ) -> CodeStructure:
        """
        分析Python代码
        
        Args:
            source_code: 源代码字符串
            filename: 文件名（用于错误报告）
        
        Returns:
            代码结构信息
        """
        try:
            tree = ast.parse(source_code, filename=filename)
            
            visitor = ASTNodeVisitor(source_code)
            visitor.structure.filename = filename
            visitor.visit(tree)
            
            self._calculate_complexity(visitor.structure)
            
            logger.debug(f"代码分析完成: {visitor.structure.total_functions} 个函数, {visitor.structure.total_classes} 个类")
            
            return visitor.structure
            
        except SyntaxError as e:
            logger.warning(f"代码解析失败: {e}")
            structure = CodeStructure(
                filename=filename,
                source_code=source_code,
                parse_errors=[f"SyntaxError at line {e.lineno}: {e.msg}"]
            )
            lines = source_code.split('\n')
            structure.line_count = len(lines)
            return structure
        except Exception as e:
            logger.error(f"代码分析出错: {e}")
            structure = CodeStructure(
                filename=filename,
                source_code=source_code,
                parse_errors=[f"Analysis error: {str(e)}"]
            )
            return structure
    
    def analyze_file(self, file_path: Union[str, Path]) -> CodeStructure:
        """
        分析Python文件
        
        Args:
            file_path: 文件路径
        
        Returns:
            代码结构信息
        """
        file_path = Path(file_path)
        
        try:
            source_code = file_path.read_text(encoding='utf-8')
            return self.analyze(source_code, filename=str(file_path))
        except Exception as e:
            logger.error(f"读取文件失败: {e}")
            return CodeStructure(
                filename=str(file_path),
                parse_errors=[f"File read error: {str(e)}"]
            )
    
    def _calculate_complexity(self, structure: CodeStructure):
        """计算复杂度"""
        def calculate_cyclomatic_complexity(func: FunctionInfo, control_flows: List[ControlFlowNode]) -> int:
            complexity = 1
            
            func_calls = [
                n for n in control_flows
                if n.line_number >= func.line_number
                and (func.end_line_number == 0 or n.line_number <= func.end_line_number)
            ]
            
            for node in func_calls:
                if node.node_type in ["if", "for", "while", "try"]:
                    complexity += 1
                if node.has_else:
                    complexity += 1
                if node.has_except:
                    complexity += 1
            
            return complexity
        
        for func in structure.functions:
            func.complexity_score = calculate_cyclomatic_complexity(func, structure.control_flow_nodes)
        
        for cls in structure.classes:
            for method in cls.methods:
                method.complexity_score = calculate_cyclomatic_complexity(method, structure.control_flow_nodes)
    
    def get_security_hotspots(self, structure: CodeStructure) -> List[Dict[str, Any]]:
        """
        获取安全热点
        
        Args:
            structure: 代码结构
        
        Returns:
            安全热点列表
        """
        hotspots = []
        
        dangerous_imports = {
            "subprocess": "可能存在命令注入风险",
            "os.system": "可能存在命令注入风险",
            "eval": "代码执行风险",
            "exec": "代码执行风险",
            "pickle": "反序列化风险",
            "marshal": "反序列化风险",
            "shelve": "反序列化风险",
            "sqlite3": "可能存在SQL注入风险",
            "psycopg2": "可能存在SQL注入风险",
            "MySQLdb": "可能存在SQL注入风险",
        }
        
        for imp in structure.imports:
            module_name = imp.module_name.lower()
            
            for dangerous_module, description in dangerous_imports.items():
                if dangerous_module in module_name:
                    hotspots.append({
                        "type": "dangerous_import",
                        "module": imp.module_name,
                        "description": description,
                        "line_number": imp.line_number,
                        "severity": "high"
                    })
        
        dangerous_calls = {
            "eval": "使用eval可能导致任意代码执行",
            "exec": "使用exec可能导致任意代码执行",
            "compile": "动态编译代码可能存在风险",
            "__import__": "动态导入可能存在风险",
            "subprocess.call": "可能存在命令注入风险",
            "subprocess.Popen": "可能存在命令注入风险",
            "subprocess.run": "可能存在命令注入风险",
            "os.system": "可能存在命令注入风险",
            "os.popen": "可能存在命令注入风险",
            "pickle.loads": "反序列化不受信任的数据可能导致任意代码执行",
            "pickle.load": "反序列化不受信任的数据可能导致任意代码执行",
            "marshal.loads": "反序列化不受信任的数据可能导致任意代码执行",
            "marshal.load": "反序列化不受信任的数据可能导致任意代码执行",
        }
        
        for call in structure.all_calls:
            for dangerous_func, description in dangerous_calls.items():
                if call.func_name == dangerous_func or call.func_name.endswith(f".{dangerous_func}"):
                    hotspots.append({
                        "type": "dangerous_call",
                        "function": call.func_name,
                        "description": description,
                        "line_number": call.line_number,
                        "severity": "critical"
                    })
        
        for imp in structure.imports:
            if "yaml" in imp.module_name.lower():
                for call in structure.all_calls:
                    if "yaml.load" in call.func_name and "Loader" not in str(call.args):
                        hotspots.append({
                            "type": "yaml_unsafe_load",
                            "function": call.func_name,
                            "description": "yaml.load没有指定安全Loader，可能存在反序列化风险",
                            "line_number": call.line_number,
                            "severity": "high"
                        })
        
        return hotspots
    
    def get_performance_hotspots(self, structure: CodeStructure) -> List[Dict[str, Any]]:
        """
        获取性能热点
        
        Args:
            structure: 代码结构
        
        Returns:
            性能热点列表
        """
        hotspots = []
        
        for func in structure.functions:
            if func.complexity_score > 10:
                hotspots.append({
                    "type": "high_complexity",
                    "function": func.name,
                    "description": f"圈复杂度为 {func.complexity_score}，建议重构",
                    "line_number": func.line_number,
                    "severity": "medium" if func.complexity_score > 15 else "low"
                })
            
            if func.body_line_count > 100:
                hotspots.append({
                    "type": "long_function",
                    "function": func.name,
                    "description": f"函数体有 {func.body_line_count} 行，建议拆分为多个小函数",
                    "line_number": func.line_number,
                    "severity": "medium"
                })
        
        nested_loops = [n for n in structure.control_flow_nodes if n.nested_depth > 2]
        for node in nested_loops:
            hotspots.append({
                "type": "deep_nesting",
                "node_type": node.node_type,
                "description": f"嵌套深度为 {node.nested_depth}，考虑提取逻辑或重构",
                "line_number": node.line_number,
                "severity": "medium"
            })
        
        return hotspots
    
    def get_quality_issues(self, structure: CodeStructure) -> List[Dict[str, Any]]:
        """
        获取代码质量问题
        
        Args:
            structure: 代码结构
        
        Returns:
            代码质量问题列表
        """
        issues = []
        
        if structure.has_docstring_coverage < 0.3:
            issues.append({
                "type": "low_docstring_coverage",
                "description": f"文档覆盖率为 {structure.has_docstring_coverage:.1%}，建议添加更多文档字符串",
                "severity": "medium"
            })
        
        if structure.type_annotation_coverage < 0.2 and structure.total_functions > 3:
            issues.append({
                "type": "low_type_annotation",
                "description": f"类型注解覆盖率为 {structure.type_annotation_coverage:.1%}，建议添加类型注解",
                "severity": "low"
            })
        
        for func in structure.functions:
            if len(func.parameters) > 5:
                issues.append({
                    "type": "too_many_parameters",
                    "function": func.name,
                    "description": f"函数有 {len(func.parameters)} 个参数，考虑使用数据类或关键字参数",
                    "line_number": func.line_number,
                    "severity": "low"
                })
        
        for cls in structure.classes:
            if len(cls.methods) > 20:
                issues.append({
                    "type": "large_class",
                    "class": cls.name,
                    "description": f"类有 {len(cls.methods)} 个方法，考虑拆分为多个职责单一的类",
                    "line_number": cls.line_number,
                    "severity": "medium"
                })
        
        return issues


_ast_analyzer_instance: Optional[ASTAnalyzer] = None


def get_ast_analyzer() -> ASTAnalyzer:
    """获取AST分析器单例"""
    global _ast_analyzer_instance
    if _ast_analyzer_instance is None:
        _ast_analyzer_instance = ASTAnalyzer()
    return _ast_analyzer_instance
