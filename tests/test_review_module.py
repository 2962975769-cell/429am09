"""审查模块测试 - 测试所有审查相关的组件"""

import asyncio
import unittest


class TestASTAnalyzer(unittest.TestCase):
    """AST分析器测试"""
    
    def test_analyze_basic_code(self):
        """测试分析基本代码"""
        from ai_code_workshop.agents.review.ast_analyzer import (
            ASTAnalyzer,
            CodeStructure
        )
        
        analyzer = ASTAnalyzer()
        
        code = """
\"\"\"测试模块\"\"\"

import os
import sys
from typing import List

def greet(name: str) -> str:
    \"\"\"问候函数\"\"\"
    return f"Hello, {name}!"

class Calculator:
    \"\"\"计算器类\"\"\"
    
    def __init__(self):
        self.result = 0
    
    def add(self, a: int, b: int) -> int:
        \"\"\"加法\"\"\"
        return a + b
"""
        
        structure = analyzer.analyze(code, "test.py")
        
        self.assertIsInstance(structure, CodeStructure)
        self.assertEqual(structure.total_functions, 1)
        self.assertEqual(structure.total_classes, 1)
        self.assertEqual(len(structure.imports), 3)
        
        greet_func = structure.functions[0]
        self.assertEqual(greet_func.name, "greet")
        self.assertTrue(greet_func.has_docstring)
        self.assertTrue(greet_func.has_type_annotations)
        
        calc_class = structure.classes[0]
        self.assertEqual(calc_class.name, "Calculator")
        self.assertTrue(calc_class.has_docstring)
        self.assertEqual(len(calc_class.methods), 2)
    
    def test_get_security_hotspots(self):
        """测试获取安全热点"""
        from ai_code_workshop.agents.review.ast_analyzer import ASTAnalyzer
        
        analyzer = ASTAnalyzer()
        
        unsafe_code = """
import os
import pickle
import subprocess

def run_command(cmd):
    os.system(cmd)

def load_data(data):
    return pickle.loads(data)

def execute_script(script):
    subprocess.run(script, shell=True)
"""
        
        structure = analyzer.analyze(unsafe_code, "unsafe.py")
        hotspots = analyzer.get_security_hotspots(structure)
        
        self.assertGreater(len(hotspots), 0)
        
        types = [h.get("type") for h in hotspots]
        self.assertIn("dangerous_module", types)
        self.assertIn("dangerous_function", types)
    
    def test_get_performance_hotspots(self):
        """测试获取性能热点"""
        from ai_code_workshop.agents.review.ast_analyzer import ASTAnalyzer
        
        analyzer = ASTAnalyzer()
        
        bad_code = """
def slow_function(items):
    result = ""
    for item in items:
        result += item
    return result

def nested_loops(data):
    for i in data:
        for j in i:
            for k in j:
                print(k)
"""
        
        structure = analyzer.analyze(bad_code, "bad.py")
        hotspots = analyzer.get_performance_hotspots(structure)
        
        self.assertGreater(len(hotspots), 0)
    
    def test_singleton_ast_analyzer(self):
        """测试单例模式"""
        from ai_code_workshop.agents.review.ast_analyzer import get_ast_analyzer
        
        a1 = get_ast_analyzer()
        a2 = get_ast_analyzer()
        
        self.assertIs(a1, a2)


class TestRuleEngine(unittest.TestCase):
    """规则引擎测试"""
    
    def test_rule_engine_creation(self):
        """测试规则引擎创建"""
        from ai_code_workshop.agents.review.rule_engine import (
            RuleEngine,
            get_rule_engine
        )
        
        engine = RuleEngine()
        
        self.assertIsNotNone(engine)
        
        available_rules = engine.get_available_rules()
        self.assertGreater(len(available_rules), 0)
        
        rule_ids = [r["rule_id"] for r in available_rules]
        self.assertIn("dangerous_eval", rule_ids)
        self.assertIn("function_complexity", rule_ids)
        self.assertIn("documentation", rule_ids)
    
    def test_singleton_rule_engine(self):
        """测试单例模式"""
        from ai_code_workshop.agents.review.rule_engine import get_rule_engine
        
        e1 = get_rule_engine()
        e2 = get_rule_engine()
        
        self.assertIs(e1, e2)
    
    def test_check_unsafe_code(self):
        """测试检查不安全代码"""
        from ai_code_workshop.agents.review.rule_engine import RuleEngine, RuleCategory, RuleSeverity
        
        engine = RuleEngine()
        
        unsafe_code = """
import os
import pickle

def run_cmd(cmd):
    os.system(cmd)

def load_data(data):
    return pickle.loads(data)

def bad_func(a, b, c, d, e, f, g, h):
    \"\"\"一个很坏的函数\"\"\"
    for i in range(10):
        for j in range(10):
            for k in range(10):
                print(i + j + k)
    return a + b + c + d + e + f + g + h
"""
        
        matches = engine.check(unsafe_code, "unsafe.py")
        
        self.assertGreater(len(matches), 0)
        
        for match in matches:
            self.assertIsNotNone(match.rule_id)
            self.assertIsNotNone(match.rule_name)
            self.assertIsNotNone(match.severity)
            self.assertIsNotNone(match.category)
    
    def test_enable_disable_rules(self):
        """测试启用/禁用规则"""
        from ai_code_workshop.agents.review.rule_engine import RuleEngine
        
        engine = RuleEngine()
        
        rules_before = engine.get_available_rules()
        
        engine.disable_rule("print_statement")
        
        rules_after = engine.get_available_rules()
        
        disabled_rules = [r for r in rules_after if not r["enabled"]]
        self.assertGreater(len(disabled_rules), 0)
        
        engine.enable_rule("print_statement")
        
        rules_final = engine.get_available_rules()
        print_rule = [r for r in rules_final if r["rule_id"] == "print_statement"][0]
        self.assertTrue(print_rule["enabled"])


class TestBaseReviewer(unittest.TestCase):
    """审查器基类测试"""
    
    def test_base_reviewer_abstract(self):
        """测试基类是抽象的"""
        from ai_code_workshop.agents.review.base_reviewer import BaseReviewer
        
        with self.assertRaises(TypeError):
            BaseReviewer()
    
    def test_scan_patterns(self):
        """测试模式扫描方法"""
        from ai_code_workshop.agents.review.base_reviewer import BaseReviewer, ReviewContext
        
        patterns = {
            "print_usage": {
                "pattern": r'^\s*print\s*\(',
                "severity": "low",
                "category": "best_practice",
                "title": "检测到print语句",
                "description": "生产代码中应该使用logging",
                "suggested_fix": "使用logging模块"
            },
            "eval_usage": {
                "pattern": r'\beval\s*\(',
                "severity": "critical",
                "category": "security",
                "title": "检测到eval使用",
                "description": "eval可能导致任意代码执行",
                "suggested_fix": "避免使用eval"
            }
        }
        
        class TestReviewer(BaseReviewer):
            reviewer_name = "TestReviewer"
            reviewer_type = "test"
            
            async def review(self, context: ReviewContext):
                issues = self._scan_patterns(context.source_code, patterns)
                return self._create_report(issues)
        
        reviewer = TestReviewer()
        
        test_code = """
print("Hello")
x = eval("1 + 1")
"""
        
        async def run_test():
            context = ReviewContext(
                source_code=test_code,
                filename="test.py"
            )
            report = await reviewer.review(context)
            return report
        
        report = asyncio.run(run_test())
        
        self.assertEqual(len(report.issues), 2)
        
        severities = [i.severity for i in report.issues]
        self.assertIn("low", severities)
        self.assertIn("critical", severities)
    
    def test_count_lines(self):
        """测试行计数方法"""
        from ai_code_workshop.agents.review.base_reviewer import BaseReviewer, ReviewContext
        
        class TestReviewer(BaseReviewer):
            reviewer_name = "TestReviewer"
            reviewer_type = "test"
            
            async def review(self, context: ReviewContext):
                return self._create_report([])
        
        reviewer = TestReviewer()
        
        test_code = '''"""模块文档字符串"""

# 这是一个注释
import os

def hello():
    """函数文档字符串"""
    print("Hello")

# 空行

class Test:
    """类文档字符串"""
    pass
'''
        
        code_lines, comment_lines, blank_lines = reviewer._count_lines(test_code)
        
        self.assertGreater(code_lines, 0)
        self.assertGreater(comment_lines, 0)
        self.assertGreater(blank_lines, 0)


class TestCompositeReviewer(unittest.TestCase):
    """组合审查器测试"""
    
    def test_add_remove_reviewer(self):
        """测试添加/移除审查器"""
        from ai_code_workshop.agents.review.base_reviewer import (
            BaseReviewer,
            CompositeReviewer,
            ReviewContext
        )
        
        class DummyReviewer(BaseReviewer):
            reviewer_name = "Dummy"
            reviewer_type = "dummy"
            
            async def review(self, context: ReviewContext):
                return self._create_report([])
        
        composite = CompositeReviewer()
        
        self.assertEqual(len(composite._reviewers), 0)
        
        reviewer1 = DummyReviewer()
        composite.add_reviewer(reviewer1)
        
        self.assertEqual(len(composite._reviewers), 1)
        
        reviewer2 = DummyReviewer()
        reviewer2.reviewer_name = "Dummy2"
        composite.add_reviewer(reviewer2)
        
        self.assertEqual(len(composite._reviewers), 2)
        
        composite.remove_reviewer("Dummy")
        
        self.assertEqual(len(composite._reviewers), 1)
        self.assertEqual(composite._reviewers[0].reviewer_name, "Dummy2")
        
        retrieved = composite.get_reviewer("Dummy2")
        self.assertIsNotNone(retrieved)
        
        not_found = composite.get_reviewer("NonExistent")
        self.assertIsNone(not_found)


class TestReviewerModules(unittest.TestCase):
    """各个审查器模块测试"""
    
    def test_security_reviewer_creation(self):
        """测试安全审查器创建"""
        from ai_code_workshop.agents.review.security_reviewer import SecurityReviewer
        
        reviewer = SecurityReviewer()
        
        self.assertEqual(reviewer.reviewer_name, "SecurityReviewer")
        self.assertEqual(reviewer.reviewer_type, "security")
        self.assertTrue(reviewer._enable_static_analysis)
        self.assertTrue(reviewer._enable_llm_analysis)
        self.assertTrue(reviewer._enable_sast_rules)
    
    def test_performance_reviewer_creation(self):
        """测试性能审查器创建"""
        from ai_code_workshop.agents.review.performance_reviewer import PerformanceReviewer
        
        reviewer = PerformanceReviewer()
        
        self.assertEqual(reviewer.reviewer_name, "PerformanceReviewer")
        self.assertEqual(reviewer.reviewer_type, "performance")
        self.assertTrue(reviewer._enable_static_analysis)
        self.assertTrue(reviewer._enable_complexity_analysis)
    
    def test_quality_reviewer_creation(self):
        """测试质量审查器创建"""
        from ai_code_workshop.agents.review.quality_reviewer import QualityReviewer
        
        reviewer = QualityReviewer()
        
        self.assertEqual(reviewer.reviewer_name, "QualityReviewer")
        self.assertEqual(reviewer.reviewer_type, "quality")
    
    def test_compliance_reviewer_creation(self):
        """测试合规审查器创建"""
        from ai_code_workshop.agents.review.compliance_reviewer import ComplianceReviewer
        
        reviewer = ComplianceReviewer()
        
        self.assertEqual(reviewer.reviewer_name, "ComplianceReviewer")
        self.assertEqual(reviewer.reviewer_type, "compliance")
    
    def test_reviewer_registry(self):
        """测试审查器注册"""
        from ai_code_workshop.agents.review.base_reviewer import (
            get_available_reviewers,
            get_reviewer
        )
        
        registered = get_available_reviewers()
        
        self.assertIn("security", registered)
        self.assertIn("performance", registered)
        self.assertIn("quality", registered)
        self.assertIn("compliance", registered)
        
        security_class = get_reviewer("security")
        self.assertIsNotNone(security_class)
        
        not_found = get_reviewer("nonexistent")
        self.assertIsNone(not_found)


class TestReviewModuleImports(unittest.TestCase):
    """审查模块导入测试"""
    
    def test_import_all_from_review_module(self):
        """测试从审查模块导入所有内容"""
        from ai_code_workshop.agents.review import (
            ASTAnalyzer,
            RuleEngine,
            BaseReviewer,
            ReviewContext,
            SecurityReviewer,
            PerformanceReviewer,
            QualityReviewer,
            ComplianceReviewer
        )
        
        self.assertIsNotNone(ASTAnalyzer)
        self.assertIsNotNone(RuleEngine)
        self.assertIsNotNone(BaseReviewer)
        self.assertIsNotNone(ReviewContext)
        self.assertIsNotNone(SecurityReviewer)
        self.assertIsNotNone(PerformanceReviewer)
        self.assertIsNotNone(QualityReviewer)
        self.assertIsNotNone(ComplianceReviewer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
