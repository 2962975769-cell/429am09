"""安全审查器 - 专门负责代码安全性分析"""

from typing import List, Optional, Dict, Any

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
    RuleSeverity,
    RuleMatch
)
from ai_code_workshop.utils.llm_client import LLMClient, ChatMessage, get_llm_client


@register_reviewer
class SecurityReviewer(BaseReviewer):
    """安全审查器"""
    
    reviewer_name: str = "SecurityReviewer"
    reviewer_type: str = "security"
    
    SECURITY_CATEGORIES = [
        "injection",
        "data_exposure",
        "authentication",
        "authorization",
        "configuration",
        "input_validation",
        "output_encoding",
        "cryptography",
        "resource_management"
    ]
    
    def __init__(
        self,
        ast_analyzer=None,
        rule_engine=None,
        llm_client: Optional[LLMClient] = None
    ):
        super().__init__(ast_analyzer, rule_engine)
        
        self.llm_client = llm_client or get_llm_client()
        
        self._enable_static_analysis = True
        self._enable_llm_analysis = True
        self._enable_sast_rules = True
        
        self._high_risk_patterns = {
            "subprocess_shell": {
                "pattern": r'subprocess\.\w+\s*\([^,]+,\s*shell\s*=\s*True',
                "severity": "critical",
                "title": "检测到subprocess使用shell=True",
                "description": "使用shell=True可能导致命令注入漏洞，攻击者可以通过构造恶意输入执行任意命令。",
                "suggested_fix": "使用shell=False（默认值），并将命令和参数作为列表传递。"
            },
            "os_system": {
                "pattern": r'os\.system\s*\(',
                "severity": "high",
                "title": "检测到os.system调用",
                "description": "os.system存在命令注入风险，且不推荐在现代Python代码中使用。",
                "suggested_fix": "使用subprocess模块替代os.system，并避免使用shell=True。"
            },
            "eval_usage": {
                "pattern": r'\beval\s*\(',
                "severity": "critical",
                "title": "检测到eval函数使用",
                "description": "eval函数执行任意Python代码，如果输入来自不可信来源，会导致任意代码执行漏洞。",
                "suggested_fix": "如果可能，使用ast.literal_eval替代eval，或者重构代码避免使用动态代码执行。"
            },
            "exec_usage": {
                "pattern": r'\bexec\s*\(',
                "severity": "critical",
                "title": "检测到exec函数使用",
                "description": "exec函数执行任意Python代码，存在严重的安全风险。",
                "suggested_fix": "避免使用exec函数，考虑使用其他更安全的方式实现动态功能。"
            },
            "pickle_untrusted": {
                "pattern": r'pickle\.(loads?|load)\s*\(',
                "severity": "critical",
                "title": "检测到pickle反序列化操作",
                "description": "反序列化不受信任的数据可能导致任意代码执行。pickle不是安全的序列化格式。",
                "suggested_fix": "使用更安全的序列化格式如JSON，或确保只反序列化来自可信来源的数据。"
            },
            "hardcoded_secret": {
                "pattern": r'(?:password|passwd|pwd|secret|api[_-]?key|apikey|token|private[_-]?key|credential)\s*[=:]\s*["\'][^"\']{4,}["\']',
                "severity": "high",
                "title": "检测到可能的硬编码敏感信息",
                "description": "代码中可能包含硬编码的密码、密钥或令牌等敏感信息。",
                "suggested_fix": "使用环境变量、配置文件或密钥管理服务来存储敏感信息，不要硬编码在代码中。"
            },
            "unsafe_yaml_load": {
                "pattern": r'yaml\.load\s*\([^,)]+(?![^,)]*Loader\s*=\s*SafeLoader)',
                "severity": "high",
                "title": "检测到不安全的yaml.load调用",
                "description": "yaml.load在没有指定SafeLoader的情况下可能导致任意代码执行。",
                "suggested_fix": "使用yaml.safe_load或显式指定Loader=yaml.SafeLoader。"
            },
            "tempfile_mktemp": {
                "pattern": r'tempfile\.mktemp\s*\(',
                "severity": "medium",
                "title": "检测到tempfile.mktemp使用",
                "description": "mktemp已被弃用，存在竞态条件漏洞。",
                "suggested_fix": "使用tempfile.mkstemp或with tempfile.NamedTemporaryFile()替代。"
            },
            "weak_crypto": {
                "pattern": r'(?:hashlib\.md5|hashlib\.sha1|Crypto\.Cipher\.ARC2|Crypto\.Cipher\.ARC4|Crypto\.Cipher\.Blowfish|DES\.)',
                "severity": "high",
                "title": "检测到弱加密算法使用",
                "description": "使用了被认为是不安全的加密算法，如MD5、SHA1、DES等。",
                "suggested_fix": "使用更强的加密算法，如SHA-256、AES-256-GCM等。"
            },
            "insecure_requests": {
                "pattern": r'requests\.(get|post|put|delete|patch|head|options)\s*\([^)]*verify\s*=\s*False',
                "severity": "high",
                "title": "检测到禁用SSL验证的请求",
                "description": "设置verify=False会禁用SSL证书验证，使连接容易受到中间人攻击。",
                "suggested_fix": "不要设置verify=False。如果需要使用自签名证书，指定CA证书路径。"
            },
            "sql_injection_risk": {
                "pattern": r'(?:cursor\.execute|conn\.execute)\s*\(\s*[fF]?"[^"]*%s|\+\s*[\'"]?\w+|format\([^)]*\)|%[^%]+\s*%',
                "severity": "high",
                "title": "检测到潜在的SQL注入风险",
                "description": "代码中可能存在字符串拼接的SQL查询，这可能导致SQL注入漏洞。",
                "suggested_fix": "使用参数化查询或预编译语句，不要直接拼接SQL字符串。"
            }
        }
    
    async def review(self, context: ReviewContext) -> ReviewReport:
        """执行安全审查"""
        await self._prepare_context(context)
        
        all_issues: List[ReviewIssue] = []
        
        if self._enable_static_analysis and context.structure:
            static_issues = self._static_analysis(context)
            all_issues.extend(static_issues)
        
        if self._enable_sast_rules:
            rule_issues = self._rule_based_analysis(context)
            all_issues.extend(rule_issues)
        
        if self._enable_llm_analysis and len(all_issues) < 50:
            llm_issues = await self._llm_analysis(context)
            all_issues = self._merge_issues(all_issues, llm_issues)
        
        findings = self._generate_findings(context, all_issues)
        
        report = self._create_report(
            issues=all_issues,
            findings=findings,
            summary=self._generate_summary(context, all_issues)
        )
        
        security_score = self._calculate_security_score(report)
        report.scores = {"security": security_score}
        
        report.recommendations = self._generate_recommendations(all_issues)
        
        logger.info(f"安全审查完成: {report.total_issues} 个安全问题")
        
        return report
    
    def _static_analysis(self, context: ReviewContext) -> List[ReviewIssue]:
        """静态分析"""
        issues: List[ReviewIssue] = []
        
        if not context.structure:
            return issues
        
        lines = context.source_code.split('\n')
        
        import re
        
        for rule_name, rule_info in self._high_risk_patterns.items():
            pattern = rule_info["pattern"]
            
            matches = list(re.finditer(pattern, context.source_code, re.MULTILINE))
            
            for match in matches:
                line_number = context.source_code[:match.start()].count('\n') + 1
                
                issue = ReviewIssue(
                    severity=rule_info["severity"],
                    category="security",
                    title=rule_info["title"],
                    description=rule_info["description"],
                    line_number=line_number,
                    code_snippet=self._get_code_snippet(lines, line_number),
                    suggested_fix=rule_info["suggested_fix"],
                    confidence=0.9,
                    source="static_analysis"
                )
                issues.append(issue)
        
        if context.structure:
            hotspots = self.ast_analyzer.get_security_hotspots(context.structure)
            
            for hotspot in hotspots:
                issue = ReviewIssue(
                    severity=hotspot.get("severity", "high"),
                    category="security",
                    title=f"安全热点: {hotspot.get('type', 'unknown')}",
                    description=hotspot.get("description", ""),
                    line_number=hotspot.get("line_number"),
                    code_snippet=self._get_code_snippet(lines, hotspot.get("line_number", 0)) if hotspot.get("line_number") else None,
                    suggested_fix="请审查此代码是否存在安全风险",
                    confidence=0.8,
                    source="ast_analysis"
                )
                issues.append(issue)
        
        return issues
    
    def _rule_based_analysis(self, context: ReviewContext) -> List[ReviewIssue]:
        """基于规则的分析"""
        issues: List[ReviewIssue] = []
        
        try:
            rule_matches = self.rule_engine.check(
                source_code=context.source_code,
                filename=context.filename,
                categories=[RuleCategory.SECURITY]
            )
            
            for match in rule_matches:
                issue = ReviewIssue.from_rule_match(match, source="rule_engine")
                issues.append(issue)
                
        except Exception as e:
            logger.warning(f"规则引擎分析出错: {e}")
        
        return issues
    
    async def _llm_analysis(self, context: ReviewContext) -> List[ReviewIssue]:
        """LLM增强分析"""
        issues: List[ReviewIssue] = []
        
        try:
            prompt = self._build_security_prompt(context)
            
            messages = [
                ChatMessage(
                    role="system",
                    content=self._get_security_system_prompt()
                ),
                ChatMessage(
                    role="user",
                    content=prompt
                )
            ]
            
            response = await self.llm_client.chat(
                messages,
                temperature=0.2,
                max_tokens=4096
            )
            
            issues = self._parse_llm_response(response.content, context)
            
        except Exception as e:
            logger.warning(f"LLM安全分析出错: {e}")
        
        return issues
    
    def _get_security_system_prompt(self) -> str:
        return """你是一位专业的应用安全专家，擅长代码安全审计。

你的核心职责：
1. 识别代码中的安全漏洞和风险
2. 评估漏洞的严重程度
3. 提供具体的修复建议

重点关注的安全问题：
1. 注入漏洞（SQL注入、命令注入、代码注入、XSS等）
2. 敏感数据暴露（硬编码密钥、密码、令牌）
3. 认证和授权问题
4. 不安全的配置
5. 输入验证缺失
6. 不安全的加密使用
7. 资源管理问题
8. 已知漏洞的组件使用

输出要求：
- 以JSON格式输出问题列表
- 准确的行号定位
- 清晰的问题描述
- 具体的修复建议"""
    
    def _build_security_prompt(self, context: ReviewContext) -> str:
        code_preview = context.source_code[:8000] if len(context.source_code) > 8000 else context.source_code
        
        prompt = f"""请审查以下Python代码的安全性：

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

请找出所有安全问题，以JSON格式输出：

{
    "issues": [
        {
            "title": "问题标题",
            "description": "详细描述",
            "severity": "critical/high/medium/low/info",
            "line_number": 1,
            "code_snippet": "相关代码片段",
            "suggested_fix": "修复建议",
            "fix_code": "修复后的代码（可选）",
            "confidence": 0.9
        }
    ],
    "summary": "安全审查总结"
}
"""
        
        return prompt
    
    def _parse_llm_response(self, response: str, context: ReviewContext) -> List[ReviewIssue]:
        """解析LLM响应"""
        from ai_code_workshop.utils.helpers import parse_json_response
        
        issues: List[ReviewIssue] = []
        
        parsed, error = parse_json_response(response)
        
        if parsed and "issues" in parsed:
            for issue_data in parsed.get("issues", []):
                issue = ReviewIssue(
                    severity=issue_data.get("severity", "medium").lower(),
                    category="security",
                    title=issue_data.get("title", "未命名安全问题"),
                    description=issue_data.get("description", ""),
                    line_number=issue_data.get("line_number"),
                    code_snippet=issue_data.get("code_snippet"),
                    suggested_fix=issue_data.get("suggested_fix", ""),
                    fix_code=issue_data.get("fix_code"),
                    confidence=issue_data.get("confidence", 0.7),
                    source="llm_analysis"
                )
                issues.append(issue)
        
        return issues
    
    def _generate_findings(
        self,
        context: ReviewContext,
        issues: List[ReviewIssue]
    ) -> List[ReviewFinding]:
        """生成正面发现"""
        findings: List[ReviewFinding] = []
        
        critical_count = sum(1 for i in issues if i.severity == "critical")
        high_count = sum(1 for i in issues if i.severity == "high")
        
        if critical_count == 0 and high_count < 3:
            findings.append(ReviewFinding(
                title="代码安全状况良好",
                description="没有发现严重或高危的安全漏洞",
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
        
        summary_parts = [
            f"安全审查完成，共发现 {len(issues)} 个安全问题。"
        ]
        
        if critical_count > 0:
            summary_parts.append(f"⚠️ {critical_count} 个严重问题需要立即处理。")
        
        if high_count > 0:
            summary_parts.append(f"⚡ {high_count} 个高危问题需要优先处理。")
        
        if medium_count > 0:
            summary_parts.append(f"📝 {medium_count} 个中等问题建议修复。")
        
        if low_count > 0:
            summary_parts.append(f"💡 {low_count} 个低优先级问题可以稍后处理。")
        
        return " ".join(summary_parts)
    
    def _generate_recommendations(self, issues: List[ReviewIssue]) -> List[str]:
        """生成建议"""
        recommendations: List[str] = []
        
        critical_issues = [i for i in issues if i.severity == "critical"]
        if critical_issues:
            recommendations.append(f"立即修复所有严重问题（共 {len(critical_issues)} 个），这些问题可能导致系统被攻击。")
        
        high_issues = [i for i in issues if i.severity == "high"]
        if high_issues:
            recommendations.append(f"尽快修复高危问题（共 {len(high_issues)} 个），这些问题存在重大安全风险。")
        
        injection_issues = [i for i in issues if "注入" in i.title or "injection" in i.title.lower()]
        if injection_issues:
            recommendations.append("检查所有输入验证和参数化查询，防止注入攻击。")
        
        secret_issues = [i for i in issues if "硬编码" in i.title or "secret" in i.title.lower() or "password" in i.title.lower()]
        if secret_issues:
            recommendations.append("使用环境变量或密钥管理服务存储敏感信息，不要硬编码在代码中。")
        
        if not issues:
            recommendations.append("代码安全状况良好，建议定期进行安全审计。")
        
        return recommendations
    
    def _calculate_security_score(self, report: ReviewReport) -> float:
        """计算安全分数"""
        base_score = 100.0
        
        base_score -= report.critical_issues * 25
        base_score -= report.high_issues * 15
        base_score -= report.medium_issues * 7
        base_score -= report.low_issues * 3
        
        return max(0.0, min(100.0, base_score)) / 100.0
