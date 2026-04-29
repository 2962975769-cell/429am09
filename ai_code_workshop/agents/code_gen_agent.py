"""代码生成智能体"""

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
from ai_code_workshop.utils.helpers import extract_code_from_text


class CodeStyle(Enum):
    """代码风格"""
    PEP8 = "pep8"
    GOOGLE = "google"
    AIRBNB = "airbnb"
    CUSTOM = "custom"


@dataclass
class GeneratedFile:
    """生成的文件"""
    filename: str
    content: str
    language: str = "python"
    file_type: str = "source"  # source, test, config, doc
    description: str = ""
    
    imports: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    
    lines_of_code: int = 0
    complexity_score: float = 0.0
    
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ArchitecturePlan:
    """架构计划"""
    overall_design: str = ""
    
    modules: List[Dict[str, Any]] = field(default_factory=list)
    files: List[Dict[str, Any]] = field(default_factory=list)
    
    design_patterns: List[str] = field(default_factory=list)
    tech_stack: List[str] = field(default_factory=list)
    
    dependencies: List[str] = field(default_factory=list)
    
    complexity_assessment: str = "medium"  # low, medium, high
    estimated_effort_hours: float = 0.0


@dataclass
class CodeGenerationResult:
    """代码生成结果"""
    success: bool = True
    
    architecture_plan: Optional[ArchitecturePlan] = None
    generated_files: List[GeneratedFile] = field(default_factory=list)
    
    total_files: int = 0
    total_lines_of_code: int = 0
    
    setup_instructions: str = ""
    usage_examples: List[str] = field(default_factory=list)
    
    potential_issues: List[str] = field(default_factory=list)
    next_steps: List[str] = field(default_factory=list)
    
    confidence: float = 0.7
    error: Optional[str] = None


class CodeGenAgent(BaseAgent):
    """代码生成智能体"""
    
    def __init__(
        self,
        name: str = "CodeGenerator",
        llm_client=None,
        knowledge_base=None
    ):
        config = AgentConfig(
            name=name,
            role="code_generator",
            description="负责根据需求生成高质量代码",
            system_prompt=self._get_system_prompt(),
            max_iterations=5,
            enable_knowledge_retrieval=True,
            enable_reflection=True,
            temperature=0.7
        )
        
        super().__init__(config, llm_client, knowledge_base)
        
        self.generation_history: List[Dict[str, Any]] = []
    
    def _get_system_prompt(self) -> str:
        return """你是一个资深的软件工程师，擅长根据需求生成高质量、可维护的代码。

你的核心能力：
1. 理解复杂的业务需求并转化为技术实现
2. 设计清晰的软件架构和模块结构
3. 编写干净、高效、符合最佳实践的代码
4. 提供完整的测试和文档
5. 考虑代码的可维护性和扩展性

代码原则：
- 遵循SOLID原则
- 使用有意义的命名
- 保持函数单一职责
- 编写清晰的文档字符串和注释
- 处理边界条件和异常
- 考虑性能和安全
- 编写可测试的代码

输出要求：
- 完整的可执行代码
- 清晰的模块结构
- 必要的导入和依赖
- 使用说明和示例
- 潜在问题和注意事项"""
    
    def _setup_capabilities(self):
        self.capabilities = [
            AgentCapability(
                name="architecture_design",
                description="设计软件架构和模块结构",
                input_types=["requirements"],
                output_types=["architecture_plan", "module_design"],
                confidence=0.9,
                tags=["architecture", "design", "planning"]
            ),
            AgentCapability(
                name="code_generation",
                description="根据需求生成代码",
                input_types=["requirements", "architecture"],
                output_types=["code", "files"],
                confidence=0.9,
                tags=["code", "generation", "implementation"]
            ),
            AgentCapability(
                name="code_refactoring",
                description="重构和优化现有代码",
                input_types=["existing_code", "improvement_suggestions"],
                output_types=["refactored_code", "improvements"],
                confidence=0.85,
                tags=["refactoring", "optimization", "improvement"]
            ),
            AgentCapability(
                name="test_generation",
                description="生成测试代码",
                input_types=["source_code", "requirements"],
                output_types=["test_code", "test_cases"],
                confidence=0.85,
                tags=["testing", "test_generation", "quality"]
            )
        ]
    
    async def _execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行代码生成任务"""
        task_type = task.get("task_type", "code_generation")
        
        if task_type == "architecture_design":
            return await self._do_architecture_design(task)
        elif task_type == "test_generation":
            return await self._do_test_generation(task)
        elif task_type == "code_refactoring":
            return await self._do_code_refactoring(task)
        else:
            return await self._do_code_generation(task)
    
    async def _do_code_generation(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行代码生成"""
        requirement = task.get("requirement", task.get("description", ""))
        tech_stack = task.get("tech_stack", ["python"])
        context = task.get("context", "")
        existing_code = task.get("existing_code", "")
        
        if not requirement:
            return {
                "success": False,
                "error": "没有提供代码生成需求",
                "agent": self.config.name
            }
        
        architecture_plan = await self._design_architecture(requirement, tech_stack, context)
        
        generated_files = await self._generate_files(
            requirement=requirement,
            architecture=architecture_plan,
            tech_stack=tech_stack,
            context=context,
            existing_code=existing_code
        )
        
        result = CodeGenerationResult(
            success=True,
            architecture_plan=architecture_plan,
            generated_files=generated_files,
            total_files=len(generated_files),
            total_lines_of_code=sum(f.lines_of_code for f in generated_files),
            confidence=0.8
        )
        
        self.generation_history.append({
            "requirement": requirement,
            "result": result.to_dict() if hasattr(result, 'to_dict') else str(result),
            "timestamp": datetime.now().isoformat()
        })
        
        return {
            "success": True,
            "output": {
                "architecture": {
                    "overall_design": architecture_plan.overall_design,
                    "modules": architecture_plan.modules,
                    "files": architecture_plan.files,
                    "design_patterns": architecture_plan.design_patterns,
                    "tech_stack": architecture_plan.tech_stack,
                    "dependencies": architecture_plan.dependencies
                },
                "files": [
                    {
                        "filename": f.filename,
                        "content": f.content,
                        "language": f.language,
                        "description": f.description,
                        "lines_of_code": f.lines_of_code
                    }
                    for f in generated_files
                ],
                "summary": {
                    "total_files": len(generated_files),
                    "total_lines": sum(f.lines_of_code for f in generated_files)
                }
            },
            "confidence": result.confidence,
            "agent": self.config.name
        }
    
    async def _design_architecture(
        self,
        requirement: str,
        tech_stack: List[str],
        context: str
    ) -> ArchitecturePlan:
        """设计架构"""
        prompt = f"""请根据以下需求设计软件架构：

**需求：**
{requirement}

**技术栈：**
{', '.join(tech_stack)}

**上下文：**
{context or '无额外上下文'}

请提供完整的架构设计，包括：
1. 整体设计思路
2. 模块划分和职责
3. 文件结构
4. 使用的设计模式
5. 依赖关系
6. 复杂度评估

请以JSON格式输出：
{{
    "overall_design": "整体设计描述",
    "modules": [
        {{
            "name": "模块名",
            "responsibility": "模块职责",
            "key_components": ["组件1", "组件2"]
        }}
    ],
    "files": [
        {{
            "filename": "文件名.py",
            "purpose": "文件用途",
            "dependencies": ["依赖1"]
        }}
    ],
    "design_patterns": ["设计模式1", "设计模式2"],
    "tech_stack": ["技术1", "技术2"],
    "dependencies": ["依赖库1", "依赖库2"],
    "complexity_assessment": "low/medium/high",
    "estimated_effort_hours": 8.0
}}
"""
        
        response = await self._chat_with_llm(prompt)
        
        from ai_code_workshop.utils.helpers import parse_json_response
        
        parsed, error = parse_json_response(response)
        
        plan = ArchitecturePlan()
        
        if parsed:
            plan.overall_design = parsed.get("overall_design", "")
            plan.modules = parsed.get("modules", [])
            plan.files = parsed.get("files", [])
            plan.design_patterns = parsed.get("design_patterns", [])
            plan.tech_stack = parsed.get("tech_stack", tech_stack)
            plan.dependencies = parsed.get("dependencies", [])
            plan.complexity_assessment = parsed.get("complexity_assessment", "medium")
            plan.estimated_effort_hours = parsed.get("estimated_effort_hours", 0.0)
        else:
            plan.overall_design = response[:500]
        
        return plan
    
    async def _generate_files(
        self,
        requirement: str,
        architecture: ArchitecturePlan,
        tech_stack: List[str],
        context: str,
        existing_code: str
    ) -> List[GeneratedFile]:
        """生成文件"""
        files = []
        
        if architecture.files:
            for file_info in architecture.files:
                filename = file_info.get("filename", "main.py")
                purpose = file_info.get("purpose", "")
                
                file_content = await self._generate_single_file(
                    filename=filename,
                    purpose=purpose,
                    requirement=requirement,
                    architecture=architecture,
                    tech_stack=tech_stack,
                    context=context,
                    existing_code=existing_code
                )
                
                generated_file = GeneratedFile(
                    filename=filename,
                    content=file_content,
                    language="python" if filename.endswith(".py") else "unknown",
                    description=purpose,
                    lines_of_code=len(file_content.split('\n'))
                )
                files.append(generated_file)
        else:
            file_content = await self._generate_single_file(
                filename="main.py",
                purpose="主程序文件",
                requirement=requirement,
                architecture=architecture,
                tech_stack=tech_stack,
                context=context,
                existing_code=existing_code
            )
            
            generated_file = GeneratedFile(
                filename="main.py",
                content=file_content,
                language="python",
                description="主程序文件",
                lines_of_code=len(file_content.split('\n'))
            )
            files.append(generated_file)
        
        return files
    
    async def _generate_single_file(
        self,
        filename: str,
        purpose: str,
        requirement: str,
        architecture: ArchitecturePlan,
        tech_stack: List[str],
        context: str,
        existing_code: str
    ) -> str:
        """生成单个文件"""
        prompt = f"""请生成以下文件的代码：

**文件名：** {filename}

**文件用途：** {purpose}

**整体需求：**
{requirement}

**架构设计：**
{architecture.overall_design}

**技术栈：**
{', '.join(tech_stack)}
"""
        
        if context:
            prompt += f"""
**上下文信息：**
{context}
"""
        
        if existing_code:
            prompt += f"""
**现有代码参考：**
{existing_code[:2000]}
"""
        
        prompt += """

请生成完整的可执行代码，要求：
1. 包含必要的导入
2. 使用类型注解
3. 编写详细的文档字符串
4. 处理边界情况和异常
5. 添加必要的注释
6. 遵循PEP 8规范

请用代码块包裹你的代码输出。"""
        
        response = await self._chat_with_llm(prompt)
        
        code_blocks = extract_code_from_text(response, language="python")
        
        if code_blocks:
            return code_blocks[0]
        
        return response
    
    async def _do_architecture_design(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行架构设计"""
        requirement = task.get("requirement", task.get("description", ""))
        tech_stack = task.get("tech_stack", ["python"])
        
        plan = await self._design_architecture(requirement, tech_stack, "")
        
        return {
            "success": True,
            "output": {
                "architecture_plan": {
                    "overall_design": plan.overall_design,
                    "modules": plan.modules,
                    "files": plan.files,
                    "design_patterns": plan.design_patterns,
                    "tech_stack": plan.tech_stack,
                    "dependencies": plan.dependencies,
                    "complexity_assessment": plan.complexity_assessment,
                    "estimated_effort_hours": plan.estimated_effort_hours
                }
            },
            "confidence": 0.85,
            "agent": self.config.name
        }
    
    async def _do_test_generation(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行测试生成"""
        source_code = task.get("source_code", "")
        requirements = task.get("requirements", "")
        
        prompt = f"""请为以下代码生成测试用例：

**源代码：**
{source_code}

**需求说明：**
{requirements or '请根据代码功能生成测试'}

请生成完整的测试代码，包括：
1. 单元测试
2. 边界条件测试
3. 异常情况测试
4. 使用pytest或unittest框架"""
        
        response = await self._chat_with_llm(prompt)
        
        code_blocks = extract_code_from_text(response, language="python")
        
        return {
            "success": True,
            "output": {
                "test_code": code_blocks[0] if code_blocks else response,
                "source_code_preview": source_code[:500]
            },
            "confidence": 0.75,
            "agent": self.config.name
        }
    
    async def _do_code_refactoring(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行代码重构"""
        existing_code = task.get("existing_code", "")
        improvement_suggestions = task.get("improvement_suggestions", "")
        
        prompt = f"""请重构以下代码：

**现有代码：**
{existing_code}

**改进建议：**
{improvement_suggestions or '请根据最佳实践进行重构'}

请提供：
1. 重构后的代码
2. 所做的改进说明
3. 重构的原因"""
        
        response = await self._chat_with_llm(prompt)
        
        code_blocks = extract_code_from_text(response, language="python")
        
        return {
            "success": True,
            "output": {
                "refactored_code": code_blocks[0] if code_blocks else response,
                "analysis": response,
                "original_code_preview": existing_code[:500]
            },
            "confidence": 0.8,
            "agent": self.config.name
        }
