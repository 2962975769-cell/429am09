"""主控制器 - 协调多智能体协作和任务流程编排"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
from uuid import uuid4

from loguru import logger

from ai_code_workshop.agents.base_agent import AgentState, AgentConfig
from ai_code_workshop.agents.coordinator_agent import CoordinatorAgent
from ai_code_workshop.agents.research_agent import ResearchAgent
from ai_code_workshop.agents.code_gen_agent import CodeGenAgent
from ai_code_workshop.agents.review_agent import ReviewAgent
from ai_code_workshop.knowledge.knowledge_base import KnowledgeBase, get_knowledge_base
from ai_code_workshop.reflection.reflection_engine import (
    ReflectionEngine,
    ReflectionDepth,
    get_reflection_engine
)
from ai_code_workshop.utils.config import get_config
from ai_code_workshop.utils.llm_client import get_llm_client, LLMClient


class ExecutionPhase(Enum):
    """执行阶段"""
    INITIALIZING = "initializing"
    REQUIREMENT_ANALYSIS = "requirement_analysis"
    TECHNICAL_RESEARCH = "technical_research"
    ARCHITECTURE_DESIGN = "architecture_design"
    CODE_GENERATION = "code_generation"
    QUALITY_REVIEW = "quality_review"
    REFLECTION = "reflection"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ExecutionResult:
    """执行结果"""
    execution_id: str = field(default_factory=lambda: uuid4().hex)
    
    success: bool = True
    phase: ExecutionPhase = ExecutionPhase.COMPLETED
    
    user_requirement: str = ""
    final_output: Dict[str, Any] = field(default_factory=dict)
    
    phase_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    generated_files: List[Dict[str, Any]] = field(default_factory=list)
    
    knowledge_used: List[Dict[str, Any]] = field(default_factory=list)
    knowledge_gained: List[Dict[str, Any]] = field(default_factory=list)
    
    reflection_summary: str = ""
    improvements_suggested: List[str] = field(default_factory=list)
    
    quality_scores: Dict[str, float] = field(default_factory=dict)
    
    total_duration_seconds: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    
    error: Optional[str] = None


@dataclass
class AgentRegistry:
    """智能体注册表"""
    name: str
    agent: Any
    role: str
    capabilities: List[str]
    status: AgentState = AgentState.READY


class Orchestrator:
    """主控制器 - 协调多智能体协作"""
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[LLMClient] = None,
        knowledge_base: Optional[KnowledgeBase] = None,
        reflection_engine: Optional[ReflectionEngine] = None
    ):
        self.config = config or {}
        self.global_config = get_config()
        
        self.llm_client = llm_client or get_llm_client()
        self.knowledge_base = knowledge_base or get_knowledge_base()
        self.reflection_engine = reflection_engine or get_reflection_engine()
        
        self._agents: Dict[str, AgentRegistry] = {}
        
        self._execution_history: List[ExecutionResult] = []
        
        self._initialize_agents()
        
        self._callbacks: Dict[str, List[Callable]] = {
            "on_phase_start": [],
            "on_phase_complete": [],
            "on_execution_start": [],
            "on_execution_complete": [],
            "on_error": [],
        }
        
        logger.info("主控制器初始化完成")
    
    def _initialize_agents(self):
        """初始化所有智能体"""
        coordinator = CoordinatorAgent(
            name="Coordinator",
            llm_client=self.llm_client,
            knowledge_base=self.knowledge_base
        )
        self._register_agent(
            name="coordinator",
            agent=coordinator,
            role="coordinator",
            capabilities=["task_decomposition", "task_assignment", "workflow_management"]
        )
        
        researcher = ResearchAgent(
            name="Researcher",
            llm_client=self.llm_client,
            knowledge_base=self.knowledge_base
        )
        self._register_agent(
            name="researcher",
            agent=researcher,
            role="researcher",
            capabilities=["technical_research", "technology_selection", "best_practice_research"]
        )
        
        code_generator = CodeGenAgent(
            name="CodeGenerator",
            llm_client=self.llm_client,
            knowledge_base=self.knowledge_base
        )
        self._register_agent(
            name="code_generator",
            agent=code_generator,
            role="code_generator",
            capabilities=["architecture_design", "code_generation", "test_generation", "code_refactoring"]
        )
        
        reviewer = ReviewAgent(
            name="Reviewer",
            llm_client=self.llm_client,
            knowledge_base=self.knowledge_base
        )
        self._register_agent(
            name="reviewer",
            agent=reviewer,
            role="reviewer",
            capabilities=["security_review", "code_quality_review", "performance_review", "compliance_review"]
        )
        
        logger.info(f"已注册 {len(self._agents)} 个智能体")
    
    def _register_agent(
        self,
        name: str,
        agent: Any,
        role: str,
        capabilities: List[str]
    ):
        """注册智能体"""
        self._agents[name] = AgentRegistry(
            name=name,
            agent=agent,
            role=role,
            capabilities=capabilities,
            status=AgentState.READY
        )
    
    def get_agent(self, name: str) -> Optional[Any]:
        """获取智能体"""
        if name in self._agents:
            return self._agents[name].agent
        return None
    
    def on(self, event: str, callback: Callable):
        """注册回调"""
        if event in self._callbacks:
            self._callbacks[event].append(callback)
    
    def _trigger_callback(self, event: str, data: Dict[str, Any]):
        """触发回调"""
        if event in self._callbacks:
            for callback in self._callbacks[event]:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        asyncio.create_task(callback(data))
                    else:
                        callback(data)
                except Exception as e:
                    logger.warning(f"回调执行出错: {e}")
    
    async def execute(
        self,
        user_requirement: str,
        context: Optional[Dict[str, Any]] = None,
        user_feedback: Optional[str] = None,
        enable_reflection: bool = True
    ) -> ExecutionResult:
        """
        执行完整的编程任务
        
        Args:
            user_requirement: 用户的自然语言需求
            context: 额外的上下文信息
            user_feedback: 用户的反馈（用于迭代优化）
            enable_reflection: 是否启用反思机制
        
        Returns:
            执行结果
        """
        start_time = datetime.now()
        
        result = ExecutionResult(
            user_requirement=user_requirement
        )
        
        logger.info(f"开始执行任务: {user_requirement[:100]}...")
        
        self._trigger_callback("on_execution_start", {
            "requirement": user_requirement,
            "execution_id": result.execution_id
        })
        
        try:
            result.phase = ExecutionPhase.INITIALIZING
            await self._initialize_execution(result, context)
            
            result.phase = ExecutionPhase.REQUIREMENT_ANALYSIS
            await self._analyze_requirements(result, user_requirement, context, user_feedback)
            
            result.phase = ExecutionPhase.TECHNICAL_RESEARCH
            await self._do_technical_research(result)
            
            result.phase = ExecutionPhase.ARCHITECTURE_DESIGN
            await self._design_architecture(result)
            
            result.phase = ExecutionPhase.CODE_GENERATION
            await self._generate_code(result)
            
            result.phase = ExecutionPhase.QUALITY_REVIEW
            await self._do_quality_review(result)
            
            if enable_reflection and self.global_config.reflection.enable_auto_reflection:
                result.phase = ExecutionPhase.REFLECTION
                await self._do_reflection(result, user_feedback)
            
            result.phase = ExecutionPhase.COMPLETED
            result.success = True
            
        except Exception as e:
            result.phase = ExecutionPhase.FAILED
            result.success = False
            result.error = str(e)
            
            logger.error(f"任务执行失败: {e}")
            self._trigger_callback("on_error", {
                "execution_id": result.execution_id,
                "error": str(e),
                "phase": result.phase.value
            })
        
        result.completed_at = datetime.now()
        result.total_duration_seconds = (result.completed_at - start_time).total_seconds()
        
        self._execution_history.append(result)
        
        self._trigger_callback("on_execution_complete", {
            "execution_id": result.execution_id,
            "success": result.success,
            "duration": result.total_duration_seconds
        })
        
        logger.info(f"任务执行完成，耗时: {result.total_duration_seconds:.2f}秒，成功: {result.success}")
        
        return result
    
    async def _initialize_execution(
        self,
        result: ExecutionResult,
        context: Optional[Dict[str, Any]]
    ):
        """初始化执行"""
        logger.info("初始化执行环境...")
        
        if self.global_config.agent.enable_knowledge_retrieval:
            relevant_knowledge = await self.knowledge_base.search(
                query=result.user_requirement,
                k=self.global_config.agent.retrieval_k
            )
            
            if relevant_knowledge:
                result.knowledge_used = relevant_knowledge
                logger.info(f"检索到 {len(relevant_knowledge)} 条相关知识")
        
        self._trigger_callback("on_phase_start", {
            "phase": ExecutionPhase.INITIALIZING.value,
            "execution_id": result.execution_id
        })
    
    async def _analyze_requirements(
        self,
        result: ExecutionResult,
        user_requirement: str,
        context: Optional[Dict[str, Any]],
        user_feedback: Optional[str]
    ):
        """分析需求"""
        logger.info("分析需求...")
        
        self._trigger_callback("on_phase_start", {
            "phase": ExecutionPhase.REQUIREMENT_ANALYSIS.value,
            "execution_id": result.execution_id
        })
        
        coordinator = self.get_agent("coordinator")
        
        analysis_task = {
            "task_type": "decompose",
            "description": user_requirement,
            "context": context or {},
            "user_feedback": user_feedback
        }
        
        analysis_result = await coordinator.execute(analysis_task)
        
        result.phase_results["requirement_analysis"] = analysis_result
        
        logger.info(f"需求分析完成: {analysis_result.get('success', False)}")
        
        self._trigger_callback("on_phase_complete", {
            "phase": ExecutionPhase.REQUIREMENT_ANALYSIS.value,
            "execution_id": result.execution_id,
            "result": analysis_result
        })
    
    async def _do_technical_research(self, result: ExecutionResult):
        """执行技术调研"""
        logger.info("执行技术调研...")
        
        self._trigger_callback("on_phase_start", {
            "phase": ExecutionPhase.TECHNICAL_RESEARCH.value,
            "execution_id": result.execution_id
        })
        
        researcher = self.get_agent("researcher")
        
        analysis_result = result.phase_results.get("requirement_analysis", {})
        decomposition = analysis_result.get("output", {}).get("decomposition", {})
        
        if decomposition:
            tech_stack = decomposition.get("recommended_tech_stack", [])
            query = f"技术选型和最佳实践: {result.user_requirement[:200]}"
        else:
            tech_stack = []
            query = result.user_requirement
        
        research_task = {
            "task_type": "research",
            "query": query,
            "tech_stack": tech_stack,
            "depth": "medium"
        }
        
        research_result = await researcher.execute(research_task)
        
        result.phase_results["technical_research"] = research_result
        
        logger.info(f"技术调研完成: {research_result.get('success', False)}")
        
        self._trigger_callback("on_phase_complete", {
            "phase": ExecutionPhase.TECHNICAL_RESEARCH.value,
            "execution_id": result.execution_id,
            "result": research_result
        })
    
    async def _design_architecture(self, result: ExecutionResult):
        """设计架构"""
        logger.info("设计系统架构...")
        
        self._trigger_callback("on_phase_start", {
            "phase": ExecutionPhase.ARCHITECTURE_DESIGN.value,
            "execution_id": result.execution_id
        })
        
        code_generator = self.get_agent("code_generator")
        
        research_result = result.phase_results.get("technical_research", {})
        research_output = research_result.get("output", {}).get("report", {})
        
        tech_stack = research_output.get("recommended_technologies", ["python"])
        
        architecture_task = {
            "task_type": "architecture_design",
            "requirement": result.user_requirement,
            "tech_stack": tech_stack,
            "research_context": research_output
        }
        
        architecture_result = await code_generator.execute(architecture_task)
        
        result.phase_results["architecture_design"] = architecture_result
        
        logger.info(f"架构设计完成: {architecture_result.get('success', False)}")
        
        self._trigger_callback("on_phase_complete", {
            "phase": ExecutionPhase.ARCHITECTURE_DESIGN.value,
            "execution_id": result.execution_id,
            "result": architecture_result
        })
    
    async def _generate_code(self, result: ExecutionResult):
        """生成代码"""
        logger.info("生成代码...")
        
        self._trigger_callback("on_phase_start", {
            "phase": ExecutionPhase.CODE_GENERATION.value,
            "execution_id": result.execution_id
        })
        
        code_generator = self.get_agent("code_generator")
        
        architecture_result = result.phase_results.get("architecture_design", {})
        architecture_output = architecture_result.get("output", {}).get("architecture_plan", {})
        
        research_result = result.phase_results.get("technical_research", {})
        research_output = research_result.get("output", {}).get("report", {})
        tech_stack = research_output.get("recommended_technologies", ["python"])
        
        code_gen_task = {
            "task_type": "code_generation",
            "requirement": result.user_requirement,
            "tech_stack": tech_stack,
            "architecture": architecture_output,
            "context": {
                "research": research_output,
                "architecture": architecture_output
            }
        }
        
        code_result = await code_generator.execute(code_gen_task)
        
        result.phase_results["code_generation"] = code_result
        
        if code_result.get("success"):
            output = code_result.get("output", {})
            files = output.get("files", [])
            result.generated_files = files
            result.final_output = output
            logger.info(f"代码生成完成，生成了 {len(files)} 个文件")
        else:
            logger.warning(f"代码生成失败: {code_result.get('error', '未知错误')}")
        
        self._trigger_callback("on_phase_complete", {
            "phase": ExecutionPhase.CODE_GENERATION.value,
            "execution_id": result.execution_id,
            "result": code_result
        })
    
    async def _do_quality_review(self, result: ExecutionResult):
        """执行质量审查"""
        logger.info("执行质量审查...")
        
        self._trigger_callback("on_phase_start", {
            "phase": ExecutionPhase.QUALITY_REVIEW.value,
            "execution_id": result.execution_id
        })
        
        reviewer = self.get_agent("reviewer")
        
        files = result.generated_files
        
        if not files:
            logger.warning("没有生成文件，跳过质量审查")
            result.phase_results["quality_review"] = {
                "success": False,
                "error": "没有生成文件可供审查"
            }
            return
        
        all_code = "\n\n".join([
            f"# 文件: {f.get('filename', 'unknown')}\n{f.get('content', '')}"
            for f in files
        ])
        
        review_task = {
            "task_type": "code_review",
            "code": all_code,
            "requirements": result.user_requirement,
            "context": {
                "files": files
            }
        }
        
        review_result = await reviewer.execute(review_task)
        
        result.phase_results["quality_review"] = review_result
        
        if review_result.get("success"):
            output = review_result.get("output", {}).get("review", {})
            result.quality_scores = output.get("scores", {})
            logger.info(f"质量审查完成，代码质量评分: {result.quality_scores.get('code_quality', 0):.2%}")
        
        self._trigger_callback("on_phase_complete", {
            "phase": ExecutionPhase.QUALITY_REVIEW.value,
            "execution_id": result.execution_id,
            "result": review_result
        })
    
    async def _do_reflection(
        self,
        result: ExecutionResult,
        user_feedback: Optional[str]
    ):
        """执行反思"""
        logger.info("执行反思和知识沉淀...")
        
        self._trigger_callback("on_phase_start", {
            "phase": ExecutionPhase.REFLECTION.value,
            "execution_id": result.execution_id
        })
        
        task_context = {
            "description": result.user_requirement,
            "task_type": "code_generation",
            "agent": "orchestrator",
            "phase_results": result.phase_results
        }
        
        execution_result = {
            "success": result.success,
            "output": result.final_output,
            "error": result.error,
            "quality_scores": result.quality_scores,
            "files_generated": len(result.generated_files)
        }
        
        reflection_result = await self.reflection_engine.reflect(
            task_context=task_context,
            execution_result=execution_result,
            depth=ReflectionDepth.NORMAL,
            user_feedback=user_feedback
        )
        
        result.reflection_summary = reflection_result.overall_assessment
        result.improvements_suggested = reflection_result.improvement_suggestions
        
        kb_stats = self.knowledge_base.get_stats()
        result.knowledge_gained = [
            {"type": "stats", "content": f"当前知识库共有 {kb_stats.get('total_knowledge', 0)} 条知识"}
        ]
        
        logger.info(f"反思完成: {reflection_result.overall_assessment[:100]}...")
        
        self._trigger_callback("on_phase_complete", {
            "phase": ExecutionPhase.REFLECTION.value,
            "execution_id": result.execution_id,
            "result": reflection_result
        })
    
    async def save_output_to_files(
        self,
        result: ExecutionResult,
        output_dir: str
    ):
        """将生成的文件保存到磁盘"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        saved_files = []
        
        for file_info in result.generated_files:
            filename = file_info.get("filename", "unknown.py")
            content = file_info.get("content", "")
            
            file_path = output_path / filename
            
            if file_path.parent != output_path:
                file_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_path.write_text(content, encoding="utf-8")
            saved_files.append(str(file_path))
            
            logger.info(f"保存文件: {file_path}")
        
        summary_path = output_path / "EXECUTION_SUMMARY.md"
        summary_content = self._generate_summary_markdown(result)
        summary_path.write_text(summary_content, encoding="utf-8")
        saved_files.append(str(summary_path))
        
        logger.info(f"已保存 {len(saved_files)} 个文件到: {output_path}")
        
        return saved_files
    
    def _generate_summary_markdown(self, result: ExecutionResult) -> str:
        """生成总结Markdown"""
        lines = [
            "# 执行总结报告",
            "",
            f"**执行ID**: {result.execution_id}",
            f"**状态**: {'成功' if result.success else '失败'}",
            f"**耗时**: {result.total_duration_seconds:.2f}秒",
            f"**创建时间**: {result.created_at.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## 用户需求",
            "",
            result.user_requirement,
            "",
            "## 生成的文件",
            ""
        ]
        
        for i, file_info in enumerate(result.generated_files, 1):
            filename = file_info.get("filename", "unknown")
            lines.append(f"{i}. **{filename}**")
            lines.append(f"   - 描述: {file_info.get('description', '无描述')}")
            lines.append(f"   - 代码行数: {file_info.get('lines_of_code', '未知')}")
            lines.append("")
        
        if result.quality_scores:
            lines.append("## 质量评分")
            lines.append("")
            for name, score in result.quality_scores.items():
                lines.append(f"- **{name.replace('_', ' ').title()}**: {score:.2%}")
            lines.append("")
        
        if result.reflection_summary:
            lines.append("## 反思总结")
            lines.append("")
            lines.append(result.reflection_summary)
            lines.append("")
        
        if result.improvements_suggested:
            lines.append("## 改进建议")
            lines.append("")
            for i, suggestion in enumerate(result.improvements_suggested, 1):
                lines.append(f"{i}. {suggestion}")
            lines.append("")
        
        if result.error:
            lines.append("## 错误信息")
            lines.append("")
            lines.append(f"```\n{result.error}\n```")
            lines.append("")
        
        lines.append("---")
        lines.append(f"*由自进化AI代码工坊生成*")
        
        return "\n".join(lines)
    
    def get_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        return {
            "agents": {
                name: {
                    "role": reg.role,
                    "capabilities": reg.capabilities,
                    "status": reg.status.value,
                    "stats": reg.agent.get_execution_stats() if hasattr(reg.agent, 'get_execution_stats') else {}
                }
                for name, reg in self._agents.items()
            },
            "knowledge_base": self.knowledge_base.get_stats(),
            "reflection_engine": self.reflection_engine.get_stats(),
            "execution_history": {
                "total": len(self._execution_history),
                "success_rate": sum(1 for r in self._execution_history if r.success) / len(self._execution_history) if self._execution_history else 0
            }
        }
    
    def get_execution_history(self, limit: int = 10) -> List[ExecutionResult]:
        """获取执行历史"""
        return self._execution_history[-limit:]
