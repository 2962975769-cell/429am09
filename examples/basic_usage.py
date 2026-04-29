"""自进化AI代码工坊 - 基本使用示例"""

import asyncio
from pathlib import Path

from loguru import logger


async def example_simple_code_generation():
    """示例1: 简单代码生成"""
    from ai_code_workshop.core.orchestrator import Orchestrator
    
    print("\n" + "=" * 60)
    print("示例1: 简单代码生成")
    print("=" * 60)
    
    orchestrator = Orchestrator()
    
    requirement = """请创建一个简单的Python命令行待办事项（TODO）应用，要求：
1. 支持添加、删除、列出任务
2. 任务有优先级（高、中、低）
3. 任务有状态（待办、进行中、已完成）
4. 使用JSON文件持久化存储
5. 提供清晰的命令行界面"""
    
    print(f"\n需求: {requirement[:100]}...")
    print("\n开始执行...\n")
    
    result = await orchestrator.execute(
        user_requirement=requirement,
        enable_reflection=True
    )
    
    print(f"\n执行结果:")
    print(f"  状态: {'成功' if result.success else '失败'}")
    print(f"  耗时: {result.total_duration_seconds:.2f}秒")
    
    if result.success:
        print(f"  生成文件数: {len(result.generated_files)}")
        
        for f in result.generated_files:
            print(f"\n  文件: {f.get('filename')}")
            print(f"  描述: {f.get('description', '无')}")
            print(f"  代码行数: {f.get('lines_of_code', '?')}")
        
        if result.quality_scores:
            print(f"\n  质量评分:")
            for name, score in result.quality_scores.items():
                print(f"    {name}: {score:.0%}")
    
    return result


async def example_knowledge_retrieval():
    """示例2: 知识检索与应用"""
    from ai_code_workshop.knowledge.knowledge_base import KnowledgeBase, KnowledgeType
    
    print("\n" + "=" * 60)
    print("示例2: 知识检索与应用")
    print("=" * 60)
    
    kb = KnowledgeBase()
    
    print(f"\n添加知识到知识库...")
    
    await kb.add_knowledge(
        title="Python列表推导式最佳实践",
        content="""列表推导式是Python中创建列表的高效方式。

最佳实践：
1. 保持简洁，避免过度复杂的推导式
2. 当逻辑复杂时，使用普通for循环代替
3. 可以使用条件过滤
4. 支持嵌套推导式，但要注意可读性

示例：
# 好的做法
squares = [x**2 for x in range(10) if x % 2 == 0]

# 避免过度复杂
# 不推荐：
result = [x*y for x in range(10) if x > 5 for y in range(x) if y < 3]
""",
        knowledge_type=KnowledgeType.BEST_PRACTICE,
        tags=["python", "list_comprehension", "best_practice"],
        confidence=0.9
    )
    
    await kb.add_knowledge(
        title="Python错误处理模式",
        content="""错误处理最佳实践：

1. 使用具体的异常类型，而非裸except
2. 在try块中只包含可能抛出异常的代码
3. 使用finally块进行资源清理
4. 记录异常信息以便调试
5. 考虑使用上下文管理器

示例：
try:
    with open('file.txt', 'r') as f:
        data = f.read()
except FileNotFoundError as e:
    logger.error(f"文件不存在: {e}")
    raise
except PermissionError as e:
    logger.error(f"权限不足: {e}")
    return None
""",
        knowledge_type=KnowledgeType.LESSON_LEARNED,
        tags=["python", "error_handling", "exception"],
        confidence=0.85
    )
    
    print(f"\n检索相关知识...")
    
    results = await kb.search(
        query="Python错误处理和异常",
        k=5
    )
    
    print(f"\n找到 {len(results)} 条相关知识:")
    for i, r in enumerate(results, 1):
        print(f"\n  {i}. {r['title']}")
        print(f"     类型: {r['type']}")
        print(f"     置信度: {r['confidence']:.0%}")
        print(f"     相关度: {r['score']:.2%}")
        print(f"     内容预览: {r['content'][:100]}...")
    
    stats = kb.get_stats()
    print(f"\n知识库统计:")
    print(f"  总知识数: {stats['total_knowledge']}")
    print(f"  总经验数: {stats['total_experiences']}")
    print(f"  知识类型分布: {stats['knowledge_by_type']}")


async def example_reflection_mechanism():
    """示例3: 反思机制演示"""
    from ai_code_workshop.reflection.reflection_engine import (
        ReflectionEngine,
        ReflectionDepth
    )
    
    print("\n" + "=" * 60)
    print("示例3: 反思机制演示")
    print("=" * 60)
    
    reflection_engine = ReflectionEngine()
    
    print(f"\n执行反思分析...")
    
    task_context = {
        "description": "创建一个Python的REST API客户端",
        "task_type": "code_generation",
        "agent": "CodeGenerator"
    }
    
    execution_result = {
        "success": True,
        "output": {
            "files": ["api_client.py", "config.py"],
            "code_quality": "良好"
        },
        "error": None,
        "confidence": 0.85
    }
    
    user_feedback = """代码功能完整，但希望能增加更多的错误处理，
特别是网络请求超时的情况。另外，文档可以更详细一些。"""
    
    result = await reflection_engine.reflect(
        task_context=task_context,
        execution_result=execution_result,
        depth=ReflectionDepth.NORMAL,
        user_feedback=user_feedback
    )
    
    print(f"\n反思结果:")
    print(f"  整体评估: {result.overall_assessment}")
    print(f"  置信度: {result.confidence:.0%}")
    
    if result.success_analysis:
        print(f"\n  成功因素:")
        for item in result.success_analysis:
            print(f"    - {item}")
    
    if result.improvement_suggestions:
        print(f"\n  改进建议:")
        for item in result.improvement_suggestions:
            print(f"    - {item}")
    
    print(f"\n当前优化原则:")
    principles = reflection_engine.get_principles()
    for key, principle in principles.items():
        print(f"\n  [{key}] {principle.get('name')}")
        for p in principle.get("principles", [])[:3]:
            print(f"    - {p}")


async def example_multi_agent_collaboration():
    """示例4: 多智能体协作演示"""
    from ai_code_workshop.agents.research_agent import ResearchAgent
    from ai_code_workshop.agents.code_gen_agent import CodeGenAgent
    from ai_code_workshop.agents.review_agent import ReviewAgent
    
    print("\n" + "=" * 60)
    print("示例4: 多智能体协作演示")
    print("=" * 60)
    
    requirement = """创建一个高性能的数据处理管道，用于处理大量CSV数据。
要求：
1. 支持大文件分批处理
2. 支持并行处理
3. 提供进度报告
4. 处理异常数据
5. 输出统计摘要"""
    
    print(f"\n需求: {requirement[:100]}...")
    
    print(f"\n[1/3] 技术智能体进行调研...")
    researcher = ResearchAgent()
    
    research_task = {
        "task_type": "research",
        "query": f"Python高性能数据处理管道技术选型: {requirement}",
        "depth": "medium"
    }
    
    research_result = await researcher.execute(research_task)
    print(f"    调研完成: {research_result.get('success')}")
    
    print(f"\n[2/3] 代码生成智能体实现...")
    code_generator = CodeGenAgent()
    
    code_task = {
        "task_type": "code_generation",
        "requirement": requirement,
        "context": {"research": research_result}
    }
    
    code_result = await code_generator.execute(code_task)
    print(f"    代码生成完成: {code_result.get('success')}")
    
    print(f"\n[3/3] 审查智能体质量检查...")
    reviewer = ReviewAgent()
    
    files = code_result.get('output', {}).get('files', [])
    all_code = "\n".join([f.get('content', '') for f in files])
    
    review_task = {
        "task_type": "code_review",
        "code": all_code[:5000],
        "requirements": requirement
    }
    
    review_result = await reviewer.execute(review_task)
    print(f"    审查完成: {review_result.get('success')}")
    
    if review_result.get('success'):
        review = review_result.get('output', {}).get('review', {})
        print(f"\n审查结果:")
        print(f"  总问题数: {review.get('total_issues', 0)}")
        print(f"  代码质量评分: {review.get('scores', {}).get('code_quality', 0):.0%}")
    
    print(f"\n协作完成！")


async def main():
    """运行所有示例"""
    print("\n" + "#" * 60)
    print("#    自进化AI代码工坊 - 使用示例")
    print("#" * 60)
    
    print("\n请选择要运行的示例:")
    print("  1. 简单代码生成")
    print("  2. 知识检索与应用")
    print("  3. 反思机制演示")
    print("  4. 多智能体协作演示")
    print("  5. 运行所有示例")
    print("  0. 退出")
    
    try:
        choice = input("\n请输入选项 (0-5): ").strip()
        
        if choice == "1":
            await example_simple_code_generation()
        elif choice == "2":
            await example_knowledge_retrieval()
        elif choice == "3":
            await example_reflection_mechanism()
        elif choice == "4":
            await example_multi_agent_collaboration()
        elif choice == "5":
            await example_simple_code_generation()
            await example_knowledge_retrieval()
            await example_reflection_mechanism()
            await example_multi_agent_collaboration()
        elif choice == "0":
            print("\n退出示例程序。")
            return
        else:
            print("\n无效选项，退出。")
            return
            
    except KeyboardInterrupt:
        print("\n\n用户中断，退出。")
    except Exception as e:
        logger.error(f"示例运行出错: {e}")
        print(f"\n错误: {e}")


if __name__ == "__main__":
    asyncio.run(main())
