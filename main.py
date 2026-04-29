"""自进化AI代码工坊 - 主程序入口"""

import asyncio
import os
import sys
from pathlib import Path
from typing import Optional

from loguru import logger


def setup_environment():
    """设置环境"""
    project_root = Path(__file__).parent
    sys.path.insert(0, str(project_root))
    
    data_dir = project_root / "data" / "knowledge"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    from ai_code_workshop.utils.logger import setup_logging
    from ai_code_workshop.utils.config import get_config
    
    config = get_config()
    
    setup_logging(
        log_level=config.log_level,
        log_file=str(project_root / "logs" / "workshop.log")
    )
    
    return config


async def interactive_mode():
    """交互模式"""
    print("\n" + "=" * 60)
    print("       自进化AI代码工坊 (Self-Evolving AI Code Workshop)")
    print("=" * 60)
    print("\n基于多智能体协作的智能编程系统，具备持续学习能力。")
    print("\n系统特点：")
    print("  - 🤖 多智能体协作（研究员、架构师、开发者、审查员）")
    print("  - 📚 自动知识检索与应用")
    print("  - 🔄 反思-进化机制（每次任务后自动学习优化）")
    print("  - 💡 持续改进（知识库和优化原则自动更新）")
    print("\n" + "=" * 60)
    
    try:
        from ai_code_workshop.core.orchestrator import Orchestrator
        
        print("\n[系统] 初始化中...")
        orchestrator = Orchestrator()
        
        status = orchestrator.get_status()
        print(f"[系统] 已注册 {len(status['agents'])} 个智能体")
        print(f"[系统] 知识库: {status['knowledge_base'].get('total_knowledge', 0)} 条记录")
        
        while True:
            print("\n" + "-" * 60)
            user_input = input("\n请描述您的编程需求（输入 'quit' 退出，'status' 查看状态）：\n> ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n[系统] 感谢使用，再见！")
                break
            
            if user_input.lower() == 'status':
                status = orchestrator.get_status()
                print("\n[系统状态]")
                print(f"  智能体: {list(status['agents'].keys())}")
                print(f"  知识库: {status['knowledge_base'].get('total_knowledge', 0)} 条知识")
                print(f"  经验记录: {status['knowledge_base'].get('total_experiences', 0)} 条")
                print(f"  执行历史: {status['execution_history'].get('total', 0)} 次任务")
                continue
            
            print(f"\n[系统] 开始处理需求: {user_input[:80]}...")
            
            try:
                result = await orchestrator.execute(
                    user_requirement=user_input,
                    enable_reflection=True
                )
                
                print("\n" + "=" * 60)
                print("[执行结果]")
                print("=" * 60)
                print(f"\n状态: {'✅ 成功' if result.success else '❌ 失败'}")
                print(f"耗时: {result.total_duration_seconds:.2f}秒")
                
                if result.success:
                    if result.generated_files:
                        print(f"\n生成文件 ({len(result.generated_files)} 个):")
                        for i, f in enumerate(result.generated_files, 1):
                            print(f"  {i}. {f.get('filename', 'unknown')} ({f.get('lines_of_code', '?')} 行)")
                    
                    if result.quality_scores:
                        print(f"\n质量评分:")
                        for name, score in result.quality_scores.items():
                            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
                            print(f"  {name.replace('_', ' ').title():15s} [{bar}] {score:.0%}")
                    
                    if result.reflection_summary:
                        print(f"\n反思总结:")
                        print(f"  {result.reflection_summary[:300]}...")
                    
                    save_choice = input(f"\n是否保存输出文件？(y/n): ").strip().lower()
                    if save_choice == 'y':
                        output_dir = input(f"输出目录 (默认: ./output): ").strip() or "./output"
                        saved_files = await orchestrator.save_output_to_files(result, output_dir)
                        print(f"\n已保存 {len(saved_files)} 个文件到: {output_dir}")
                
                else:
                    print(f"\n错误: {result.error}")
                
            except Exception as e:
                logger.error(f"执行出错: {e}")
                print(f"\n❌ 执行出错: {e}")
                
    except KeyboardInterrupt:
        print("\n\n[系统] 用户中断，退出程序。")
    except Exception as e:
        logger.error(f"系统错误: {e}")
        print(f"\n❌ 系统错误: {e}")


async def batch_mode(requirement: str, output_dir: Optional[str] = None):
    """批处理模式"""
    from ai_code_workshop.core.orchestrator import Orchestrator
    
    logger.info(f"批处理模式: {requirement[:100]}...")
    
    orchestrator = Orchestrator()
    
    result = await orchestrator.execute(
        user_requirement=requirement,
        enable_reflection=True
    )
    
    if output_dir and result.success:
        await orchestrator.save_output_to_files(result, output_dir)
    
    return result


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="自进化AI代码工坊 - 基于多智能体协作的智能编程系统"
    )
    parser.add_argument(
        "-r", "--requirement",
        type=str,
        help="编程需求描述（批处理模式）"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        help="输出目录（批处理模式）"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="配置文件路径"
    )
    
    args = parser.parse_args()
    
    setup_environment()
    
    if args.requirement:
        asyncio.run(batch_mode(args.requirement, args.output))
    else:
        asyncio.run(interactive_mode())


if __name__ == "__main__":
    main()
