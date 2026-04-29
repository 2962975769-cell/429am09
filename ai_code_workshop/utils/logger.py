"""日志模块"""

import sys
from pathlib import Path
from typing import Optional
from datetime import datetime

from loguru import logger


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    rotation: str = "10 MB",
    retention: str = "7 days",
    format_string: Optional[str] = None
) -> None:
    """
    配置日志系统
    
    Args:
        log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: 日志文件路径
        rotation: 日志轮转策略
        retention: 日志保留策略
        format_string: 自定义日志格式
    """
    if format_string is None:
        format_string = (
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        )
    
    logger.remove()
    
    logger.add(
        sys.stderr,
        level=log_level,
        format=format_string,
        colorize=True,
        backtrace=True,
        diagnose=True
    )
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            log_file,
            level=log_level,
            format=format_string,
            rotation=rotation,
            retention=retention,
            encoding="utf-8",
            backtrace=True,
            diagnose=True
        )
    
    logger.info(f"日志系统已初始化，日志级别: {log_level}")


def get_logger(name: str = None):
    """
    获取日志器
    
    Args:
        name: 日志器名称（通常使用 __name__）
    
    Returns:
        配置好的 logger 实例
    """
    return logger.bind(name=name) if name else logger
