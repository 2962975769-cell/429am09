"""辅助函数模块"""

import re
import json
import uuid
import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import json5
from loguru import logger


def extract_code_from_text(text: str, language: Optional[str] = None) -> List[str]:
    """
    从文本中提取代码块
    
    Args:
        text: 包含代码块的文本
        language: 可选的语言筛选（如 "python", "javascript"）
    
    Returns:
        提取的代码块列表
    """
    code_blocks = []
    
    pattern = r"```(\w+)?\n(.*?)```"
    matches = re.finditer(pattern, text, re.DOTALL)
    
    for match in matches:
        block_language = match.group(1)
        code = match.group(2).strip()
        
        if language and block_language and block_language.lower() != language.lower():
            continue
        
        code_blocks.append(code)
    
    if not code_blocks:
        lines = text.split('\n')
        if all(line.strip().startswith(('>>> ', '... ', '>>>', '...')) or not line.strip() for line in lines):
            code_blocks.append(text)
        else:
            code_blocks.append(text)
    
    return code_blocks


def parse_json_response(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    尝试从LLM响应中解析JSON
    
    Args:
        text: 可能包含JSON的文本
    
    Returns:
        (解析的字典或None, 错误信息)
    """
    json_pattern = r'\{[\s\S]*?\}'
    matches = re.findall(json_pattern, text)
    
    if not matches:
        return None, "未找到JSON格式的数据"
    
    for json_str in matches:
        try:
            result = json5.loads(json_str)
            return result, ""
        except json.JSONDecodeError:
            try:
                result = json.loads(json_str)
                return result, ""
            except json.JSONDecodeError:
                continue
        
        try:
            cleaned = _clean_invalid_json(json_str)
            result = json5.loads(cleaned)
            return result, ""
        except:
            continue
    
    return None, "无法解析JSON格式"


def _clean_invalid_json(s: str) -> str:
    """清理无效的JSON字符串"""
    s = s.strip()
    s = re.sub(r',\s*}', '}', s)
    s = re.sub(r',\s*]', ']', s)
    s = re.sub(r'//.*?(\n|$)', r'\1', s)
    s = re.sub(r'/\*.*?\*/', '', s, flags=re.DOTALL)
    return s


def safe_json_loads(s: str, default: Any = None) -> Any:
    """安全地解析JSON"""
    try:
        return json5.loads(s)
    except:
        try:
            return json.loads(s)
        except:
            return default


def generate_unique_id(prefix: str = "") -> str:
    """
    生成唯一ID
    
    Args:
        prefix: 可选的前缀
    
    Returns:
        唯一ID字符串
    """
    unique_part = uuid.uuid4().hex[:12]
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    
    if prefix:
        return f"{prefix}_{timestamp}_{unique_part}"
    return f"{timestamp}_{unique_part}"


def truncate_text(
    text: str,
    max_length: int = 4000,
    suffix: str = "...",
    from_start: bool = False
) -> str:
    """
    截断文本到指定长度
    
    Args:
        text: 原始文本
        max_length: 最大长度
        suffix: 截断后缀
        from_start: 是否从开头截断
    
    Returns:
        截断后的文本
    """
    if len(text) <= max_length:
        return text
    
    suffix_length = len(suffix)
    if max_length <= suffix_length:
        return suffix
    
    if from_start:
        return suffix + text[-(max_length - suffix_length):]
    else:
        return text[:max_length - suffix_length] + suffix


def calculate_hash(content: str, algorithm: str = "sha256") -> str:
    """
    计算内容的哈希值
    
    Args:
        content: 要计算哈希的内容
        algorithm: 哈希算法 (md5, sha1, sha256, sha512)
    
    Returns:
        哈希值十六进制字符串
    """
    hash_obj = hashlib.new(algorithm)
    hash_obj.update(content.encode('utf-8'))
    return hash_obj.hexdigest()


def format_duration(seconds: float) -> str:
    """
    格式化持续时间
    
    Args:
        seconds: 秒数
    
    Returns:
        格式化的时间字符串
    """
    if seconds < 60:
        return f"{seconds:.2f}秒"
    elif seconds < 3600:
        minutes = int(seconds / 60)
        secs = int(seconds % 60)
        return f"{minutes}分{secs}秒"
    else:
        hours = int(seconds / 3600)
        minutes = int((seconds % 3600) / 60)
        return f"{hours}小时{minutes}分"


def ensure_directory(path: Union[str, Path]) -> Path:
    """
    确保目录存在
    
    Args:
        path: 目录路径
    
    Returns:
        Path对象
    """
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def save_to_file(
    content: str,
    file_path: Union[str, Path],
    encoding: str = "utf-8",
    ensure_dir: bool = True
) -> None:
    """
    保存内容到文件
    
    Args:
        content: 文件内容
        file_path: 文件路径
        encoding: 编码格式
        ensure_dir: 是否确保目录存在
    """
    path = Path(file_path)
    
    if ensure_dir:
        path.parent.mkdir(parents=True, exist_ok=True)
    
    path.write_text(content, encoding=encoding)
    logger.debug(f"文件已保存: {path}")


def load_from_file(
    file_path: Union[str, Path],
    encoding: str = "utf-8"
) -> str:
    """
    从文件加载内容
    
    Args:
        file_path: 文件路径
        encoding: 编码格式
    
    Returns:
        文件内容
    """
    path = Path(file_path)
    return path.read_text(encoding=encoding)


def merge_dicts(
    base: Dict[str, Any],
    override: Dict[str, Any],
    deep: bool = True
) -> Dict[str, Any]:
    """
    合并两个字典
    
    Args:
        base: 基础字典
        override: 覆盖字典
        deep: 是否深度合并
    
    Returns:
        合并后的字典
    """
    if not deep:
        result = {**base, **override}
        return result
    
    result = dict(base)
    
    for key, value in override.items():
        if (
            key in result and
            isinstance(result[key], dict) and
            isinstance(value, dict)
        ):
            result[key] = merge_dicts(result[key], value, deep=True)
        else:
            result[key] = value
    
    return result


def extract_keywords(text: str, min_length: int = 3) -> List[str]:
    """
    从文本中提取关键词（简单实现）
    
    Args:
        text: 文本内容
        min_length: 最小词长
    
    Returns:
        关键词列表
    """
    words = re.findall(r'\b[a-zA-Z][a-zA-Z0-9_]+\b', text)
    
    stop_words = {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those',
        'for', 'and', 'nor', 'but', 'or', 'yet', 'so', 'in', 'on', 'at', 'to',
        'from', 'by', 'with', 'about', 'against', 'between', 'into', 'through',
        'during', 'before', 'after', 'above', 'below', 'up', 'down', 'out', 'off',
        'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there',
        'when', 'where', 'why', 'how', 'all', 'each', 'few', 'more', 'most',
        'other', 'some', 'such', 'no', 'not', 'only', 'own', 'same', 'than', 'too',
        'very', 'just', 'also', 'now', 'it', 'as', 'if', 'you', 'use', 'using',
        'used', 'get', 'getting', 'make', 'making', 'take', 'taking', 'go', 'going'
    }
    
    keywords = [
        word for word in words
        if len(word) >= min_length and word.lower() not in stop_words
    ]
    
    from collections import Counter
    word_counts = Counter(keywords)
    
    return [word for word, count in word_counts.most_common(20) if count >= 2]
