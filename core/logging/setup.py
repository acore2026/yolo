# core/logging/setup.py
"""
统一的日志配置系统
Unified logging configuration system
"""
from __future__ import annotations
import logging
import sys
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from logging.handlers import RotatingFileHandler

# loguru风格日志格式 - 简洁易读
_CONSOLE_FORMAT = "{time} | {level:<8s} | {component:<10s} | {message}"
_FILE_FORMAT = "{time} | {level:<8s} | {component:<10s} | {message}"

# 简化的格式（用于没有context的情况）
_SIMPLE_CONSOLE_FORMAT = "{time} | {level:<8s} | {name:<10s} | {message}"
_SIMPLE_FILE_FORMAT = "{time} | {level:<8s} | {name:<10s} | {message}"

# 需要静默的第三方库（太吵闹）
_NOISY_LOGGERS = [
    "aioice",
    "aioice.ice", 
    "aioice.stun",
    "aioice.turn",
    "aiortc",
    "aiortc.rtcpeerconnection",
    "aiortc.rtcsctptransport",
]


@dataclass
class LogContext:
    component: str
    session_id: str = "-"
    task: str = "-"


class ContextFormatter(logging.Formatter):
    """支持上下文的格式化器 - loguru风格颜色"""
    
    def __init__(self, fmt: str, use_color: bool = False):
        super().__init__()
        self.fmt = fmt
        self.use_color = use_color
        
        # loguru风格颜色代码（ANSI）
        self.level_colors = {
            'DEBUG':    '\033[36m',      # cyan（Loguru: <cyan>）
            'INFO':     '\033[37m',      # white（Loguru: <white>）
            'WARNING':  '\033[33m',      # yellow（Loguru: <yellow>）
            'ERROR':    '\033[31m',      # red（Loguru: <red>）
            'CRITICAL': '\033[1;31m',    # bold red（Loguru: <RED>）
        }
        self.time_color = '\033[32m'       # 绿色
        self.component_color = '\033[36m'      # 青色
        self.reset = '\033[0m'
    
    def format(self, record: logging.LogRecord) -> str:
        # 获取时间戳（loguru风格：只显示时间）
        time_str = self.formatTime(record, "%H:%M:%S")
        
        # 获取级别
        level = record.levelname
        
        # 检查是否有上下文信息
        has_context = hasattr(record, 'component')
        
        if has_context:
            component = getattr(record, 'component', '-')
            message = record.getMessage()
            
            # 格式化（loguru风格）
            formatted = self.fmt.format(
                time=time_str,
                level=level,
                component=component[:10],  # 限制长度
                message=message
            )
        else:
            # 没有上下文，使用简单格式
            formatted = _SIMPLE_CONSOLE_FORMAT.format(
                time=time_str,
                level=level,
                name=record.name.split('.')[-1][:10],  # 只取最后部分
                message=record.getMessage()
            )
        
        # 添加loguru风格颜色（仅控制台，且启用时）
        if self.use_color:
            level_color = self.level_colors.get(level, '')
            
            if has_context:
                # loguru风格：时间(青) | 级别(颜色) | 组件(洋红) | 消息
                formatted = (
                    f"{self.time_color}{time_str}{self.reset} | "
                    f"{level_color}{level:<8s}{self.reset} | "
                    f"{self.component_color}{component[:10]:<10s}{self.reset} | "
                    f"{message}"
                )
            else:
                name_short = record.name.split('.')[-1][:10]
                formatted = (
                    f"{self.time_color}{time_str}{self.reset} | "
                    f"{level_color}{level:<8s}{self.reset} | "
                    f"{self.component_color}{name_short:<10s}{self.reset} | "
                    f"{record.getMessage()}"
                )
        
        # 处理异常信息
        if record.exc_info:
            formatted += "\n" + self.formatException(record.exc_info)
        
        return formatted


class ContextFilter(logging.Filter):
    """注入component/session_id/task到每个日志记录"""
    
    def __init__(self, ctx: LogContext):
        super().__init__()
        self.ctx = ctx
    
    def filter(self, record: logging.LogRecord) -> bool:
        record.component = self.ctx.component
        record.session_id = self.ctx.session_id
        record.task = self.ctx.task
        return True


# 全局logger配置状态
_logging_configured = False
_root_logger_configured = False


def configure_root_logger(
    level: int = logging.INFO,
    file_path: Optional[str] = None,
    max_file_size: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
    use_color: bool = True,
) -> None:
    """
    配置根logger，确保所有模块的logger都能输出
    
    Args:
        level: 日志级别
        file_path: 日志文件路径（None则不保存到文件）
        max_file_size: 单个日志文件最大大小（字节）
        backup_count: 备份文件数量
        use_color: 是否在控制台使用颜色
    """
    global _root_logger_configured
    
    if _root_logger_configured:
        return
    
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # 清除现有的handlers（避免重复）
    root_logger.handlers.clear()
    
    # 静默第三方库日志（太吵闹）
    for noisy_logger in _NOISY_LOGGERS:
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    
    # 控制台handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_formatter = ContextFormatter(_CONSOLE_FORMAT, use_color=use_color)
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # 文件handler（如果指定了路径）
    if file_path:
        log_path = Path(file_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = RotatingFileHandler(
            str(log_path),
            maxBytes=max_file_size,
            backupCount=backup_count,
            encoding='utf-8',
        )
        file_handler.setLevel(level)
        file_formatter = ContextFormatter(_FILE_FORMAT, use_color=False)
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)
    
    _root_logger_configured = True


def setup_logger(
    name: str,
    *,
    component: str,
    level: int = logging.INFO,
    session_id: str = "-",
    file_path: Optional[str] = None,
    max_file_size: int = 10 * 1024 * 1024,
    backup_count: int = 5,
    use_color: bool = True,
) -> logging.Logger:
    """
    创建带上下文的logger
    
    Args:
        name: logger名称
        component: 组件名称
        level: 日志级别
        session_id: 会话ID
        file_path: 日志文件路径（None则使用全局配置）
        max_file_size: 单个日志文件最大大小
        backup_count: 备份文件数量
        use_color: 是否使用颜色
    
    Returns:
        配置好的logger
    """
    global _logging_configured
    
    # 确保根logger已配置
    if not _root_logger_configured:
        configure_root_logger(
            level=level,
            file_path=file_path,
            max_file_size=max_file_size,
            backup_count=backup_count,
            use_color=use_color,
        )
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 关键：允许传播到root logger，这样所有模块的logger都能输出
    # 但是不添加handler到子logger，避免重复输出
    logger.propagate = True
    
    # 为logger添加context filter（不添加handler，避免重复输出）
    # 日志会传播到root logger，root logger的handler会处理输出
    if not hasattr(logger, '_log_context_set'):
        ctx = LogContext(component=component, session_id=session_id, task="-")
        logger._log_context = ctx
        logger._log_context_set = True
        
        # 添加filter来注入context到record
        # 这个filter会在日志传播到root logger之前注入context
        context_filter = ContextFilter(ctx)
        logger.addFilter(context_filter)
    
    _logging_configured = True
    return logger


def set_level(logger: logging.Logger, level: int) -> None:
    """设置logger级别"""
    logger.setLevel(level)
    for h in logger.handlers:
        h.setLevel(level)
    
    # 同时更新root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    for h in root_logger.handlers:
        h.setLevel(level)