# core/logging/tracing.py
import logging
from contextlib import contextmanager
from typing import Optional

def _update_filter_fields(logger: logging.Logger, *, session_id: Optional[str], task: Optional[str]) -> None:
    # 更新logger上的context（如果存在）
    if hasattr(logger, '_log_context'):
        ctx = logger._log_context
        if session_id is not None:
            ctx.session_id = session_id
        if task is not None:
            ctx.task = task
    
    # 也更新filter中的context（向后兼容）
    for f in logger.filters:
        ctx = getattr(f, "ctx", None)
        if ctx is None:
            continue
        if session_id is not None:
            ctx.session_id = session_id
        if task is not None:
            ctx.task = task

@contextmanager
def bind_logger(logger: logging.Logger, *, session_id: Optional[str] = None, task: Optional[str] = None):
    """
    Temporarily bind session_id/task into logger.
    Use this around hot paths to ensure all logs are correlated.
    """
    _update_filter_fields(logger, session_id=session_id, task=task)
    try:
        yield
    finally:
        # Do not reset automatically: in practice we want sticky session_id within a process.
        # If you want reset semantics, add reset parameters here.
        pass

def bind_session(logger: logging.Logger, session_id: str) -> None:
    _update_filter_fields(logger, session_id=session_id, task=None)

def bind_task(logger: logging.Logger, task: str) -> None:
    _update_filter_fields(logger, session_id=None, task=task)
