# core/logging/tracing.py
import logging
from contextlib import contextmanager
from typing import Optional

def _update_filter_fields(logger: logging.Logger, *, session_id: Optional[str], task: Optional[str]) -> None:
    for h in logger.handlers:
        for f in getattr(h, "filters", []):
            # Our ContextFilter stores ctx with fields session_id/task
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
