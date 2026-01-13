# core/logging/setup.py
import logging
import sys
from dataclasses import dataclass
from typing import Optional

_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-5s | %(component)s | "
    "session=%(session_id)s | task=%(task)s | %(message)s"
)

@dataclass
class LogContext:
    component: str
    session_id: str = "-"
    task: str = "-"


class ContextFilter(logging.Filter):
    """Inject component/session_id/task into every log record."""
    def __init__(self, ctx: LogContext):
        super().__init__()
        self.ctx = ctx

    def filter(self, record: logging.LogRecord) -> bool:
        record.component = self.ctx.component
        record.session_id = self.ctx.session_id
        record.task = self.ctx.task
        return True


def setup_logger(
    name: str,
    *,
    component: str,
    level: int = logging.INFO,
    session_id: str = "-",
) -> logging.Logger:
    """
    Create a contextual logger bound to component + session_id.

    - component: device_a / device_b / signaling / runner ...
    - session_id: end-to-end WebRTC session correlation id
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    # Idempotent: do not re-add handlers if already configured
    if logger.handlers:
        # Ensure session_id can be updated later via tracing.bind_logger
        return logger

    ctx = LogContext(component=component, session_id=session_id, task="-")

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.addFilter(ContextFilter(ctx))

    logger.addHandler(handler)
    return logger


def set_level(logger: logging.Logger, level: int) -> None:
    logger.setLevel(level)
    for h in logger.handlers:
        h.setLevel(level)
