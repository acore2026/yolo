# core/runtime/lifecycle.py
import asyncio
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Dict, Optional

@dataclass
class Lifecycle:
    """
    Task registry + crash visibility + graceful shutdown.

    Rules:
    - Never call asyncio.create_task directly in apps/core; always go through lifecycle.create_task
    - Every task gets a name and crash is surfaced via logger.exception with stacktrace
    """
    logger: logging.Logger
    tasks: Dict[str, asyncio.Task] = field(default_factory=dict)

    def create_task(self, coro: Awaitable, *, name: str) -> asyncio.Task:
        if name in self.tasks and not self.tasks[name].done():
            self.logger.warning(f"task already exists and running: {name}")
        task = asyncio.create_task(coro, name=name)
        self.tasks[name] = task

        def _done_callback(t: asyncio.Task):
            try:
                exc = t.exception()
            except asyncio.CancelledError:
                self.logger.info(f"task cancelled: {name}")
                return
            except Exception as e:
                self.logger.exception(f"task done callback failed: {name}", exc_info=e)
                return

            if exc is None:
                self.logger.info(f"task finished: {name}")
                return

            # Treat cancellation as normal (already handled), others as crash
            self.logger.exception(f"task crashed: {name}", exc_info=exc)

        task.add_done_callback(_done_callback)
        self.logger.debug(f"task created: {name}")
        return task

    async def shutdown(self, *, timeout_s: float = 5.0) -> None:
        """
        Cancel all running tasks and await completion.
        """
        running = [t for t in self.tasks.values() if not t.done()]
        if not running:
            self.logger.info("lifecycle shutdown: no running tasks")
            return

        self.logger.info(f"lifecycle shutdown: cancelling {len(running)} task(s)")
        for t in running:
            t.cancel()

        try:
            await asyncio.wait_for(asyncio.gather(*running, return_exceptions=True), timeout=timeout_s)
        except asyncio.TimeoutError:
            self.logger.error(f"lifecycle shutdown timeout after {timeout_s}s; some tasks still running")
