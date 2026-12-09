import asyncio
from typing import Callable, TypeVar

from src.core.exceptions import ProcessingTimeoutError, ServerBusyError
from src.core.logger import get_logger

logger = get_logger("concurrency")
T = TypeVar("T")


class BoundedRunner:
    """Runs blocking functions in threads with:
    - at most `max_jobs` running at once (protects GPU/CPU memory),
    - fail-fast 503 if no slot frees up within `queue_wait_s`,
    - a 504 if the job exceeds `timeout_s`.

    A Python thread can't be killed, so after a timeout the job keeps running. The slot is
    only released when the thread really finishes, so a timed-out job can't cause overload.
    """

    def __init__(self, max_jobs: int, queue_wait_s: float, timeout_s: float):
        self._sem = asyncio.Semaphore(max_jobs)
        self.queue_wait_s = queue_wait_s
        self.timeout_s = timeout_s

    async def run(self, fn: Callable[..., T], *args) -> T:
        try:
            await asyncio.wait_for(self._sem.acquire(), self.queue_wait_s)
        except asyncio.TimeoutError:
            raise ServerBusyError("Server busy, retry shortly") from None

        task = asyncio.ensure_future(asyncio.to_thread(fn, *args))

        def _done(t: "asyncio.Future") -> None:
            self._sem.release()
            if not t.cancelled():
                t.exception()  # mark retrieved; avoids "exception was never retrieved" noise

        task.add_done_callback(_done)
        try:
            # shield: a timeout must not cancel the task, or the slot would free too early
            return await asyncio.wait_for(asyncio.shield(task), self.timeout_s)
        except asyncio.TimeoutError:
            logger.warning("Job exceeded %.1fs timeout; thread continues in background", self.timeout_s)
            raise ProcessingTimeoutError("Processing timed out") from None
