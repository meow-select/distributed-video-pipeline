"""Worker pool: threads leasing tasks from the shared store.

Each worker advertises capabilities (``cpu`` / ``gpu``). The pool runs
until the store is drained — nothing leased and nothing queued — which
includes waiting out retry backoffs instead of exiting early.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from .executor import Executor
from .store import TaskStore


@dataclass
class WorkerStats:
    worker_id: str
    completed: int = 0
    failed: int = 0
    busy_s: float = 0.0


@dataclass
class PoolResult:
    workers: list[WorkerStats] = field(default_factory=list)
    wall_s: float = 0.0

    @property
    def completed(self) -> int:
        return sum(w.completed for w in self.workers)

    @property
    def failed_attempts(self) -> int:
        return sum(w.failed for w in self.workers)


class WorkerPool:
    def __init__(self, store: TaskStore, executor: Executor,
                 worker_capabilities: list[set[str]] | None = None,
                 lease_s: float = 30.0, base_backoff_s: float = 0.05,
                 poll_s: float = 0.01) -> None:
        self.store = store
        self.executor = executor
        self.worker_capabilities = worker_capabilities or [
            {"cpu", "gpu"}, {"cpu", "gpu"}, {"cpu"}, {"cpu"},
        ]
        self.lease_s = lease_s
        self.base_backoff_s = base_backoff_s
        self.poll_s = poll_s

    def run_until_drained(self, timeout_s: float = 60.0) -> PoolResult:
        stats = [WorkerStats(worker_id=f"worker-{i}")
                 for i in range(len(self.worker_capabilities))]
        deadline = time.monotonic() + timeout_s
        threads = [
            threading.Thread(target=self._loop, args=(s, caps, deadline),
                             name=s.worker_id, daemon=True)
            for s, caps in zip(stats, self.worker_capabilities)
        ]
        started = time.monotonic()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return PoolResult(workers=stats, wall_s=time.monotonic() - started)

    def _loop(self, stats: WorkerStats, capabilities: set[str],
              deadline: float) -> None:
        while time.monotonic() < deadline:
            task = self.store.claim(stats.worker_id, capabilities,
                                    lease_s=self.lease_s)
            if task is None:
                if self.store.is_drained():
                    return
                # Work exists but is leased by others or backing off.
                time.sleep(self.poll_s)
                continue
            started = time.monotonic()
            try:
                result = self.executor.run(task)
            except Exception as exc:  # retryable failure -> backoff/DLQ
                stats.failed += 1
                self.store.fail(task.task_id, stats.worker_id, str(exc),
                                base_backoff_s=self.base_backoff_s)
            else:
                if self.store.complete(task.task_id, stats.worker_id, result):
                    stats.completed += 1
            finally:
                stats.busy_s += time.monotonic() - started
