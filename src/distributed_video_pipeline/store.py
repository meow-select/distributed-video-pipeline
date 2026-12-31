"""SQLite-backed task store: the coordination point workers share.

In production this role is played by Postgres/Redis; SQLite keeps the
same semantics demonstrable with zero dependencies:

- **Leases**: claiming a task grants a time-boxed lease. A worker that
  crashes mid-transcode never acks, the lease expires, and the task is
  reclaimed for another worker (at-least-once execution).
- **Idempotent submit**: task ids are content-addressed, so resubmitting
  the same video inserts nothing new.
- **Retry + DLQ**: failures requeue with exponential backoff until
  ``max_attempts``, then land in the dead-letter state for inspection.
- **Dependency gating**: a task is claimable only when every dependency
  has succeeded; if a dependency dies, dependents are cancelled rather
  than waiting forever.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time

from .models import Stage, Task, TaskStatus, backoff_delay

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    capability TEXT NOT NULL,
    params TEXT NOT NULL,
    depends_on TEXT NOT NULL,
    priority INTEGER NOT NULL,
    max_attempts INTEGER NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    leased_by TEXT,
    lease_expires_at REAL,
    available_at REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    result TEXT,
    last_error TEXT
);
CREATE INDEX IF NOT EXISTS idx_tasks_claim
    ON tasks (status, capability, priority DESC, created_at);
CREATE INDEX IF NOT EXISTS idx_tasks_job ON tasks (job_id);
"""


class TaskStore:
    def __init__(self, path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # -- submission -----------------------------------------------------
    def submit(self, tasks: list[Task]) -> tuple[int, int]:
        """Insert tasks, ignoring ones already present.

        Returns ``(inserted, deduplicated)``.
        """
        inserted = 0
        with self._lock:
            for task in tasks:
                cur = self._conn.execute(
                    """INSERT OR IGNORE INTO tasks
                       (task_id, job_id, stage, capability, params, depends_on,
                        priority, max_attempts, status, attempts, available_at,
                        created_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (task.task_id, task.job_id, task.stage.value, task.capability,
                     json.dumps(task.params), json.dumps(list(task.depends_on)),
                     task.priority, task.max_attempts, TaskStatus.QUEUED.value,
                     0, task.available_at, task.created_at),
                )
                inserted += cur.rowcount
            self._conn.commit()
        return inserted, len(tasks) - inserted

    # -- leasing ---------------------------------------------------------
    def claim(self, worker_id: str, capabilities: set[str],
              lease_s: float = 30.0, now: float | None = None) -> Task | None:
        """Atomically lease the highest-priority runnable task.

        Runnable = queued, backoff elapsed, capability matches, and all
        dependencies succeeded. Expired leases are reclaimed first.
        """
        now = time.time() if now is None else now
        with self._lock:
            self._reclaim_expired(now)
            rows = self._conn.execute(
                """SELECT * FROM tasks
                   WHERE status = ? AND available_at <= ?
                   ORDER BY priority DESC, created_at ASC""",
                (TaskStatus.QUEUED.value, now),
            ).fetchall()
            for row in rows:
                if row["capability"] not in capabilities:
                    continue
                if not self._dependencies_succeeded(row):
                    continue
                self._conn.execute(
                    """UPDATE tasks SET status = ?, leased_by = ?,
                       lease_expires_at = ?, started_at = ?,
                       attempts = attempts + 1
                       WHERE task_id = ?""",
                    (TaskStatus.LEASED.value, worker_id, now + lease_s, now,
                     row["task_id"]),
                )
                self._conn.commit()
                return self._get_locked(row["task_id"])
            return None

    def heartbeat(self, task_id: str, worker_id: str,
                  lease_s: float = 30.0, now: float | None = None) -> bool:
        """Extend a lease; False if the lease was lost to someone else."""
        now = time.time() if now is None else now
        with self._lock:
            cur = self._conn.execute(
                """UPDATE tasks SET lease_expires_at = ?
                   WHERE task_id = ? AND leased_by = ? AND status = ?""",
                (now + lease_s, task_id, worker_id, TaskStatus.LEASED.value),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def complete(self, task_id: str, worker_id: str, result: dict,
                 now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            cur = self._conn.execute(
                """UPDATE tasks SET status = ?, result = ?, finished_at = ?,
                   leased_by = NULL, lease_expires_at = NULL
                   WHERE task_id = ? AND leased_by = ? AND status = ?""",
                (TaskStatus.SUCCEEDED.value, json.dumps(result), now,
                 task_id, worker_id, TaskStatus.LEASED.value),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def fail(self, task_id: str, worker_id: str, error: str,
             base_backoff_s: float = 1.0, now: float | None = None) -> TaskStatus:
        """Record a failure: requeue with backoff, or dead-letter.

        Dead-lettering cascades: queued dependents of a dead task are
        cancelled, since they can never become runnable.
        """
        now = time.time() if now is None else now
        with self._lock:
            task = self._get_locked(task_id)
            if task is None or task.leased_by != worker_id:
                return TaskStatus.CANCELLED
            if task.attempts >= task.max_attempts:
                self._conn.execute(
                    """UPDATE tasks SET status = ?, last_error = ?,
                       finished_at = ?, leased_by = NULL,
                       lease_expires_at = NULL WHERE task_id = ?""",
                    (TaskStatus.DEAD.value, error, now, task_id),
                )
                self._conn.commit()
                self._cancel_dependents(task_id)
                return TaskStatus.DEAD
            delay = backoff_delay(task.attempts, base_s=base_backoff_s, seed=task_id)
            self._conn.execute(
                """UPDATE tasks SET status = ?, last_error = ?,
                   available_at = ?, leased_by = NULL,
                   lease_expires_at = NULL WHERE task_id = ?""",
                (TaskStatus.QUEUED.value, error, now + delay, task_id),
            )
            self._conn.commit()
            return TaskStatus.QUEUED

    # -- queries ---------------------------------------------------------
    def get(self, task_id: str) -> Task | None:
        with self._lock:
            return self._get_locked(task_id)

    def tasks_for_job(self, job_id: str) -> list[Task]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM tasks WHERE job_id = ? ORDER BY created_at, task_id",
                (job_id,),
            ).fetchall()
            return [self._row_to_task(r) for r in rows]

    def dead_letters(self) -> list[Task]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM tasks WHERE status = ? ORDER BY finished_at",
                (TaskStatus.DEAD.value,),
            ).fetchall()
            return [self._row_to_task(r) for r in rows]

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM tasks GROUP BY status"
            ).fetchall()
            result = {status.value: 0 for status in TaskStatus}
            result.update({r["status"]: r["n"] for r in rows})
            return result

    def all_tasks(self) -> list[Task]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM tasks ORDER BY created_at, task_id"
            ).fetchall()
            return [self._row_to_task(r) for r in rows]

    def is_drained(self, now: float | None = None) -> bool:
        """True when nothing is leased and nothing queued can still run
        (queued tasks blocked only by a future backoff still count as
        pending, so callers can sleep until ``next_available_at``)."""
        counts = self.counts()
        return counts[TaskStatus.LEASED.value] == 0 and counts[TaskStatus.QUEUED.value] == 0

    def next_available_at(self) -> float | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT MIN(available_at) AS t FROM tasks WHERE status = ?",
                (TaskStatus.QUEUED.value,),
            ).fetchone()
            return row["t"] if row and row["t"] is not None else None

    # -- internals -------------------------------------------------------
    def _reclaim_expired(self, now: float) -> int:
        cur = self._conn.execute(
            """UPDATE tasks SET status = ?, leased_by = NULL,
               lease_expires_at = NULL, available_at = ?
               WHERE status = ? AND lease_expires_at < ?""",
            (TaskStatus.QUEUED.value, now, TaskStatus.LEASED.value, now),
        )
        self._conn.commit()
        return cur.rowcount

    def _dependencies_succeeded(self, row: sqlite3.Row) -> bool:
        deps = json.loads(row["depends_on"])
        if not deps:
            return True
        placeholders = ",".join("?" * len(deps))
        done = self._conn.execute(
            f"""SELECT COUNT(*) AS n FROM tasks
                WHERE task_id IN ({placeholders}) AND status = ?""",
            (*deps, TaskStatus.SUCCEEDED.value),
        ).fetchone()["n"]
        return done == len(deps)

    def _cancel_dependents(self, dead_task_id: str) -> None:
        # Breadth-first over queued tasks that (transitively) need the
        # dead one. Small graphs; clarity over cleverness.
        frontier = {dead_task_id}
        while frontier:
            rows = self._conn.execute(
                "SELECT task_id, depends_on FROM tasks WHERE status = ?",
                (TaskStatus.QUEUED.value,),
            ).fetchall()
            newly = [r["task_id"] for r in rows
                     if frontier.intersection(json.loads(r["depends_on"]))]
            if not newly:
                return
            for task_id in newly:
                self._conn.execute(
                    "UPDATE tasks SET status = ? WHERE task_id = ?",
                    (TaskStatus.CANCELLED.value, task_id),
                )
            self._conn.commit()
            frontier = set(newly)

    def _get_locked(self, task_id: str) -> Task | None:
        row = self._conn.execute(
            "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        return self._row_to_task(row) if row else None

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> Task:
        return Task(
            task_id=row["task_id"],
            job_id=row["job_id"],
            stage=Stage(row["stage"]),
            params=json.loads(row["params"]),
            depends_on=tuple(json.loads(row["depends_on"])),
            priority=row["priority"],
            max_attempts=row["max_attempts"],
            status=TaskStatus(row["status"]),
            attempts=row["attempts"],
            leased_by=row["leased_by"],
            lease_expires_at=row["lease_expires_at"],
            available_at=row["available_at"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            result=json.loads(row["result"]) if row["result"] else None,
            last_error=row["last_error"],
        )
