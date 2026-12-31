"""Pipeline metrics derived from task records."""
from __future__ import annotations

import math
from collections import defaultdict

from .models import Task, TaskStatus


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; 0.0 for an empty sample."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def summarise(tasks: list[Task]) -> dict:
    by_status: dict[str, int] = defaultdict(int)
    latencies_by_stage: dict[str, list[float]] = defaultdict(list)
    total_attempts = 0
    for task in tasks:
        by_status[task.status.value] += 1
        total_attempts += task.attempts
        if (task.status is TaskStatus.SUCCEEDED
                and task.started_at is not None and task.finished_at is not None):
            latencies_by_stage[task.stage.value].append(
                task.finished_at - task.started_at)

    finished = sum(by_status[s.value] for s in
                   (TaskStatus.SUCCEEDED, TaskStatus.DEAD, TaskStatus.CANCELLED))
    retries = total_attempts - sum(
        1 for t in tasks if t.attempts > 0)
    return {
        "tasks": len(tasks),
        "by_status": dict(by_status),
        "success_rate": (by_status[TaskStatus.SUCCEEDED.value] / finished
                         if finished else 0.0),
        "retry_attempts": retries,
        "dead_letters": by_status[TaskStatus.DEAD.value],
        "stage_latency_s": {
            stage: {"count": len(values),
                    "p50": round(percentile(values, 50), 4),
                    "p95": round(percentile(values, 95), 4)}
            for stage, values in sorted(latencies_by_stage.items())
        },
    }
