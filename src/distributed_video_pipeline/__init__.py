"""Distributed video pipeline: DAG planning, leased task queue,
worker pool with retry/backoff/DLQ. Dependency-free."""
from .executor import SimulatedExecutor, ffmpeg_command
from .metrics import percentile, summarise
from .models import Stage, Task, TaskStatus, VideoSpec, backoff_delay
from .planner import plan_job, segments, topological_order
from .store import TaskStore
from .worker import WorkerPool

__all__ = [
    "SimulatedExecutor", "Stage", "Task", "TaskStatus", "TaskStore",
    "VideoSpec", "WorkerPool", "backoff_delay", "ffmpeg_command",
    "percentile", "plan_job", "segments", "summarise", "topological_order",
]
__version__ = "0.1.0"
