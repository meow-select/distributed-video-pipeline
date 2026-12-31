"""Core data model: jobs, tasks, and the task state machine.

A *job* is one uploaded video. The planner expands it into a DAG of
*tasks* (probe -> transcode segments -> merge -> thumbnail/subtitles ->
package). Workers lease tasks from the store; a task only becomes
claimable once every dependency has succeeded.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum


class TaskStatus(str, Enum):
    QUEUED = "queued"      # waiting for dependencies / a worker
    LEASED = "leased"      # claimed by a worker, lease not yet expired
    SUCCEEDED = "succeeded"
    DEAD = "dead"          # exhausted retries -> dead-letter queue
    CANCELLED = "cancelled"


class Stage(str, Enum):
    PROBE = "probe"
    TRANSCODE = "transcode"
    MERGE = "merge"
    THUMBNAIL = "thumbnail"
    SUBTITLES = "subtitles"
    PACKAGE = "package"


# Which worker capability each stage needs. GPU workers are scarce, so
# only transcoding asks for one; everything else runs anywhere.
STAGE_CAPABILITY = {
    Stage.PROBE: "cpu",
    Stage.TRANSCODE: "gpu",
    Stage.MERGE: "cpu",
    Stage.THUMBNAIL: "cpu",
    Stage.SUBTITLES: "cpu",
    Stage.PACKAGE: "cpu",
}


@dataclass
class VideoSpec:
    """What the caller submits. ``content_hash`` is the caller's digest
    of the source file; it anchors every idempotency key."""

    video_id: str
    content_hash: str
    duration_s: float
    width: int
    height: int
    priority: int = 0  # higher runs first
    renditions: tuple[int, ...] = (360, 720, 1080)  # target heights
    segment_s: float = 30.0  # transcode segment length for parallelism

    def __post_init__(self) -> None:
        if self.duration_s <= 0:
            raise ValueError("duration_s must be positive")
        if not self.content_hash:
            raise ValueError("content_hash is required for idempotency")
        if self.segment_s <= 0:
            raise ValueError("segment_s must be positive")
        # Never upscale: drop renditions taller than the source, but
        # always keep at least the smallest one.
        keep = tuple(r for r in sorted(set(self.renditions)) if r <= self.height)
        self.renditions = keep or (min(self.renditions),)


@dataclass
class Task:
    task_id: str
    job_id: str
    stage: Stage
    params: dict = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    priority: int = 0
    max_attempts: int = 3
    status: TaskStatus = TaskStatus.QUEUED
    attempts: int = 0
    leased_by: str | None = None
    lease_expires_at: float | None = None
    available_at: float = 0.0  # retry backoff gate
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict | None = None
    last_error: str | None = None

    @property
    def capability(self) -> str:
        return STAGE_CAPABILITY[self.stage]

    @property
    def idempotency_key(self) -> str:
        return self.task_id  # task ids are content-addressed, see planner


def content_addressed_id(*parts: object) -> str:
    """Deterministic id from content + parameters.

    Submitting the same video with the same rendition plan twice yields
    the same task ids, so the store can dedupe instead of re-encoding.
    """
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


def backoff_delay(attempt: int, base_s: float = 1.0, cap_s: float = 60.0,
                  seed: str = "") -> float:
    """Exponential backoff with deterministic jitter.

    Jitter is derived from the task id so retries of different tasks
    spread out, while tests stay reproducible (no RNG state).
    """
    if attempt < 1:
        raise ValueError("attempt is 1-based")
    delay = min(cap_s, base_s * (2 ** (attempt - 1)))
    jitter_unit = int(hashlib.sha256(f"{seed}:{attempt}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return delay * (0.5 + 0.5 * jitter_unit)  # 50-100% of the nominal delay
