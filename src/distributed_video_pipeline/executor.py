"""Task executors.

``SimulatedExecutor`` stands in for ffmpeg so the pipeline runs (and is
testable) anywhere: work is a deterministic hash of the task, with
optional injected failures to exercise retry/DLQ paths.

``ffmpeg_command`` builds the real command a production worker would
run for each stage — kept as a pure function so it is unit-testable
without ffmpeg installed.
"""
from __future__ import annotations

import hashlib
import time
from typing import Protocol

from .models import Stage, Task


class Executor(Protocol):
    def run(self, task: Task) -> dict:
        """Execute one task; raise to signal a retryable failure."""
        ...


class SimulatedExecutor:
    def __init__(self, work_s: float = 0.0,
                 fail_first_attempts: dict[str, int] | None = None,
                 always_fail_stages: set[Stage] | None = None) -> None:
        self.work_s = work_s
        # task_id -> number of initial attempts that should fail
        self.fail_first_attempts = fail_first_attempts or {}
        self.always_fail_stages = always_fail_stages or set()

    def run(self, task: Task) -> dict:
        if self.work_s:
            time.sleep(self.work_s)
        if task.stage in self.always_fail_stages:
            raise RuntimeError(f"simulated permanent failure in {task.stage.value}")
        if task.attempts <= self.fail_first_attempts.get(task.task_id, 0):
            raise RuntimeError(f"simulated transient failure (attempt {task.attempts})")
        digest = hashlib.sha256(
            f"{task.task_id}:{sorted(task.params.items())}".encode()
        ).hexdigest()[:16]
        return {"stage": task.stage.value, "output_digest": digest,
                "params": task.params}


def ffmpeg_command(task: Task, source: str, workdir: str) -> list[str]:
    """The real command for a stage (dry-run; not executed here)."""
    p = task.params
    if task.stage is Stage.PROBE:
        return ["ffprobe", "-v", "quiet", "-print_format", "json",
                "-show_format", "-show_streams", source]
    if task.stage is Stage.TRANSCODE:
        out = f"{workdir}/seg-{p['height']}p-{p['segment']:04d}.mp4"
        return ["ffmpeg", "-y", "-ss", str(p["start_s"]), "-to", str(p["end_s"]),
                "-i", source, "-vf", f"scale=-2:{p['height']}",
                "-c:v", "libx264", "-preset", "medium", "-c:a", "aac", out]
    if task.stage is Stage.MERGE:
        return ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", f"{workdir}/segments-{p['height']}p.txt",
                "-c", "copy", f"{workdir}/rendition-{p['height']}p.mp4"]
    if task.stage is Stage.THUMBNAIL:
        return ["ffmpeg", "-y", "-ss", str(p["at_s"]), "-i", source,
                "-frames:v", "1", f"{workdir}/thumbnail.jpg"]
    if task.stage is Stage.SUBTITLES:
        return ["ffmpeg", "-y", "-i", source, "-map", "0:s:0",
                f"{workdir}/subtitles.vtt"]
    if task.stage is Stage.PACKAGE:
        return ["ffmpeg", "-y", "-i", f"{workdir}/rendition-720p.mp4",
                "-f", "hls", "-hls_time", "6",
                "-hls_segment_filename", f"{workdir}/hls/seg-%04d.ts",
                f"{workdir}/hls/index.m3u8"]
    raise ValueError(f"unknown stage {task.stage}")
