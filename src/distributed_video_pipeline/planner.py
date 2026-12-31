"""Expand a video into a task DAG.

Long videos are split into fixed-length segments so transcoding fans
out across workers; each rendition then has a merge task that waits for
all of its segments. Thumbnail and subtitle extraction run in parallel
with transcoding instead of serialising behind it.
"""
from __future__ import annotations

import math

from .models import Stage, Task, VideoSpec, content_addressed_id


def segments(duration_s: float, segment_s: float) -> list[tuple[float, float]]:
    """[start, end) slices covering the whole duration exactly once."""
    if duration_s <= 0 or segment_s <= 0:
        raise ValueError("duration and segment length must be positive")
    count = math.ceil(duration_s / segment_s)
    return [
        (round(i * segment_s, 3), round(min(duration_s, (i + 1) * segment_s), 3))
        for i in range(count)
    ]


def _task(spec: VideoSpec, stage: Stage, params: dict,
          depends_on: tuple[str, ...] = ()) -> Task:
    task_id = content_addressed_id(spec.content_hash, stage.value, params)
    return Task(
        task_id=task_id,
        job_id=spec.video_id,
        stage=stage,
        params=params,
        depends_on=depends_on,
        priority=spec.priority,
    )


def plan_job(spec: VideoSpec) -> list[Task]:
    """Build the full DAG for one video. Pure function: same spec in,
    same task ids out (that is what makes resubmission idempotent)."""
    tasks: list[Task] = []

    probe = _task(spec, Stage.PROBE, {"duration_s": spec.duration_s})
    tasks.append(probe)

    merge_ids: list[str] = []
    for height in spec.renditions:
        segment_ids: list[str] = []
        for index, (start, end) in enumerate(segments(spec.duration_s, spec.segment_s)):
            task = _task(
                spec,
                Stage.TRANSCODE,
                {"height": height, "segment": index, "start_s": start, "end_s": end},
                depends_on=(probe.task_id,),
            )
            tasks.append(task)
            segment_ids.append(task.task_id)
        merge = _task(
            spec,
            Stage.MERGE,
            {"height": height, "segments": len(segment_ids)},
            depends_on=tuple(segment_ids),
        )
        tasks.append(merge)
        merge_ids.append(merge.task_id)

    thumbnail = _task(spec, Stage.THUMBNAIL, {"at_s": round(spec.duration_s / 2, 3)},
                      depends_on=(probe.task_id,))
    subtitles = _task(spec, Stage.SUBTITLES, {"language": "auto"},
                      depends_on=(probe.task_id,))
    tasks.extend([thumbnail, subtitles])

    package = _task(
        spec,
        Stage.PACKAGE,
        {"renditions": list(spec.renditions)},
        depends_on=tuple(merge_ids + [thumbnail.task_id, subtitles.task_id]),
    )
    tasks.append(package)
    return tasks


def topological_order(tasks: list[Task]) -> list[Task]:
    """Kahn's algorithm; raises on a cycle or a missing dependency."""
    by_id = {t.task_id: t for t in tasks}
    indegree = {t.task_id: 0 for t in tasks}
    children: dict[str, list[str]] = {t.task_id: [] for t in tasks}
    for task in tasks:
        for dep in task.depends_on:
            if dep not in by_id:
                raise ValueError(f"task {task.task_id} depends on unknown {dep}")
            indegree[task.task_id] += 1
            children[dep].append(task.task_id)
    ready = sorted(tid for tid, deg in indegree.items() if deg == 0)
    order: list[Task] = []
    while ready:
        tid = ready.pop(0)
        order.append(by_id[tid])
        for child in sorted(children[tid]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(order) != len(tasks):
        raise ValueError("task graph contains a cycle")
    return order
