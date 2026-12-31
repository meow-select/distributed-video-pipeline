import pytest

from distributed_video_pipeline import Stage, VideoSpec, plan_job, segments
from distributed_video_pipeline.planner import topological_order


def spec(**overrides):
    base = dict(video_id="v1", content_hash="abc123", duration_s=300,
                width=1920, height=1080, segment_s=60)
    return VideoSpec(**{**base, **overrides})


def test_segments_cover_duration_exactly_once():
    parts = segments(95, 30)
    assert parts == [(0, 30), (30, 60), (60, 90), (90, 95)]
    assert sum(end - start for start, end in parts) == 95


def test_segments_rejects_bad_input():
    with pytest.raises(ValueError):
        segments(0, 30)
    with pytest.raises(ValueError):
        segments(60, 0)


def test_plan_shape_and_parallelism():
    tasks = plan_job(spec())  # 5 segments x 3 renditions
    by_stage = {}
    for task in tasks:
        by_stage.setdefault(task.stage, []).append(task)
    assert len(by_stage[Stage.PROBE]) == 1
    assert len(by_stage[Stage.TRANSCODE]) == 15
    assert len(by_stage[Stage.MERGE]) == 3
    assert len(by_stage[Stage.PACKAGE]) == 1
    # Thumbnail/subtitles depend only on probe -> parallel with transcode.
    probe_id = by_stage[Stage.PROBE][0].task_id
    assert by_stage[Stage.THUMBNAIL][0].depends_on == (probe_id,)
    # Package waits for every merge plus thumbnail and subtitles.
    package_deps = set(by_stage[Stage.PACKAGE][0].depends_on)
    assert {t.task_id for t in by_stage[Stage.MERGE]} <= package_deps
    assert len(package_deps) == 5


def test_no_upscale_renditions():
    tasks = plan_job(spec(height=480, width=854))
    heights = {t.params["height"] for t in tasks if t.stage is Stage.MERGE}
    assert heights == {360}


def test_plan_is_deterministic_and_content_addressed():
    first = [t.task_id for t in plan_job(spec())]
    second = [t.task_id for t in plan_job(spec(video_id="renamed"))]
    assert first == second  # same content + params -> same ids
    different = [t.task_id for t in plan_job(spec(content_hash="other"))]
    assert first != different


def test_topological_order_respects_dependencies():
    tasks = plan_job(spec())
    order = topological_order(tasks)
    position = {t.task_id: i for i, t in enumerate(order)}
    for task in tasks:
        for dep in task.depends_on:
            assert position[dep] < position[task.task_id]
    assert order[0].stage is Stage.PROBE
    assert order[-1].stage is Stage.PACKAGE


def test_topological_order_detects_cycle():
    tasks = plan_job(spec(duration_s=30))
    tasks[0].depends_on = (tasks[-1].task_id,)
    with pytest.raises(ValueError, match="cycle"):
        topological_order(tasks)
