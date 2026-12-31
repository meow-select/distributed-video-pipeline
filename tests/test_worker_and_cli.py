import hashlib

from distributed_video_pipeline import (
    SimulatedExecutor, Stage, TaskStatus, TaskStore, VideoSpec,
    WorkerPool, ffmpeg_command, percentile, plan_job, summarise,
)
from distributed_video_pipeline.cli import main


def submit_video(store, video_id="v1", duration=180, height=1080):
    spec = VideoSpec(video_id, hashlib.sha256(video_id.encode()).hexdigest(),
                     duration_s=duration, width=1920, height=height,
                     segment_s=60)
    tasks = plan_job(spec)
    store.submit(tasks)
    return tasks


def test_pool_completes_whole_dag():
    store = TaskStore()
    tasks = submit_video(store)
    result = WorkerPool(store, SimulatedExecutor()).run_until_drained()
    assert result.completed == len(tasks)
    assert store.counts()[TaskStatus.SUCCEEDED.value] == len(tasks)
    assert store.is_drained()


def test_pool_retries_transient_failure():
    store = TaskStore()
    tasks = submit_video(store)
    flaky = next(t for t in tasks if t.stage is Stage.TRANSCODE)
    executor = SimulatedExecutor(fail_first_attempts={flaky.task_id: 2})
    result = WorkerPool(store, executor).run_until_drained()
    assert result.failed_attempts == 2
    assert store.get(flaky.task_id).status is TaskStatus.SUCCEEDED
    assert store.get(flaky.task_id).attempts == 3


def test_pool_dead_letters_permanent_failure_and_cancels_dependents():
    store = TaskStore()
    submit_video(store)
    executor = SimulatedExecutor(always_fail_stages={Stage.SUBTITLES})
    WorkerPool(store, executor).run_until_drained()
    counts = store.counts()
    assert counts[TaskStatus.DEAD.value] == 1
    # Package depends on subtitles, so it is cancelled; merges still ran.
    assert counts[TaskStatus.CANCELLED.value] == 1
    assert counts[TaskStatus.QUEUED.value] == 0
    assert store.dead_letters()[0].stage is Stage.SUBTITLES


def test_multiple_videos_share_the_pool():
    store = TaskStore()
    total = 0
    for i in range(3):
        total += len(submit_video(store, video_id=f"v{i}", duration=120))
    result = WorkerPool(store, SimulatedExecutor(work_s=0.001)).run_until_drained()
    assert result.completed == total
    # Work was spread across more than one worker.
    assert sum(1 for w in result.workers if w.completed > 0) > 1


def test_metrics_percentiles_and_summary():
    assert percentile([], 95) == 0.0
    assert percentile([1, 2, 3, 4, 100], 50) == 3
    assert percentile([1, 2, 3, 4, 100], 95) == 100

    store = TaskStore()
    tasks = submit_video(store, duration=60, height=720)
    flaky = tasks[1]
    executor = SimulatedExecutor(fail_first_attempts={flaky.task_id: 1})
    WorkerPool(store, executor).run_until_drained()
    summary = summarise(store.all_tasks())
    assert summary["success_rate"] == 1.0
    assert summary["retry_attempts"] == 1
    assert summary["dead_letters"] == 0
    assert summary["stage_latency_s"]["transcode"]["count"] == 2


def test_ffmpeg_commands_per_stage():
    store = TaskStore()
    tasks = submit_video(store)
    by_stage = {t.stage: t for t in tasks}
    smallest = min((t for t in tasks if t.stage is Stage.TRANSCODE),
                   key=lambda t: t.params["height"])
    transcode = ffmpeg_command(smallest, "in.mp4", "work")
    assert transcode[0] == "ffmpeg" and "scale=-2:360" in transcode
    assert ffmpeg_command(by_stage[Stage.PROBE], "in.mp4", "work")[0] == "ffprobe"
    package = ffmpeg_command(by_stage[Stage.PACKAGE], "in.mp4", "work")
    assert "hls" in package


def test_cli_plan_and_demo(capsys):
    assert main(["plan", "--duration", "120", "--height", "720"]) == 0
    out = capsys.readouterr().out
    assert "tasks" in out and "transcode" in out
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "deduplicated" in out and "success_rate" in out
