from distributed_video_pipeline import (
    Stage, TaskStore, TaskStatus, VideoSpec, backoff_delay, plan_job,
)


def make_store(duration=60, **overrides):
    store = TaskStore()
    spec = VideoSpec(video_id="v1", content_hash="hash1", duration_s=duration,
                     width=1280, height=720, segment_s=60, **overrides)
    tasks = plan_job(spec)
    store.submit(tasks)
    return store, tasks


def test_submit_is_idempotent():
    store, tasks = make_store()
    inserted, deduped = store.submit(tasks)
    assert inserted == 0
    assert deduped == len(tasks)
    assert store.counts()[TaskStatus.QUEUED.value] == len(tasks)


def test_dependency_gating_only_probe_claimable_first():
    store, _ = make_store()
    task = store.claim("w1", {"cpu", "gpu"})
    assert task.stage is Stage.PROBE
    # Everything else depends on probe: nothing more to claim.
    assert store.claim("w2", {"cpu", "gpu"}) is None


def test_capability_matching():
    store, _ = make_store()
    probe = store.claim("w1", {"cpu"})
    store.complete(probe.task_id, "w1", {"ok": True})
    # CPU-only worker must not receive GPU transcode tasks.
    claimed = set()
    while True:
        task = store.claim("w1", {"cpu"})
        if task is None:
            break
        claimed.add(task.stage)
        store.complete(task.task_id, "w1", {"ok": True})
    assert Stage.TRANSCODE not in claimed
    gpu_task = store.claim("gpu-1", {"gpu"})
    assert gpu_task.stage is Stage.TRANSCODE


def test_priority_order():
    store = TaskStore()
    low = VideoSpec("low", "h-low", 60, 1280, 720, priority=0, segment_s=60)
    high = VideoSpec("high", "h-high", 60, 1280, 720, priority=10, segment_s=60)
    store.submit(plan_job(low))
    store.submit(plan_job(high))
    first = store.claim("w1", {"cpu", "gpu"})
    assert first.job_id == "high"


def test_expired_lease_is_reclaimed():
    store, _ = make_store()
    task = store.claim("crashed-worker", {"cpu"}, lease_s=10, now=1000.0)
    assert store.claim("w2", {"cpu"}, now=1005.0) is None  # lease valid
    reclaimed = store.claim("w2", {"cpu"}, now=1011.0)     # lease expired
    assert reclaimed.task_id == task.task_id
    assert reclaimed.attempts == 2
    # The crashed worker can no longer ack the task it lost.
    assert store.complete(task.task_id, "crashed-worker", {}, now=1012.0) is False
    assert store.complete(task.task_id, "w2", {"ok": True}, now=1012.0) is True


def test_heartbeat_extends_lease():
    store, _ = make_store()
    task = store.claim("w1", {"cpu"}, lease_s=10, now=1000.0)
    assert store.heartbeat(task.task_id, "w1", lease_s=10, now=1008.0)
    assert store.claim("w2", {"cpu"}, now=1015.0) is None
    assert store.heartbeat(task.task_id, "someone-else", now=1015.0) is False


def test_failure_requeues_with_backoff_then_dead_letters():
    store, _ = make_store()
    task = store.claim("w1", {"cpu"}, now=1000.0)
    status = store.fail(task.task_id, "w1", "boom", base_backoff_s=10, now=1000.0)
    assert status is TaskStatus.QUEUED
    # Backoff gate: not claimable immediately, claimable after the delay.
    assert store.claim("w1", {"cpu"}, now=1000.1) is None
    again = store.claim("w1", {"cpu"}, now=1011.0)
    assert again.task_id == task.task_id and again.attempts == 2
    store.fail(task.task_id, "w1", "boom", base_backoff_s=0.01, now=1011.0)
    third = store.claim("w1", {"cpu"}, now=1012.0)
    status = store.fail(third.task_id, "w1", "boom", now=1012.0)
    assert status is TaskStatus.DEAD
    assert [t.task_id for t in store.dead_letters()] == [task.task_id]
    # Dependents of a dead task are cancelled, not stuck queued forever.
    counts = store.counts()
    assert counts[TaskStatus.QUEUED.value] == 0
    assert counts[TaskStatus.CANCELLED.value] > 0


def test_backoff_grows_and_is_deterministic():
    delays = [backoff_delay(attempt, base_s=1.0, seed="task-x")
              for attempt in (1, 2, 3, 4)]
    assert delays == [backoff_delay(a, base_s=1.0, seed="task-x")
                      for a in (1, 2, 3, 4)]
    # Each nominal delay doubles; jitter keeps it within 50-100%.
    for attempt, delay in enumerate(delays, start=1):
        nominal = 2 ** (attempt - 1)
        assert nominal * 0.5 <= delay <= nominal
    assert backoff_delay(20, base_s=1.0, cap_s=60.0, seed="t") <= 60.0
