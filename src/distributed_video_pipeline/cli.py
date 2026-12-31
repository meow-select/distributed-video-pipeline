"""CLI: plan / demo / status against a SQLite task store."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

from .executor import SimulatedExecutor, ffmpeg_command
from .metrics import summarise
from .models import VideoSpec
from .planner import plan_job, topological_order
from .store import TaskStore
from .worker import WorkerPool


def _spec(args: argparse.Namespace) -> VideoSpec:
    digest = hashlib.sha256(args.video_id.encode()).hexdigest()
    return VideoSpec(
        video_id=args.video_id,
        content_hash=digest,
        duration_s=args.duration,
        width=args.width,
        height=args.height,
        priority=args.priority,
        segment_s=args.segment,
    )


def cmd_plan(args: argparse.Namespace) -> int:
    tasks = topological_order(plan_job(_spec(args)))
    for task in tasks:
        deps = ",".join(d[:8] for d in task.depends_on) or "-"
        print(f"{task.task_id[:8]}  {task.stage.value:<10} "
              f"cap={task.capability:<3} deps={deps:<28} {task.params}")
    print(f"\n{len(tasks)} tasks")
    if args.ffmpeg:
        print("\nexample ffmpeg commands:")
        for task in tasks[:3]:
            print(" ", " ".join(ffmpeg_command(task, "input.mp4", "work")))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    store = TaskStore(args.db)
    specs = [
        VideoSpec("demo-short", hashlib.sha256(b"short").hexdigest(),
                  duration_s=45, width=1280, height=720, segment_s=30),
        VideoSpec("demo-long", hashlib.sha256(b"long").hexdigest(),
                  duration_s=300, width=1920, height=1080, segment_s=60),
        VideoSpec("demo-vertical", hashlib.sha256(b"vertical").hexdigest(),
                  duration_s=90, width=1080, height=1920, priority=5,
                  renditions=(360, 720), segment_s=30),
    ]
    total_inserted = total_deduped = 0
    flaky: dict[str, int] = {}
    for spec in specs:
        tasks = plan_job(spec)
        inserted, deduped = store.submit(tasks)
        total_inserted += inserted
        total_deduped += deduped
        # Make one transcode segment fail its first attempt so the demo
        # shows a retry instead of only the happy path.
        segment = next(t for t in tasks if t.stage.value == "transcode")
        flaky[segment.task_id] = 1
    # Resubmitting the same video must be a no-op (idempotency).
    _, deduped_again = store.submit(plan_job(specs[0]))
    print(f"submitted {len(specs)} videos: {total_inserted} tasks inserted, "
          f"{total_deduped} deduplicated; resubmit deduplicated "
          f"{deduped_again} tasks")

    pool = WorkerPool(store, SimulatedExecutor(work_s=0.01,
                                               fail_first_attempts=flaky))
    result = pool.run_until_drained()
    print(f"workers finished in {result.wall_s:.2f}s: "
          f"{result.completed} tasks completed, "
          f"{result.failed_attempts} failed attempts (retried)")
    for worker in result.workers:
        print(f"  {worker.worker_id}: completed={worker.completed} "
              f"failed={worker.failed} busy={worker.busy_s:.2f}s")
    print(json.dumps(summarise(store.all_tasks()), indent=2))
    counts = store.counts()
    return 0 if counts["dead"] == 0 and counts["queued"] == 0 else 1


def cmd_status(args: argparse.Namespace) -> int:
    store = TaskStore(args.db)
    print(json.dumps(summarise(store.all_tasks()), indent=2))
    for task in store.dead_letters():
        print(f"DLQ {task.task_id[:8]} {task.stage.value} "
              f"job={task.job_id} error={task.last_error}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="video-pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="show the task DAG for one video")
    plan.add_argument("--video-id", default="video-1")
    plan.add_argument("--duration", type=float, default=300)
    plan.add_argument("--width", type=int, default=1920)
    plan.add_argument("--height", type=int, default=1080)
    plan.add_argument("--priority", type=int, default=0)
    plan.add_argument("--segment", type=float, default=60)
    plan.add_argument("--ffmpeg", action="store_true",
                      help="also print example ffmpeg commands")
    plan.set_defaults(func=cmd_plan)

    demo = sub.add_parser("demo", help="run 3 synthetic videos end to end")
    demo.add_argument("--db", default=":memory:")
    demo.set_defaults(func=cmd_demo)

    status = sub.add_parser("status", help="summarise a task store file")
    status.add_argument("--db", required=True)
    status.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
