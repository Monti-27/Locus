from __future__ import annotations

import json
import time
from pathlib import Path

from . import metrics
from .corpus import snapshot
from .retrievers import Retriever
from .tasks import Task

DEV_TASKS = 200
KEEP_TOP = 20


def split(tasks: list[Task]) -> tuple[list[Task], list[Task]]:
    ordered = sorted(tasks, key=lambda task: task.fixed_at)
    return ordered[:DEV_TASKS], ordered[DEV_TASKS:]


def select(tasks: list[Task], recent: int | None) -> list[Task]:
    _, test = split(tasks)
    return test[-recent:] if recent else test


def run(tasks: list[Task], retriever: Retriever, repo: Path, suffixes: list[str], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    finished = outcomes(out).keys() if out.exists() else set()
    pending = [task for task in tasks if task.id not in finished]
    if len(pending) < len(tasks):
        print(f"{retriever.name}: {len(tasks) - len(pending)} tasks already done, {len(pending)} to go")

    started = time.monotonic()
    with out.open("a") as lines:
        for done, task in enumerate(pending, start=1):
            snap = snapshot(repo, task.base_commit, suffixes)
            began = time.monotonic()
            ranked = retriever.rank(task, snap)
            seconds = time.monotonic() - began

            position = {path: rank for rank, path in enumerate(ranked, start=1)}
            row = {
                "task": task.id,
                "gold_ranks": [position.get(path) for path in task.gold_files],
                "top": ranked[:KEEP_TOP],
                "candidates": len(snap.files),
                "seconds": round(seconds, 4),
            }
            row.update(getattr(retriever, "stats", {}))
            lines.write(json.dumps(row) + "\n")
            lines.flush()
            if done % 100 == 0 or done == len(pending):
                print(f"{retriever.name}: {done}/{len(pending)} tasks, {time.monotonic() - started:.0f}s", flush=True)
    retriever.close()


def outcomes(path: Path) -> dict[str, dict]:
    with path.open() as lines:
        return {row["task"]: row for row in map(json.loads, lines)}


def table(rows: dict[str, dict], task_ids: list[str]) -> dict[str, tuple[float, tuple[float, float]]]:
    per_task = [
        metrics.measures(metrics.Outcome(task_id, rows[task_id]["gold_ranks"]))
        for task_id in task_ids
    ]
    summary = {}
    for name in per_task[0]:
        values = [row[name] for row in per_task]
        summary[name] = (metrics.mean(values), metrics.interval(values))
    return summary
