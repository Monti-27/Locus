from __future__ import annotations

from collections import Counter
from pathlib import Path, PurePosixPath

from . import git, metrics, text
from .tasks import Task

GENERIC_NAMES = {
    "mod.rs", "lib.rs", "main.rs", "utils.rs", "util.rs", "helpers.rs", "types.rs", "common.rs",
    "__init__.py", "utils.py", "util.py", "helpers.py", "common.py", "index.ts", "index.js",
}
MIN_STEM_WORD = 4
FOUND_WITHIN = 10


def first_rank(row: dict) -> int | None:
    ranks = [rank for rank in row["gold_ranks"] if rank is not None]
    return min(ranks) if ranks else None


def found(row: dict) -> float:
    rank = first_rank(row)
    return float(rank is not None and rank <= FOUND_WITHIN)


def report_words(task: Task) -> str:
    words = len(task.question.split())
    if words < 100:
        return "under 100 words"
    if words < 300:
        return "100 to 299 words"
    return "300 words or more"


def name_overlap(task: Task) -> str:
    said = set(text.tokens(task.question))
    for path in task.gold_files:
        stem_words = {word for word in text.tokens(PurePosixPath(path).stem) if len(word) >= MIN_STEM_WORD}
        if stem_words & said:
            return "report uses a word from a fixed file's name"
    return "report shares no word with any fixed file's name"


def generic_names(task: Task) -> str:
    names = {PurePosixPath(path).name for path in task.gold_files}
    if names <= GENERIC_NAMES:
        return "every fixed file has a generic name (mod.rs, lib.rs, ...)"
    return "at least one fixed file has a specific name"


def largest_fix_file(task: Task, sizes: dict[str, int]) -> str:
    largest = max(sizes.get(path, 0) for path in task.gold_files)
    if largest < 10_000:
        return "largest fixed file under 10 KB"
    if largest < 50_000:
        return "largest fixed file 10 to 50 KB"
    return "largest fixed file over 50 KB"


def print_report(slug: str, tasks: list[Task], results: dict[str, dict], system: str, clone: Path) -> None:
    rows = results[system]
    sizes = {task.id: {blob.path: blob.size for blob in git.tree(clone, task.base_commit)} for task in tasks}

    groupings = {
        "Fix size": lambda task: "one file" if len(task.gold_files) == 1 else "several files",
        "File names": generic_names,
        "Report and file name": name_overlap,
        "Report length": report_words,
        "Code in report": lambda task: "has a code block" if "```" in task.body else "no code block",
        "File size": lambda task: largest_fix_file(task, sizes[task.id]),
        "Year fixed": lambda task: task.fixed_at[:4],
    }

    print(f"\n## {slug}: where `{system}` finds the fix, {len(tasks)} tasks\n")
    places = Counter()
    for task in tasks:
        rank = first_rank(rows[task.id])
        if rank is None:
            places["not in the top 100"] += 1
        elif rank == 1:
            places["rank 1"] += 1
        elif rank <= 5:
            places["rank 2 to 5"] += 1
        elif rank <= 10:
            places["rank 6 to 10"] += 1
        else:
            places["rank 11 to 100"] += 1
    print("| First fixed file found at | Tasks | Share |")
    print("|---|---|---|")
    for place in ["rank 1", "rank 2 to 5", "rank 6 to 10", "rank 11 to 100", "not in the top 100"]:
        print(f"| {place} | {places[place]} | {places[place] / len(tasks):.1%} |")

    print(f"\n### Hit@{FOUND_WITHIN} by kind of task\n")
    print(f"| Grouping | Kind | Tasks | Hit@{FOUND_WITHIN} |")
    print("|---|---|---|---|")
    for grouping, classify in groupings.items():
        buckets: dict[str, list[float]] = {}
        for task in tasks:
            buckets.setdefault(classify(task), []).append(found(rows[task.id]))
        for kind in sorted(buckets):
            values = buckets[kind]
            low, high = metrics.interval(values)
            print(f"| {grouping} | {kind} | {len(values)} | {metrics.mean(values):.3f} [{low:.3f}, {high:.3f}] |")

    missed_by_all = [task for task in tasks if not any(found(results[name][task.id]) for name in results)]
    print(f"\n### Missed by every system ({', '.join(sorted(results))})\n")
    print(f"{len(missed_by_all)} of {len(tasks)} tasks ({len(missed_by_all) / len(tasks):.1%}). The most recent:\n")
    for task in missed_by_all[-8:]:
        print(f"- #{task.issue} {task.title.strip()[:90]} -> {', '.join(task.gold_files)}")
