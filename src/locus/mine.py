from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path, PurePosixPath

from . import git
from .github import Search
from .tasks import Task

PR_IN_SUBJECT = re.compile(r"\(#(\d+)\)\s*$")
MAX_GOLD_FILES = 5
MIN_BODY_CHARS = 80
FIRST_YEAR = 2015


@dataclass(frozen=True)
class RepoConfig:
    name: str
    slug: str
    bug_labels: list[str]
    source_suffixes: list[str]
    not_source: list[str]

    def is_source(self, path: str) -> bool:
        padded = f"/{path}"
        return path.endswith(tuple(self.source_suffixes)) and not any(part in padded for part in self.not_source)


def closing_references(slug: str, text: str) -> list[int]:
    pattern = re.compile(
        rf"(?i)\b(?:fix(?:e[sd])?|close[sd]?|resolve[sd]?)\s*:?\s+(?:https://github\.com/{re.escape(slug)}/issues/|#)(\d+)"
    )
    return [int(number) for number in pattern.findall(text)]


def names_any(text: str, paths: list[str]) -> bool:
    lowered = text.lower()
    for path in paths:
        pure = PurePosixPath(path)
        if path.lower() in lowered or pure.name.lower() in lowered:
            return True
    return False


def mine(config: RepoConfig, clone: Path, cache: Path, read_descriptions: bool) -> tuple[list[Task], Counter]:
    search = Search(cache / config.name)
    today = date.today()
    start = date(FIRST_YEAR, 1, 1)

    labels = " ".join(f'label:"{label}"' for label in config.bug_labels)
    bugs = {
        item["number"]: item
        for item in search.issues(config.slug, f"is:issue is:closed {labels}", start, today, "closed")
    }
    pull_requests = {}
    if read_descriptions:
        pull_requests = {
            item["number"]: item
            for item in search.issues(config.slug, "is:pr is:merged", start, today, "merged")
        }

    funnel = Counter(bug_reports=len(bugs))
    tasks, claimed = [], set()

    for commit in git.mainline(clone):
        match = PR_IN_SUBJECT.search(commit.subject)
        if not match:
            continue
        number = int(match.group(1))
        description = pull_requests.get(number, {}).get("body") or ""
        references = closing_references(config.slug, f"{commit.subject}\n{commit.body}\n{description}")
        linked = [ref for ref in dict.fromkeys(references) if ref in bugs]
        if not linked:
            continue
        funnel["fixes_linked_to_a_bug"] += 1

        if len(linked) > 1:
            funnel["dropped_fixes_several_bugs"] += 1
            continue
        issue = bugs[linked[0]]
        if issue["number"] in claimed:
            funnel["dropped_bug_already_used"] += 1
            continue
        body = issue.get("body") or ""
        if len(body) < MIN_BODY_CHARS:
            funnel["dropped_report_too_short"] += 1
            continue
        if datetime.fromisoformat(issue["created_at"]) >= datetime.fromisoformat(commit.committed_at):
            funnel["dropped_report_after_fix"] += 1
            continue

        changes = git.changed_files(clone, commit)
        gold = [path for status, path in changes if status in "MD" and config.is_source(path)]
        if not gold:
            funnel["dropped_no_existing_source_file_changed"] += 1
            continue
        if len(gold) > MAX_GOLD_FILES:
            funnel["dropped_touches_too_many_files"] += 1
            continue

        claimed.add(issue["number"])
        tasks.append(
            Task(
                id=f"{config.name}-{issue['number']}",
                repo=config.slug,
                issue=issue["number"],
                pull_request=number,
                base_commit=commit.parent,
                fix_commit=commit.sha,
                issue_created_at=issue["created_at"],
                fixed_at=commit.committed_at,
                title=issue["title"],
                body=body,
                gold_files=sorted(gold),
                files_changed=len(changes),
                names_gold_file=names_any(f"{issue['title']}\n{body}", gold),
            )
        )

    tasks.sort(key=lambda task: task.fixed_at)
    funnel["tasks"] = len(tasks)
    return tasks, funnel
