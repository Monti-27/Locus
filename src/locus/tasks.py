from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    id: str
    repo: str
    issue: int
    pull_request: int
    base_commit: str
    fix_commit: str
    issue_created_at: str
    fixed_at: str
    title: str
    body: str
    gold_files: list[str]
    files_changed: int
    names_gold_file: bool

    @property
    def question(self) -> str:
        return f"{self.title}\n\n{self.body}".strip()


def save(tasks: list[Task], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as out:
        for task in tasks:
            out.write(json.dumps(asdict(task), ensure_ascii=False) + "\n")


def load(path: Path) -> list[Task]:
    with path.open() as lines:
        return [Task(**json.loads(line)) for line in lines if line.strip()]
