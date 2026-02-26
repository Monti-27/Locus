from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Generic, TypeVar

from . import git

MAX_FILE_BYTES = 400_000

Value = TypeVar("Value")


@dataclass(frozen=True)
class Snapshot:
    commit: str
    files: list[git.Blob]


def snapshot(repo: Path, commit: str, suffixes: list[str]) -> Snapshot:
    files = [
        blob
        for blob in git.tree(repo, commit)
        if blob.path.endswith(tuple(suffixes)) and 0 < blob.size <= MAX_FILE_BYTES
    ]
    return Snapshot(commit, files)


class BlobCache(Generic[Value]):

    def __init__(self, repo: Path, path: Path, compute: Callable[[str, str], Value]):
        self.repo = repo
        self.path = path
        self.compute = compute
        self.values: dict[str, Value] = pickle.loads(path.read_bytes()) if path.exists() else {}
        self.unsaved = 0

    def get_many(self, blobs: list[git.Blob]) -> list[Value]:
        missing = [blob for blob in blobs if blob.sha not in self.values]
        if missing:
            contents = git.read_blobs(self.repo, list({blob.sha for blob in missing}))
            for blob in missing:
                if blob.sha not in self.values:
                    text = contents[blob.sha].decode("utf-8", errors="replace")
                    self.values[blob.sha] = self.compute(blob.path, text)
                    self.unsaved += 1
        return [self.values[blob.sha] for blob in blobs]

    def save(self) -> None:
        if self.unsaved:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(pickle.dumps(self.values, protocol=pickle.HIGHEST_PROTOCOL))
            self.unsaved = 0
