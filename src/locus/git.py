from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

FIELD = "\x1f"
RECORD = "\x1e"


@dataclass(frozen=True)
class Commit:
    sha: str
    parent: str
    committed_at: str
    subject: str
    body: str


@dataclass(frozen=True)
class Blob:
    path: str
    sha: str
    size: int


def run(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        errors="replace",
    )
    return result.stdout


def default_branch(repo: Path) -> str:
    ref = run(repo, "symbolic-ref", "refs/remotes/origin/HEAD").strip()
    return ref.removeprefix("refs/remotes/")


def mainline(repo: Path, branch: str | None = None) -> Iterator[Commit]:
    fmt = FIELD.join(["%H", "%P", "%cI", "%s", "%b"]) + RECORD
    out = run(repo, "log", "--first-parent", f"--format={fmt}", branch or default_branch(repo))
    for record in out.split(RECORD):
        record = record.strip("\n")
        if not record:
            continue
        sha, parents, committed_at, subject, body = record.split(FIELD, 4)
        if not parents:
            continue
        yield Commit(sha, parents.split()[0], committed_at, subject, body)


def changed_files(repo: Path, commit: Commit) -> list[tuple[str, str]]:
    out = run(repo, "diff-tree", "-r", "--no-commit-id", "--name-status", "-M", commit.parent, commit.sha)
    changes = []
    for line in out.splitlines():
        status, *paths = line.split("\t")
        changes.append((status[0], paths[0]))
    return changes


def tree(repo: Path, commit: str) -> list[Blob]:
    out = run(repo, "ls-tree", "-r", "-l", "-z", commit)
    blobs = []
    for entry in out.split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        _mode, kind, sha, size = meta.split()
        if kind == "blob":
            blobs.append(Blob(path, sha, int(size)))
    return blobs


def read_blobs(repo: Path, shas: list[str]) -> dict[str, bytes]:
    if not shas:
        return {}
    proc = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        input="\n".join(shas).encode() + b"\n",
        check=True,
        capture_output=True,
    )
    out, blobs, cursor = proc.stdout, {}, 0
    for sha in shas:
        newline = out.index(b"\n", cursor)
        header = out[cursor:newline].split()
        size = int(header[2])
        start = newline + 1
        blobs[sha] = out[start : start + size]
        cursor = start + size + 1
    return blobs
