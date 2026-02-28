from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Protocol

from . import bm25, git, text
from .corpus import BlobCache, Snapshot
from .tasks import Task

TOP = 100
CHURN_COMMITS = 400
RRF_K = 60


class Retriever(Protocol):
    name: str

    def rank(self, task: Task, snapshot: Snapshot) -> list[str]: ...

    def close(self) -> None: ...


def best_first(paths: list[str], scores: list[float]) -> list[str]:
    scored = [(score, path) for path, score in zip(paths, scores) if score > 0]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [path for _, path in scored[:TOP]]


class Bm25File:
    name = "bm25-file"

    def __init__(self, repo: Path, cache_dir: Path):
        self.cache = BlobCache(repo, cache_dir / "bm25-file.pickle", self.index)

    @staticmethod
    def index(path: str, content: str) -> bm25.Passage:
        return bm25.passage(text.term_counts(content))

    def rank(self, task: Task, snapshot: Snapshot) -> list[str]:
        passages = self.cache.get_many(snapshot.files)
        scores = bm25.scores(set(text.tokens(task.question)), passages)
        return best_first([blob.path for blob in snapshot.files], scores)

    def close(self) -> None:
        self.cache.save()


class PathWords:
    name = "path-words"

    def __init__(self, repo: Path, cache_dir: Path):
        pass

    def rank(self, task: Task, snapshot: Snapshot) -> list[str]:
        passages = [bm25.passage(text.term_counts(blob.path)) for blob in snapshot.files]
        scores = bm25.scores(set(text.tokens(task.question)), passages)
        return best_first([blob.path for blob in snapshot.files], scores)

    def close(self) -> None:
        pass


class Churn:
    name = "churn"

    def __init__(self, repo: Path, cache_dir: Path):
        self.repo = repo

    def rank(self, task: Task, snapshot: Snapshot) -> list[str]:
        log = git.run(
            self.repo, "log", "--first-parent", f"-n{CHURN_COMMITS}", "--name-only", "--format=", task.base_commit
        )
        touched = Counter(line for line in log.splitlines() if line)
        paths = [blob.path for blob in snapshot.files]
        return best_first(paths, [float(touched[path]) for path in paths])

    def close(self) -> None:
        pass


class Fused:
    def __init__(self, name: str, parts: list[Retriever]):
        self.name = name
        self.parts = parts

    def rank(self, task: Task, snapshot: Snapshot) -> list[str]:
        return reciprocal_rank_fusion([part.rank(task, snapshot) for part in self.parts])

    def close(self) -> None:
        for part in self.parts:
            part.close()


def reciprocal_rank_fusion(rankings: list[list[str]]) -> list[str]:
    fused: Counter[str] = Counter()
    for ranking in rankings:
        for rank, path in enumerate(ranking, start=1):
            fused[path] += 1 / (RRF_K + rank)
    ordered = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))
    return [path for path, _ in ordered[:TOP]]


def build(name: str, repo: Path, cache_dir: Path, model: str | None = None) -> Retriever:
    from .dense import Dense
    from .rerank import Reranked

    def keywords() -> Retriever:
        return Fused("path+bm25-file", [PathWords(repo, cache_dir), Bm25File(repo, cache_dir)])

    def hybrid() -> Retriever:
        return Fused("hybrid", [keywords(), Dense(repo, cache_dir, model)])

    makers = {
        "churn": lambda: Churn(repo, cache_dir),
        "path-words": lambda: PathWords(repo, cache_dir),
        "bm25-file": lambda: Bm25File(repo, cache_dir),
        "path+bm25-file": keywords,
        "dense": lambda: Dense(repo, cache_dir, model),
        "hybrid": hybrid,
        "hybrid+rerank": lambda: Reranked(hybrid(), repo, model),
    }
    return makers[name]()


NAMES = ["churn", "path-words", "bm25-file", "path+bm25-file", "dense", "hybrid", "hybrid+rerank"]
