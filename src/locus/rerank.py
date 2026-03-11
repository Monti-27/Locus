from __future__ import annotations

from pathlib import Path
from typing import Protocol

from . import bm25, git, text, windows
from .corpus import Snapshot
from .retrievers import Retriever
from .tasks import Task

DEFAULT_MODEL = "BAAI/bge-reranker-base"
CANDIDATES = 20
MAX_TOKENS = 512
MAX_QUERY_CHARS = 800
MAX_PASSAGE_CHARS = 1200


class Scorer(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> list[float]: ...


class CrossEncoderScorer:
    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model, max_length=MAX_TOKENS)

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(value) for value in self.model.predict(pairs, show_progress_bar=False)]


class Reranked:
    def __init__(self, first_stage: Retriever, repo: Path, model: str | None = None, scorer: Scorer | None = None):
        self.name = f"{first_stage.name}+rerank"
        self.first_stage = first_stage
        self.repo = repo
        self.scorer = scorer or CrossEncoderScorer(DEFAULT_MODEL)

    def rank(self, task: Task, snapshot: Snapshot) -> list[str]:
        ranked = self.first_stage.rank(task, snapshot)
        head, tail = ranked[:CANDIDATES], ranked[CANDIDATES:]
        if not head:
            return ranked

        sha = {blob.path: blob.sha for blob in snapshot.files}
        contents = git.read_blobs(self.repo, [sha[path] for path in head])
        terms = set(text.tokens(task.question))
        question = task.question[:MAX_QUERY_CHARS]

        pairs = []
        for path in head:
            pieces = windows.split(contents[sha[path]].decode("utf-8", errors="replace"))
            passage = windows.with_path(path, most_relevant(pieces, terms))
            pairs.append((question, passage[:MAX_PASSAGE_CHARS]))

        scores = self.scorer.score(pairs)
        order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
        return [head[i] for i in order] + tail

    def close(self) -> None:
        self.first_stage.close()


def most_relevant(pieces: list[windows.Window], terms: set[str]) -> windows.Window:
    if not pieces:
        return windows.Window(1, "")
    passages = [bm25.passage(text.term_counts(piece.text)) for piece in pieces]
    scores = bm25.scores(terms, passages)
    return pieces[max(range(len(pieces)), key=lambda i: scores[i])]
