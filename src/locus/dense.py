from __future__ import annotations

import pickle
from pathlib import Path
from typing import Protocol

import numpy as np

from . import git, windows
from .corpus import Snapshot
from .retrievers import best_first
from .tasks import Task

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}
BATCH = 64
MAX_QUERY_CHARS = 6000
ANNOUNCE_FROM = 2000
SAVE_EVERY_FILES = 1500


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceEncoder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=BATCH, normalize_embeddings=True, show_progress_bar=False)


class Dense:
    name = "dense"

    def __init__(self, repo: Path, cache_dir: Path, model: str | None = None, encoder: Encoder | None = None):
        self.repo = repo
        self.model = model or DEFAULT_MODEL
        self.encoder = encoder or SentenceEncoder(self.model)
        self.path = cache_dir / f"dense-{self.model.replace('/', '--')}.pickle"
        self.vectors: dict[str, np.ndarray] = pickle.loads(self.path.read_bytes()) if self.path.exists() else {}
        self.unsaved = 0

    def rank(self, task: Task, snapshot: Snapshot) -> list[str]:
        self.embed_missing(snapshot.files)
        owners, blocks = [], []
        for index, blob in enumerate(snapshot.files):
            vectors = self.vectors[blob.sha]
            if len(vectors):
                owners.append(np.full(len(vectors), index))
                blocks.append(vectors)
        if not blocks:
            return []

        question = QUERY_PREFIX.get(self.model, "") + task.question[:MAX_QUERY_CHARS]
        query = self.encoder.encode([question])[0].astype(np.float32)
        similarity = np.concatenate(blocks).astype(np.float32) @ query

        best = np.full(len(snapshot.files), -np.inf, dtype=np.float32)
        np.maximum.at(best, np.concatenate(owners), similarity)
        scores = [float(score) + 1.0 if np.isfinite(score) else 0.0 for score in best]
        return best_first([blob.path for blob in snapshot.files], scores)

    def embed_missing(self, blobs: list[git.Blob]) -> None:
        missing = {blob.sha: blob for blob in blobs if blob.sha not in self.vectors}
        if not missing:
            return
        contents = git.read_blobs(self.repo, list(missing))

        texts, spans = [], {}
        for sha, blob in missing.items():
            pieces = windows.split(contents[sha].decode("utf-8", errors="replace"))
            spans[sha] = (len(texts), len(texts) + len(pieces))
            texts.extend(windows.with_path(blob.path, piece) for piece in pieces)

        if len(texts) >= ANNOUNCE_FROM:
            print(f"dense: embedding {len(texts):,} windows from {len(missing):,} new files", flush=True)
        width = self.encoder.encode(["x"]).shape[1]
        embedded = self.encoder.encode(texts).astype(np.float16) if texts else np.zeros((0, width), np.float16)
        for sha, (start, stop) in spans.items():
            self.vectors[sha] = embedded[start:stop]
        self.unsaved += len(missing)
        if self.unsaved >= SAVE_EVERY_FILES:
            self.close()

    def close(self) -> None:
        if self.unsaved:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            partial = self.path.with_suffix(".partial")
            partial.write_bytes(pickle.dumps(self.vectors, protocol=pickle.HIGHEST_PROTOCOL))
            partial.replace(self.path)
            self.unsaved = 0
