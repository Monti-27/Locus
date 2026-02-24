from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Iterator

SEARCH_WINDOW = 1000
PER_PAGE = 100
SECONDS_BETWEEN_CALLS = 6.0
BACKOFF_SECONDS = (60, 120, 240, 480)


class Search:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_call = 0.0

    def issues(self, repo: str, qualifiers: str, since: date, until: date, field: str) -> Iterator[dict]:
        query = f"repo:{repo} {qualifiers} {field}:{since.isoformat()}..{until.isoformat()}"
        first = self.page(query, 1)
        if first["total_count"] > SEARCH_WINDOW and since < until:
            middle = since + (until - since) // 2
            yield from self.issues(repo, qualifiers, since, middle, field)
            yield from self.issues(repo, qualifiers, middle + timedelta(days=1), until, field)
            return

        yield from first["items"]
        pages = -(-min(first["total_count"], SEARCH_WINDOW) // PER_PAGE)
        for number in range(2, pages + 1):
            yield from self.page(query, number)["items"]

    def page(self, query: str, number: int) -> dict:
        key = hashlib.sha1(f"{query}|{number}".encode()).hexdigest()
        cached = self.cache_dir / f"{key}.json"
        if cached.exists():
            return json.loads(cached.read_text())

        command = ["gh", "api", "-X", "GET", "search/issues", "-f", f"q={query}",
                   "-F", f"per_page={PER_PAGE}", "-F", f"page={number}"]
        for pause in BACKOFF_SECONDS:
            wait = self.last_call + SECONDS_BETWEEN_CALLS - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last_call = time.monotonic()

            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode == 0:
                cached.write_text(result.stdout)
                return json.loads(result.stdout)
            if "rate limit" not in result.stdout + result.stderr:
                raise RuntimeError(f"search failed for {query!r}: {result.stderr.strip()}")
            time.sleep(pause)
        raise RuntimeError(f"still rate limited after {len(BACKOFF_SECONDS)} attempts: {query!r}")
