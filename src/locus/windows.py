from __future__ import annotations

from dataclasses import dataclass

WINDOW_LINES = 40
STRIDE_LINES = 30
MAX_WINDOW_CHARS = 4000


@dataclass(frozen=True)
class Window:
    first_line: int
    text: str


def split(content: str) -> list[Window]:
    lines = content.splitlines()
    if not lines:
        return []
    last_start = max(len(lines) - (WINDOW_LINES - STRIDE_LINES), 1)
    return [
        Window(start + 1, "\n".join(lines[start : start + WINDOW_LINES])[:MAX_WINDOW_CHARS])
        for start in range(0, last_start, STRIDE_LINES)
    ]


def with_path(path: str, window: Window) -> str:
    return f"{path}\n{window.text}"
