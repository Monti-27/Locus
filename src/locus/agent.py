from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Callable

from . import git
from .corpus import Snapshot
from .llm import Reply
from .retrievers import Retriever
from .tasks import Task

MAX_STEPS = 12
MAX_SUBMITTED = 10
SEARCH_RESULTS = 10
GREP_MATCHES = 40
READ_LINES = 150
LIST_ENTRIES = 200
MAX_OUTPUT_CHARS = 6000
MAX_QUESTION_CHARS = 8000
TEXT_CACHE_ENTRIES = 30_000

Chat = Callable[[list[dict], list[dict]], Reply]

SYSTEM = """You are finding where a bug lives in a codebase.

You are given a bug report. Your job is to name the existing source files that have to change to fix it. You are not asked to write the fix.

You can look around the repository with the tools. The repository is exactly as it was when the bug was open, so the fix is not in it.

Work like an engineer would: search for the names and behaviour the report mentions, open the likely files, follow what they call, and confirm before you answer. You have a limited number of steps, so do not read files you have no reason to suspect.

When you are confident, call submit with up to ten file paths, most likely first. Only paths you have seen in tool output are valid."""


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOLS = [
    tool(
        "search",
        "Rank files by keyword match against file paths and contents. Returns the ten best paths.",
        {"query": {"type": "string", "description": "Words or identifiers to look for."}},
        ["query"],
    ),
    tool(
        "grep",
        "Find lines matching a regular expression. Returns path, line number and the line.",
        {
            "pattern": {"type": "string", "description": "A Python regular expression."},
            "under": {"type": "string", "description": "Only search paths that start with this prefix."},
        },
        ["pattern"],
    ),
    tool(
        "read",
        "Read part of a file with line numbers.",
        {
            "path": {"type": "string"},
            "first_line": {"type": "integer", "description": "Defaults to 1."},
            "last_line": {"type": "integer", "description": f"At most {READ_LINES} lines are returned."},
        },
        ["path"],
    ),
    tool(
        "list",
        "List the files and folders directly inside a directory. Use an empty string for the root.",
        {"directory": {"type": "string"}},
        ["directory"],
    ),
    tool(
        "submit",
        "Give your final answer and stop.",
        {"paths": {"type": "array", "items": {"type": "string"}, "description": "Most likely file first."}},
        ["paths"],
    ),
]


class Workspace:
    def __init__(self, repo: Path, snapshot: Snapshot, keyword_search: Callable[[str], list[str]], texts: dict):
        self.repo = repo
        self.snapshot = snapshot
        self.keyword_search = keyword_search
        self.texts = texts
        self.sha = {blob.path: blob.sha for blob in snapshot.files}
        self.opened: list[str] = []

    def search(self, query: str) -> str:
        paths = self.keyword_search(query)[:SEARCH_RESULTS]
        return "\n".join(paths) or "no matches"

    def grep(self, pattern: str, under: str = "") -> str:
        try:
            regex = re.compile(pattern)
        except re.error as error:
            return f"invalid pattern: {error}"
        paths = [path for path in self.sha if path.startswith(under)]
        self.load(paths)

        matches = []
        for path in paths:
            for number, line in enumerate(self.texts[self.sha[path]].splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{path}:{number}: {line.strip()[:200]}")
                    if len(matches) == GREP_MATCHES:
                        return "\n".join(matches) + f"\n(stopped at {GREP_MATCHES} matches, narrow the pattern)"
        return "\n".join(matches) or "no matches"

    def read(self, path: str, first_line: int = 1, last_line: int | None = None) -> str:
        if path not in self.sha:
            return f"no such file: {path}"
        self.load([path])
        if path not in self.opened:
            self.opened.append(path)

        lines = self.texts[self.sha[path]].splitlines()
        first = max(first_line, 1)
        last = min(last_line or first + READ_LINES - 1, first + READ_LINES - 1, len(lines))
        shown = [f"{number}\t{lines[number - 1]}" for number in range(first, last + 1)]
        return "\n".join(shown) + f"\n({len(lines)} lines in file)"

    def list(self, directory: str) -> str:
        prefix = directory.strip("/")
        prefix = f"{prefix}/" if prefix else ""
        entries = set()
        for path in self.sha:
            if path.startswith(prefix):
                head, slash, _ = path[len(prefix) :].partition("/")
                entries.add(head + slash)
        if not entries:
            return f"nothing under {directory!r}"
        return "\n".join(sorted(entries)[:LIST_ENTRIES])

    def load(self, paths: list[str]) -> None:
        missing = [self.sha[path] for path in paths if self.sha[path] not in self.texts]
        if not missing:
            return
        if len(self.texts) + len(missing) > TEXT_CACHE_ENTRIES:
            self.texts.clear()
        for sha, content in git.read_blobs(self.repo, missing).items():
            self.texts[sha] = content.decode("utf-8", errors="replace")


class Agent:
    name = "agent"

    def __init__(self, repo: Path, chat: Chat, keywords: Retriever, max_steps: int = MAX_STEPS):
        self.repo = repo
        self.chat = chat
        self.keywords = keywords
        self.max_steps = max_steps
        self.texts: dict[str, str] = {}
        self.stats: dict = {}

    def rank(self, task: Task, snapshot: Snapshot) -> list[str]:
        def keyword_search(query: str) -> list[str]:
            return self.keywords.rank(dataclasses.replace(task, title=query, body=""), snapshot)

        workspace = Workspace(self.repo, snapshot, keyword_search, self.texts)
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Bug report:\n\n{task.question[:MAX_QUESTION_CHARS]}"},
        ]
        self.stats = {
            "steps": 0,
            "tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "submitted": False,
            "trace": [],
        }

        for step in range(1, self.max_steps + 1):
            if step == self.max_steps:
                messages.append({"role": "user", "content": "This is your last step. Call submit now."})
            reply = self.chat(messages, TOOLS)
            self.stats["steps"] = step
            self.stats["prompt_tokens"] += reply.prompt_tokens
            self.stats["completion_tokens"] += reply.completion_tokens
            messages.append(reply.message)

            calls = reply.message.get("tool_calls") or []
            if not calls:
                messages.append({"role": "user", "content": "Use a tool, or call submit with your answer."})
                continue

            for call in calls:
                self.stats["tool_calls"] += 1
                name, arguments = call["function"]["name"], parse_arguments(call["function"]["arguments"])
                if name == "submit":
                    self.stats["submitted"] = True
                    self.stats["trace"].append({"step": step, "tool": name, "arguments": arguments})
                    return valid_paths(arguments.get("paths"), workspace)
                output = run_tool(workspace, name, arguments)
                self.stats["trace"].append(
                    {"step": step, "tool": name, "arguments": arguments, "output_lines": output.count("\n") + 1}
                )
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})

        return workspace.opened[:MAX_SUBMITTED]

    def close(self) -> None:
        self.keywords.close()


def parse_arguments(raw: str | dict) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def run_tool(workspace: Workspace, name: str, arguments: dict) -> str:
    handlers = {"search": workspace.search, "grep": workspace.grep, "read": workspace.read, "list": workspace.list}
    if name not in handlers:
        return f"unknown tool: {name}"
    try:
        output = handlers[name](**arguments)
    except TypeError as error:
        return f"bad arguments for {name}: {error}"
    return output[:MAX_OUTPUT_CHARS]


def valid_paths(paths: object, workspace: Workspace) -> list[str]:
    if not isinstance(paths, list):
        return []
    seen = dict.fromkeys(path for path in paths if isinstance(path, str) and path in workspace.sha)
    return list(seen)[:MAX_SUBMITTED]
