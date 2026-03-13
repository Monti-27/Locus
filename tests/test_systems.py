import json

import numpy as np

from locus import retrievers
from locus.agent import Agent
from locus.dense import Dense
from locus.llm import Reply
from locus.rerank import Reranked


def test_snapshot_holds_only_source_files(snap):
    assert sorted(blob.path for blob in snap.files) == [
        "src/cache/eviction.rs",
        "src/cache/mod.rs",
        "src/parser/lexer.rs",
        "src/parser/mod.rs",
    ]


def test_keyword_fusion_finds_the_file(repo, snap, task, tmp_path):
    system = retrievers.build("path+bm25-file", repo, tmp_path / "cache")
    assert system.rank(task, snap)[0] == "src/cache/eviction.rs"


def test_blob_cache_survives_a_restart(repo, snap, task, tmp_path):
    first = retrievers.build("bm25-file", repo, tmp_path / "cache")
    expected = first.rank(task, snap)
    first.close()

    second = retrievers.build("bm25-file", repo, tmp_path / "cache")
    assert len(second.cache.values) == len(snap.files)
    assert second.rank(task, snap) == expected


class KeywordEncoder:
    words = ["cache", "evict", "parse", "token"]

    def encode(self, texts):
        rows = [[float(text.lower().count(word)) for word in self.words] for text in texts]
        matrix = np.array(rows, dtype=np.float32) + 1e-6
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def test_dense_ranks_by_best_window_and_caches_vectors(repo, snap, task, tmp_path):
    dense = Dense(repo, tmp_path / "cache", model="stub", encoder=KeywordEncoder())
    ranked = dense.rank(task, snap)
    assert ranked[0] == "src/cache/eviction.rs"
    assert set(dense.vectors) == {blob.sha for blob in snap.files}

    dense.close()
    reopened = Dense(repo, tmp_path / "cache", model="stub", encoder=KeywordEncoder())
    assert reopened.rank(task, snap) == ranked


class PreferModuleFiles:
    def score(self, pairs):
        return [1.0 if passage.splitlines()[0].endswith("mod.rs") else 0.0 for _, passage in pairs]


def test_reranker_reorders_the_head_of_the_list(repo, snap, task, tmp_path):
    first_stage = retrievers.build("path+bm25-file", repo, tmp_path / "cache")
    before = first_stage.rank(task, snap)
    after = Reranked(first_stage, repo, scorer=PreferModuleFiles()).rank(task, snap)
    assert before[0] == "src/cache/eviction.rs"
    assert after[0] == "src/cache/mod.rs"
    assert sorted(after) == sorted(before)


def call(name, **arguments):
    return {"id": f"call-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


class Script:
    def __init__(self, *turns):
        self.turns = list(turns)
        self.seen = []

    def __call__(self, messages, tools):
        self.seen.append([dict(message) for message in messages])
        calls = self.turns.pop(0)
        return Reply({"role": "assistant", "content": None, "tool_calls": calls}, prompt_tokens=100, completion_tokens=10)


def agent_for(repo, tmp_path, script, **options):
    return Agent(repo, script, retrievers.build("path+bm25-file", repo, tmp_path / "cache"), **options)


def test_agent_uses_tools_then_submits(repo, snap, task, tmp_path):
    script = Script(
        [call("search", query="evict cache")],
        [call("grep", pattern=r"pop_front", under="src/")],
        [call("read", path="src/cache/eviction.rs")],
        [call("list", directory="src")],
        [call("submit", paths=["src/cache/eviction.rs", "not/a/real/file.rs", "src/cache/eviction.rs"])],
    )
    agent = agent_for(repo, tmp_path, script)

    assert agent.rank(task, snap) == ["src/cache/eviction.rs"]
    trace = agent.stats.pop("trace")
    assert agent.stats == {
        "steps": 5, "tool_calls": 5, "prompt_tokens": 500, "completion_tokens": 50, "submitted": True
    }
    assert [call["tool"] for call in trace] == ["search", "grep", "read", "list", "submit"]
    assert trace[1] == {
        "step": 2, "tool": "grep", "arguments": {"pattern": "pop_front", "under": "src/"}, "output_lines": 1
    }

    outputs = [message["content"] for message in script.seen[-1] if message["role"] == "tool"]
    assert outputs[0].splitlines()[0] == "src/cache/eviction.rs"
    assert outputs[1] == "src/cache/eviction.rs:2: cache.entries.pop_front();"
    assert outputs[2].startswith("1\tpub fn evict_least_recent")
    assert outputs[3] == "cache/\nparser/"


def test_agent_out_of_steps_falls_back_to_files_it_opened(repo, snap, task, tmp_path):
    script = Script(
        [call("read", path="src/parser/mod.rs")],
        [call("read", path="src/cache/mod.rs")],
        [call("grep", pattern="(unclosed")],
    )
    agent = agent_for(repo, tmp_path, script, max_steps=3)

    assert agent.rank(task, snap) == ["src/parser/mod.rs", "src/cache/mod.rs"]
    assert agent.stats["submitted"] is False
    assert script.seen[-1][-1]["content"] == "This is your last step. Call submit now."


def test_agent_survives_malformed_tool_calls(repo, snap, task, tmp_path):
    broken = {"id": "x", "type": "function", "function": {"name": "read", "arguments": "{not json"}}
    script = Script([broken], [call("teleport", to="answer")], [call("submit", paths="src/cache/mod.rs")])
    agent = agent_for(repo, tmp_path, script)

    assert agent.rank(task, snap) == []
    tool_outputs = [message["content"] for message in script.seen[-1] if message["role"] == "tool"]
    assert tool_outputs[0].startswith("bad arguments for read")
    assert tool_outputs[1] == "unknown tool: teleport"
