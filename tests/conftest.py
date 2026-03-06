import subprocess

import pytest

from locus.corpus import snapshot
from locus.tasks import Task

FILES = {
    "src/cache/eviction.rs": "pub fn evict_least_recent(cache: &mut Cache) {\n    cache.entries.pop_front();\n}\n",
    "src/cache/mod.rs": "pub mod eviction;\npub struct Cache {\n    pub entries: Vec<Entry>,\n}\n",
    "src/parser/lexer.rs": "pub fn next_token(source: &str) -> Token {\n    Token::Eof\n}\n",
    "src/parser/mod.rs": "pub mod lexer;\npub fn parse(source: &str) -> Ast {\n    Ast::default()\n}\n",
    "README.md": "A tiny project.\n",
}


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for path, content in FILES.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    git(tmp_path, "add", ".")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "first")
    return tmp_path


@pytest.fixture
def snap(repo):
    return snapshot(repo, git(repo, "rev-parse", "HEAD"), [".rs"])


@pytest.fixture
def task(repo):
    head = git(repo, "rev-parse", "HEAD")
    return Task(
        id="tiny-1",
        repo="example/tiny",
        issue=1,
        pull_request=2,
        base_commit=head,
        fix_commit=head,
        issue_created_at="2026-01-01T00:00:00Z",
        fixed_at="2026-01-02T00:00:00Z",
        title="Cache evicts the wrong entry",
        body="evict_least_recent drops the newest entry instead of the oldest one.",
        gold_files=["src/cache/eviction.rs"],
        files_changed=1,
        names_gold_file=False,
    )
