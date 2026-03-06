from locus.mine import RepoConfig, closing_references, names_any

SLUG = "astral-sh/ruff"


def test_closing_keywords_in_all_their_spellings():
    text = "Fixes #12. closes: #34\nResolved https://github.com/astral-sh/ruff/issues/56"
    assert closing_references(SLUG, text) == [12, 34, 56]


def test_plain_mentions_do_not_count():
    assert closing_references(SLUG, "See #12, related to #34, part of #56") == []


def test_links_to_other_repositories_do_not_count():
    assert closing_references(SLUG, "Fixes https://github.com/python/cpython/issues/99") == []


def test_report_naming_a_fixed_file_is_flagged():
    gold = ["crates/ruff_linter/src/rules/pyflakes/mod.rs"]
    assert names_any("the bug is in pyflakes/MOD.rs somewhere", gold)
    assert not names_any("F811 fires when it should not", gold)


def test_source_filter_excludes_tests_and_fixtures():
    config = RepoConfig("ruff", SLUG, ["bug"], [".rs"], ["/tests/", "/resources/"])
    assert config.is_source("crates/ruff_linter/src/checkers/ast/mod.rs")
    assert not config.is_source("crates/ruff_linter/tests/integration.rs")
    assert not config.is_source("tests/top_level.rs")
    assert not config.is_source("crates/ruff_linter/resources/test/fixtures/a.py")
