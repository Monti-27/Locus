from locus.text import tokens


def test_identifiers_are_split_and_kept_whole():
    assert tokens("assert_used") == ["assert", "used", "assert_used"]
    assert tokens("parseYieldExpr") == ["parse", "yield", "expr", "parseyieldexpr"]


def test_rule_codes_survive_as_one_token():
    assert "f811" in tokens("False positive on F811")


def test_plain_words_are_not_duplicated():
    assert tokens("the cache is warm") == ["the", "cache", "is", "warm"]


def test_absurdly_long_tokens_are_dropped():
    assert tokens("a" * 200 + " ok") == ["ok"]
