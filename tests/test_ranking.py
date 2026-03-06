from collections import Counter

from locus import bm25
from locus.metrics import Outcome, interval, measures, paired_difference
from locus.retrievers import best_first, reciprocal_rank_fusion


def passage(text: str) -> bm25.Passage:
    return bm25.passage(Counter(text.split()))


def test_rare_terms_outweigh_common_ones():
    passages = [passage("cache cache cache evict"), passage("cache parser"), passage("cache lexer")]
    scores = bm25.scores({"cache", "parser"}, passages)
    assert scores[1] == max(scores)


def test_passages_without_query_terms_score_zero():
    assert bm25.scores({"missing"}, [passage("a b c")]) == [0.0]


def test_zero_scores_are_not_ranked():
    assert best_first(["a.rs", "b.rs", "c.rs"], [0.0, 2.0, 1.0]) == ["b.rs", "c.rs"]


def test_ties_break_by_path_so_runs_are_repeatable():
    assert best_first(["z.rs", "a.rs"], [1.0, 1.0]) == ["a.rs", "z.rs"]


def test_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
    assert fused == ["b", "a", "c"]


def test_measures_for_a_partly_found_fix():
    row = measures(Outcome("t", [3, None]))
    assert row["hit@1"] == 0.0
    assert row["hit@5"] == 1.0
    assert row["recall@5"] == 0.5
    assert row["mrr"] == 1 / 3


def test_interval_brackets_the_mean():
    values = [0.0] * 50 + [1.0] * 50
    low, high = interval(values)
    assert low < 0.5 < high


def test_paired_difference_sees_a_consistent_win():
    ours, theirs = [1.0] * 80 + [0.0] * 20, [0.0] * 100
    delta, (low, high), flipped = paired_difference(ours, theirs)
    assert delta == 0.8
    assert low > 0.6 and flipped == 0.0
