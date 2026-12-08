"""Worked examples for the metrics in src/scoring.py. CPU only, no torch."""
import pytest

from scoring import rouge_l, token_f1, tokenize_words


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize_words("An UPDATE writes a new tuple.") == [
        "an", "update", "writes", "a", "new", "tuple"]


def test_token_f1_worked_example():
    # pred 4 tokens, ref 2, overlap 2 -> P 0.5, R 1.0, F1 2/3
    assert token_f1("the cat sat down", "the cat") == pytest.approx(2 / 3)


def test_token_f1_counts_repeats_once_per_match():
    # Counter intersection: "the" twice in pred, once in ref -> overlap 1
    assert token_f1("the the", "the") == pytest.approx(2 * 0.5 * 1 / 1.5)


def test_token_f1_edges():
    assert token_f1("same words", "same words") == 1.0
    assert token_f1("", "anything") == 0.0
    assert token_f1("no overlap", "at all") == 0.0


def test_rouge_l_worked_example():
    # LCS("a b c d", "a c d e") = "a c d" = 3 -> P 3/4, R 3/4
    assert rouge_l("a b c d", "a c d e") == pytest.approx(0.75)


def test_rouge_l_edges():
    assert rouge_l("same words", "same words") == 1.0
    assert rouge_l("", "x") == 0.0
    assert rouge_l("p q", "r s") == 0.0
