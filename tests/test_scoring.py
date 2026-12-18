"""Worked examples for the metrics in src/scoring.py. CPU only, no torch."""
import io
import random
import urllib.error
import urllib.request

import pytest

import scoring
from scoring import (
    grade,
    lcs_len,
    n_predicted,
    pick_rows,
    rouge_l,
    token_f1,
    tokenize_words,
)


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


def lcs_brute(a, b):
    """Textbook 2-D LCS: the reference lcs_len must agree with."""
    t = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            t[i][j] = t[i - 1][j - 1] + 1 if x == y else max(t[i - 1][j], t[i][j - 1])
    return t[-1][-1]


def test_lcs_does_not_reuse_a_token():
    # One "the" in pred cannot match both "the"s in ref.
    assert lcs_len(["the"], ["the", "the"]) == 1
    assert rouge_l("the", "the the") == pytest.approx(2 * 1 * 0.5 / 1.5)


def test_lcs_matches_textbook_on_random_sequences():
    rng = random.Random(0)
    for _ in range(300):
        a = [rng.choice("abc") for _ in range(rng.randint(0, 8))]
        b = [rng.choice("abc") for _ in range(rng.randint(0, 8))]
        assert lcs_len(a, b) == lcs_brute(a, b), (a, b)


@pytest.mark.parametrize("answer, accepted", [
    ("The chemical symbol for gold is Au.", ["au"]),
    ("**408**", ["408"]),
    ("17 x 24 = 408.", ["408"]),
    ("The answer is 25.", ["25"]),
    ("$1,024$", ["1024", "1,024"]),
    ("There are 7 continents.", ["seven", "7"]),
    ("Bonjour !", ["bonjour"]),
])
def test_grade_passes_the_answer(answer, accepted):
    assert grade(answer, accepted)


@pytest.mark.parametrize("answer, accepted", [
    ("Gold is Ag because it shines.", ["au"]),       # au inside because
    ("Gold sits in Australia.", ["au"]),
    ("100 / 4 = 250", ["25"]),
    ("It is 0.25", ["25"]),
    ("1,025", ["25"]),
    ("17 x 24 = 388", ["408", "7"]),                 # 7 inside 17
    ("1,024,000", ["1,024"]),
    ("Seventy", ["seven"]),
])
def test_grade_rejects_a_substring_hit(answer, accepted):
    assert not grade(answer, accepted)


def test_n_predicted_follows_the_label_shift():
    # 3 prompt tokens masked, 5 answer tokens: all 5 are predicted targets.
    assert n_predicted([-100, -100, -100, 4, 1, 5, 9, 2]) == 5
    # Nothing masked: label 0 has no predecessor, so 7 of 8.
    assert n_predicted([3, 1, 4, 1, 5, 9, 2, 6]) == 7


def test_pooled_loss_is_the_per_token_mean():
    # Each example's loss is the mean NLL over its predicted tokens.
    a = ([-100, -100, 7, 7], [1.0, 3.0])            # mean 2.0
    b = ([-100, 7, 7, 7, 7], [1.0, 1.0, 1.0, 1.0])  # mean 1.0
    flat = sum(a[1] + b[1]) / 6                     # 8 / 6
    pooled = sum(sum(n) / len(n) * n_predicted(lab) for lab, n in (a, b))
    assert pooled / (n_predicted(a[0]) + n_predicted(b[0])) == pytest.approx(flat)
    # the old weight, scored-labels minus one, gives (2*1 + 1*3) / 4 = 1.25


def test_pick_rows_defaults_to_all():
    rows = list(range(49))
    assert pick_rows(rows) == rows
    assert pick_rows(rows, 100) == rows


def test_pick_rows_samples_across_the_file_reproducibly():
    rows = list(range(49))
    s = pick_rows(rows, 30)
    assert s == pick_rows(rows, 30) == sorted(s)    # same sample, file order
    assert len(set(s)) == 30
    assert max(s) >= 30                              # not just the head


# --- Ollama cosine: the HTTP call is stubbed, no network ------------------

def test_ollama_unreachable_at_start_skips_cosine_for_the_whole_run(monkeypatch, capsys):
    calls = []

    def refuse(req, timeout):
        calls.append(req)
        raise urllib.error.URLError(ConnectionRefusedError("refused"))

    monkeypatch.setattr(scoring, "_EMBED_OK", None)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    assert scoring.embed_cosine("a", "b") is None
    assert scoring.embed_cosine("c", "d") is None
    assert len(calls) == 1                 # tried once, not once per row
    assert "skipped for the whole run" in capsys.readouterr().out


def test_ollama_failing_after_it_worked_raises(monkeypatch):
    # One timeout used to drop cosine for every later row, silently.
    replies = [b'{"embedding": [1.0, 0.0]}', b'{"embedding": [2.0, 0.0]}']

    def flaky(req, timeout):
        if replies:
            return io.BytesIO(replies.pop())
        raise TimeoutError("timed out")

    monkeypatch.setattr(scoring, "_EMBED_OK", None)
    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    assert scoring.embed_cosine("a", "b") == pytest.approx(1.0)
    with pytest.raises(TimeoutError):
        scoring.embed_cosine("c", "d")
