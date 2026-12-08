"""Pure scoring helpers for evaluate.py.

Kept apart from the model code on purpose: nothing here imports torch or
transformers, so tests/ can check every metric on a CPU-only machine in
seconds -- and a metric that has never been checked against a worked
example is how this project kept producing good news that was not true.
"""
import random
import re
from collections import Counter


def tokenize_words(s: str):
    return re.findall(r"[a-z0-9']+", s.lower())


def token_f1(pred: str, ref: str) -> float:
    p, r = Counter(tokenize_words(pred)), Counter(tokenize_words(ref))
    if not p or not r:
        return 0.0
    overlap = sum((p & r).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * prec * rec / (prec + rec)


def lcs_len(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0                         # dp[j-1] of the PREVIOUS row
        for j, y in enumerate(b, 1):
            # A match extends the previous row's diagonal. dp[j-1] has
            # already been overwritten with this row's value, so using it
            # lets one token match twice and LCS can exceed len(pred).
            prev, dp[j] = dp[j], prev + 1 if x == y else max(dp[j], dp[j - 1])
    return dp[len(b)]


def rouge_l(pred: str, ref: str) -> float:
    p, r = tokenize_words(pred), tokenize_words(ref)
    if not p or not r:
        return 0.0
    l = lcs_len(p, r)
    if l == 0:
        return 0.0
    prec, rec = l / len(p), l / len(r)
    return 2 * prec * rec / (prec + rec)


def grade(answer: str, accepted) -> bool:
    """Auto-grade: does the answer contain any accepted form?

    Deliberately lenient on formatting and strict on content -- the point
    is to catch a WRONG value, not to police phrasing.

    Whole tokens only. A plain substring test passed "au" inside "because",
    "25" inside "250" and "7" inside "17", so a wrong answer could score
    as right. A number must not sit inside a longer one either: "25" does
    not match "0.25" or "1,025".
    """
    return any(re.search(r"(?<!\w)(?<!\d[.,])" + re.escape(x) + r"(?!\w)(?![.,]\d)",
                         answer, re.IGNORECASE)
               for x in accepted)


def n_predicted(labels) -> int:
    """How many tokens a Hugging Face causal-LM loss averages over.

    The loss shifts by one -- position t predicts label t+1 -- so label 0
    is never a target and every later label that is not -100 is. With the
    prompt masked, label 0 is already -100, so this is ALL the answer
    tokens, not one fewer. Weighting each example's mean loss by this
    count makes the pooled perplexity a true per-token average.
    """
    return sum(1 for x in labels[1:] if x != -100)


def pick_rows(rows, limit=None, seed=17):
    """All rows, or a seeded random sample of `limit` of them in file order.

    Never the first N: val.jsonl is grouped by page, so its head is a few
    pages only -- the first 30 of 49 rows covered 5 of the 8 held-out
    pages and none of the other 3. The fixed seed gives base and tuned
    the same sample.
    """
    if not limit or limit >= len(rows):
        return rows
    return [rows[i] for i in sorted(random.Random(seed).sample(range(len(rows)), limit))]
