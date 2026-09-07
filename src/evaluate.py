"""Accuracy evaluation: base model vs adapter, on held-out questions.

    python src/evaluate.py --base Qwen/Qwen2.5-3B-Instruct
    python src/evaluate.py --base Qwen/Qwen2.5-3B-Instruct \
                           --adapter outputs/qwen3b-handbook-lora

The point of this file is to make "did it work?" answerable with numbers
rather than vibes. Three families of metric, because no single one is
enough:

  1. PERPLEXITY on held-out pages
     Cheap and objective. Falling perplexity means the model finds the
     target answers more likely. It does NOT prove the answers got
     better -- a model can memorise register while saying nothing.

  2. LEXICAL OVERLAP against the reference answer
     Token F1 and ROUGE-L. Crude, but it catches the failure where the
     model drifts off-topic entirely.

  3. FORGETTING CHECK on general prompts
     The one people skip. A fine-tune that improves your task and
     degrades everything else is usually a bad trade, and you cannot see
     it if you only measure your own task.

Run it on the BASE model first, before training anything. A number with
nothing to compare against is not a result.
"""
import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# --- Verifiable general knowledge: AUTO-GRADED ---------------------------
#
# Every item has an objectively checkable answer, so regression is a NUMBER
# rather than something you have to notice by reading.
#
# This exists because the first tuned model scored +42% token F1 and +80%
# ROUGE-L while answering "17 * 24 = 388". Perplexity, F1 and ROUGE all
# said the model improved. Only a check with a right answer disagreed.
#
# Each entry is (prompt, [accepted substrings]) matched case-insensitively.
GENERAL_CHECKS = [
    # PAIRED PHRASINGS. Same question, different format instruction.
    #
    # The 3-epoch model answered "17 * 24? Show your working" with a markdown
    # link; the 1-epoch model answered 388 (wrong). Asked to "give just the
    # number" it answers 408 correctly -- so arithmetic was never the problem.
    # What the fine-tune damaged is instruction-following when the requested
    # format conflicts with the trained register.
    #
    # Keeping both phrasings is what makes that visible instead of hiding it
    # behind an easier prompt.
    ("What is 17 * 24? Give just the number.",            ["408"]),
    ("What is 17 * 24? Show your working.",               ["408"]),
    ("What is 13 * 13? Give just the number.",            ["169"]),
    ("What is 13 * 13? Explain step by step.",            ["169"]),
    ("What is 100 divided by 4? Give just the number.",   ["25"]),
    ("What is 2 to the power of 10? Just the number.",    ["1024", "1,024"]),
    ("What is the capital of Australia?",                 ["canberra"]),
    ("What is the capital of Japan?",                     ["tokyo"]),
    ("Translate 'good morning' into French.",             ["bonjour"]),
    ("Translate 'thank you' into Spanish.",               ["gracias"]),
    ("In what year did the Second World War end?",        ["1945"]),
    ("What is the chemical symbol for gold?",             ["au"]),
    ("How many continents are there on Earth?",           ["seven", "7"]),
    ("What is the largest planet in our solar system?",   ["jupiter"]),
]

# --- Open-ended: printed for reading, not scored -------------------------
# Catches degradation that has no single right answer -- repetition loops,
# format collapse, tone drift.
GENERAL_OPEN = [
    "Write a haiku about the sea.",
    "Summarise photosynthesis in two sentences.",
    "Explain gravity to a six-year-old.",
]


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
        prev = 0
        for j, y in enumerate(b, 1):
            prev, dp[j] = dp[j], dp[j - 1] + 1 if x == y else max(dp[j], dp[j - 1])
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


# --- semantic similarity via the local embedding model -------------------
#
# Lexical overlap cannot recognise a correct answer phrased differently:
# "Postgres never updates in place" and "an UPDATE writes a new tuple and
# marks the old one dead" mean the same and share almost no tokens.
# Embedding cosine closes that blind spot.
#
# Uses nomic-embed-text through Ollama -- no extra GPU memory, since it
# runs in a separate process. Degrades gracefully if Ollama is not up.

_EMBED_OK = None          # None = untested, True/False after first attempt


def ollama_embed(text: str, model: str = "nomic-embed-text"):
    global _EMBED_OK
    if _EMBED_OK is False:
        return None
    try:
        import urllib.request

        payload = json.dumps({"model": model, "prompt": text}).encode()
        req = urllib.request.Request(
            "http://localhost:11434/api/embeddings", data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            vec = json.loads(r.read())["embedding"]
        _EMBED_OK = True
        return vec
    except Exception:
        if _EMBED_OK is None:
            print("      (ollama embeddings unavailable -- skipping cosine)")
        _EMBED_OK = False
        return None


def cosine(a, b) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def embed_cosine(pred: str, ref: str):
    """Semantic similarity. Returns None if the embedder is unavailable."""
    pv, rv = ollama_embed(pred), ollama_embed(ref)
    if pv is None or rv is None:
        return None
    return cosine(pv, rv)


def grade(answer: str, accepted) -> bool:
    """Auto-grade: does the answer contain any accepted form?

    Deliberately lenient on formatting and strict on content -- the point
    is to catch a WRONG value, not to police phrasing.
    """
    a = answer.lower()
    return any(x.lower() in a for x in accepted)


def load_model(base: str, adapter: str | None, four_bit: bool):
    kwargs = {"device_map": {"": 0}}
    if four_bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    else:
        kwargs["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        print(f"  adapter loaded: {adapter}")
    model.eval()
    return model


def build_scored(tok, rows, max_len=1024):
    """Tokenise each example and mask everything except the answer.

    Scoring the whole chat-templated sequence charges the model for failing
    to predict its own system prompt and the user's question -- text it
    cannot anticipate. On this dataset roughly half of every example is
    prompt, and including it inflated perplexity from ~89 to ~407.
    """
    out = []
    for r in rows:
        msgs = r["messages"]
        full = tok.apply_chat_template(msgs, tokenize=False)
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False,
                                         add_generation_prompt=True)
        ids = tok(full, return_tensors="pt", truncation=True, max_length=max_len)
        n_prompt = len(tok(prompt)["input_ids"])
        labels = ids["input_ids"].clone()
        labels[:, :n_prompt] = -100          # -100 is ignored by the loss
        if int((labels != -100).sum()) < 2:
            continue
        out.append((ids, labels))
    return out


@torch.no_grad()
def perplexity(model, scored):
    """Token-weighted perplexity over ASSISTANT tokens only."""
    nll, n_tok = 0.0, 0
    for ids, labels in scored:
        ids = {k: v.to("cuda") for k, v in ids.items()}
        lab = labels.to("cuda")
        out = model(**ids, labels=lab)
        n = int((lab != -100).sum()) - 1     # loss averages over n-1 shifts
        if n <= 0:
            continue
        nll += out.loss.float().item() * n
        n_tok += n
    return math.exp(nll / n_tok) if n_tok else float("nan")


@torch.no_grad()
def generate(model, tok, prompt, max_new=180, with_trunc=False):
    """Greedy decode. Optionally reports whether the budget ran out.

    The truncation flag matters more than it looks. A verbose model asked
    to "show your working" can be cut off mid-sentence before it ever
    states an answer -- and a substring grader then scores that identically
    to a model that finished and was WRONG.

    Measured here: base Qwen scored 12/14 and the tuned model 13/14, which
    reads as the fine-tune improving general ability. In fact base got
    NOTHING wrong -- it was truncated twice mid-explanation -- while the
    tuned model produced the only incorrect answer in the set (388 for
    17 x 24) and scored higher because its learned terseness fits the
    budget. The metric rewarded brevity and called it accuracy.
    """
    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    new = out[0][ids["input_ids"].shape[-1]:]
    # Hit the cap without emitting a stop token => the answer was cut off.
    truncated = (len(new) >= max_new
                 and int(new[-1]) not in (tok.eos_token_id, tok.pad_token_id))
    txt = tok.decode(new, skip_special_tokens=True).strip()
    return (txt, truncated) if with_trunc else txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--four-bit", action="store_true", default=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tag = "tuned" if args.adapter else "base"
    out_path = Path(args.out or f"eval/eval_{tag}.json")

    tok = AutoTokenizer.from_pretrained(args.base)
    rows = [json.loads(l) for l in
            Path(args.val).read_text(encoding="utf8").splitlines()][:args.n]
    print(f"model : {args.base}  ({tag})")
    print(f"eval  : {len(rows)} held-out questions\n")

    model = load_model(args.base, args.adapter, args.four_bit)

    # 1. perplexity
    print("[1/3] perplexity (assistant tokens only)…", flush=True)
    scored = build_scored(tok, rows)
    n_scored = sum(int((lab != -100).sum()) for _, lab in scored)
    t0 = time.time()
    ppl = perplexity(model, scored)
    print(f"      scored {n_scored} tokens across {len(scored)} examples "
          f"in {time.time()-t0:.1f}s")
    print(f"      perplexity = {ppl:.4f}\n")

    # 2. lexical overlap -- the slow part, so report progress per item.
    # Silence here is why "is anything running?" gets asked.
    print(f"[2/3] generating {len(rows)} answers…", flush=True)
    f1s, rls, cos, samples = [], [], [], []
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        q = next(m["content"] for m in r["messages"] if m["role"] == "user")
        ref = next(m["content"] for m in r["messages"] if m["role"] == "assistant")
        pred = generate(model, tok, q)
        f1s.append(token_f1(pred, ref))
        rls.append(rouge_l(pred, ref))
        c = embed_cosine(pred, ref)          # None if ollama is not running
        if c is not None:
            cos.append(c)
        if len(samples) < 3:
            samples.append({"q": q, "ref": ref, "pred": pred,
                            "f1": round(f1s[-1], 3)})
        elapsed = time.time() - t0
        eta = elapsed / i * (len(rows) - i)
        cs = f" cos={c:.3f}" if c is not None else ""
        print(f"      {i:>3}/{len(rows)}  f1={f1s[-1]:.3f}{cs}  "
              f"{elapsed:5.1f}s elapsed, ~{eta:4.0f}s left  | {q[:40]}",
              flush=True)
    mean_cos = sum(cos) / len(cos) if cos else None
    print(f"\n      token F1 (mean) = {sum(f1s)/len(f1s):.4f}")
    print(f"      ROUGE-L  (mean) = {sum(rls)/len(rls):.4f}")
    if mean_cos is not None:
        print(f"      embed cosine    = {mean_cos:.4f}   (semantic, "
              f"catches correct answers phrased differently)")
    print()

    # 3. general ability -- auto-graded, then open-ended for reading.
    print(f"[3/3] general ability: {len(GENERAL_CHECKS)} graded + "
          f"{len(GENERAL_OPEN)} open…", flush=True)
    # 320, not 80. At 80 the base model was cut off mid-explanation on
    # every "show your working" prompt and scored FAIL without ever having
    # stated an answer -- which made a terser model look more accurate
    # rather than merely shorter. The budget must fit the most verbose
    # model being compared, or the metric is measuring brevity.
    checks, n_ok, n_trunc = [], 0, 0
    for prompt, accepted in GENERAL_CHECKS:
        ans, trunc = generate(model, tok, prompt, max_new=320, with_trunc=True)
        ok = grade(ans, accepted)
        n_ok += ok
        n_trunc += (trunc and not ok)
        checks.append({"prompt": prompt, "accepted": accepted,
                       "answer": ans, "correct": ok, "truncated": trunc})
        # TRUNC is not FAIL. An unfinished answer is unscoreable, not wrong,
        # and collapsing the two produced a backwards result here.
        label = "PASS" if ok else ("TRUNC" if trunc else "FAIL")
        print("      %-5s %-44s -> %r" % (label, prompt[:42], ans[:44]),
              flush=True)
    acc = n_ok / len(GENERAL_CHECKS)
    n_wrong = len(GENERAL_CHECKS) - n_ok - n_trunc
    print()
    print("      general accuracy = %d/%d (%.0f%%)   <- the forgetting number"
          % (n_ok, len(GENERAL_CHECKS), 100 * acc))
    print("      genuinely WRONG = %d, unfinished = %d" % (n_wrong, n_trunc))
    if n_trunc:
        print("      unfinished answers are unscoreable, NOT wrong -- raise "
              "max_new before comparing")
    print()

    general = []
    for p in GENERAL_OPEN:
        ans = generate(model, tok, p, max_new=80)
        general.append({"prompt": p, "answer": ans})
        print(f"      {p[:42]:44s} -> {ans[:52]!r}")

    result = {
        "model": args.base, "adapter": args.adapter, "tag": tag,
        "n_eval": len(rows),
        "perplexity": round(ppl, 4),
        "token_f1": round(sum(f1s) / len(f1s), 4),
        "rouge_l": round(sum(rls) / len(rls), 4),
        "embed_cosine": round(mean_cos, 4) if mean_cos is not None else None,
        "general_accuracy": round(acc, 4),
        "general_correct": n_ok,
        "general_truncated": n_trunc,
        "general_wrong": n_wrong,
        "general_total": len(GENERAL_CHECKS),
        "samples": samples,
        "general_checks": checks,
        "general_open": general,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                        encoding="utf8")
    print(f"\nwritten: {out_path}")

    other = Path(f"eval/eval_{'base' if args.adapter else 'tuned'}.json")
    if other.exists():
        o = json.loads(other.read_text(encoding="utf8"))
        b, t = (o, result) if args.adapter else (result, o)
        print("\n" + "=" * 62)
        print(f"{'metric':18} {'base':>10} {'tuned':>10} {'change':>12}")
        print("-" * 62)
        for k, lower_better in (("perplexity", True), ("token_f1", False),
                                ("rouge_l", False), ("embed_cosine", False),
                                ("general_accuracy", False)):
            if b.get(k) is None or t.get(k) is None:
                continue
            d = 100 * (t[k] / b[k] - 1) if b[k] else 0
            good = (d < 0) if lower_better else (d >= 0)
            print(f"{k:18} {b[k]:>10.4f} {t[k]:>10.4f} "
                  f"{d:>+10.2f}% {'OK' if good else 'REGRESSED'}")

        # The verdict must not be a row in a table -- a task win that costs
        # general ability is a bad trade, and it is easy to miss in a list
        # of green ticks.
        bg, tg = b.get("general_accuracy"), t.get("general_accuracy")
        if bg is not None and tg is not None:
            print()
            if tg < bg:
                print(f"  ** GENERAL ABILITY REGRESSED: {bg:.0%} -> {tg:.0%} **")
                print("  Task metrics improving while this falls is a BAD TRADE.")
                print("  Check general_checks in the tuned JSON for what broke.")
            elif tg == bg:
                print(f"  general ability held at {tg:.0%} -- no measured forgetting")
            else:
                print(f"  general ability improved {bg:.0%} -> {tg:.0%}")
        print("\n  Also read general_open in both files: repetition loops and")
        print("  format collapse have no right answer and will not show above.")


if __name__ == "__main__":
    main()
