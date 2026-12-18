# Evaluation metrics — the complete map

> **No single metric is sufficient, and every one of them lies in a specific
> way.** The skill is not knowing the formulas; it is knowing each metric's
> failure mode, so you can pick a set whose blind spots do not overlap.

This is the reference for `src/evaluate.py` and for deciding what to add to it.

---

## 0 · The one rule

**Measure the base model first.** A number with nothing to compare against is
not a result. Every metric below is only meaningful as a *delta* against a
baseline you recorded before you changed anything.

---

## 1 · Intrinsic / language modelling

Measured directly from the model's probabilities. No generation needed, so
they're cheap and deterministic.

| Metric | Is | Range |
|---|---|---|
| **Cross-entropy loss** | Mean negative log-likelihood per token | 0 → ∞, lower better |
| **Perplexity** | `exp(loss)` — "effective branching factor" | 1 → ∞, lower better |
| **Bits per byte / per char** | Loss normalised by *bytes*, not tokens | lower better |

**Perplexity of 10 means the model is as uncertain as if choosing uniformly
among 10 tokens** at each step.

> **When perplexity lies — and it lies often:**
>
> - **It is not comparable across tokenizers.** A model with a bigger vocabulary
>   has fewer, more informative tokens and a mechanically different perplexity.
>   Comparing Llama's ppl to Qwen's is meaningless. **Bits-per-byte fixes this**
>   by normalising to raw bytes.
> - **It rewards memorisation.** A model that memorised the eval set has superb
>   perplexity and no ability.
> - **It does not measure usefulness.** A model can assign high probability to
>   the reference answer and still produce rambling text at generation time,
>   because perplexity is scored under *teacher forcing* — it never sees its own
>   outputs.
>
> **Where it is genuinely valid: comparing the same model at different
> precisions.** That's why `benchmark_quant.py` uses it — any rise is
> quantization damage and nothing else.

---

## 2 · Lexical overlap

Compare generated text to a reference by counting shared tokens.

| Metric | Measures | Notes |
|---|---|---|
| **Exact match (EM)** | Identical after normalisation | Brutal; only for short factual answers |
| **Token F1** | Harmonic mean of precision/recall on token overlap | The standard QA metric |
| **BLEU** | n-gram *precision* + brevity penalty | Built for translation; **precision-oriented** |
| **ROUGE-1/2** | n-gram *recall* | Built for summarisation |
| **ROUGE-L** | Longest common subsequence F-measure | Order-sensitive without requiring contiguity |
| **METEOR** | Overlap with stemming and synonyms | Closer to human judgement than BLEU |
| **chrF** | Character n-gram F-score | Robust for morphologically rich languages |
| **Edit distance** | Insert/delete/substitute count | Good for structured output |

> **The failure mode is identical for all of them: they cannot recognise a
> correct answer phrased differently.** "Postgres never updates in place" and
> "an UPDATE writes a new tuple and marks the old dead" mean the same thing and
> share almost no tokens.
>
> **So treat lexical scores as a floor, not a grade.** A near-zero F1 means the
> model went off-topic — genuinely useful. A middling F1 means nothing at all.
> `evaluate.py` includes them for exactly that reason: to catch drift, not to
> rank quality.

---

## 3 · Semantic similarity

Fixes lexical overlap's blindness by comparing *meaning* through embeddings.

| Metric | How |
|---|---|
| **BERTScore** | Token embeddings from a pretrained encoder, greedily matched |
| **Embedding cosine** | Cosine between sentence embeddings of prediction and reference |
| **MoverScore** | Earth-mover's distance between embedding distributions |
| **BLEURT** | A model *trained* to predict human judgements |

**You have `nomic-embed-text` locally**, so embedding cosine costs nothing extra;
`evaluate.py` computes it through Ollama. If Ollama is down at the start it skips cosine
for the whole run; if Ollama fails partway it stops, so the mean never covers only some rows.

> **How these lie:** they reward *topical* similarity, not correctness. "Use
> optimistic locking" and "use pessimistic locking" are semantically adjacent
> and score highly against each other — while being opposite advice. **Semantic
> metrics cannot detect a confidently wrong answer**, which is the failure mode
> that matters most.

---

## 4 · Model-as-judge

Use a strong LLM to grade outputs. Currently the best proxy for human judgement
on open-ended generation.

| Mode | How | Use when |
|---|---|---|
| **Pointwise** | "Score this 1–5 on accuracy" | Absolute quality tracking |
| **Pairwise** | "Which is better, A or B?" | **More reliable** — comparison beats absolute scoring |
| **Rubric / G-Eval** | Score against explicit written criteria | Reproducible, auditable |
| **Reference-based** | Judge given the gold answer too | Much more reliable than reference-free |

> **The known biases, and you must control for them:**
>
> - **Position bias** — judges favour whichever answer came first. **Always run
>   both orderings and average.**
> - **Length bias** — longer answers score higher regardless of quality.
> - **Self-preference** — a model rates its own family's outputs higher.
> - **Sycophancy** — asserting an answer is correct makes the judge agree.
>
> **Pairwise with randomised order and a written rubric is the setup that
> survives scrutiny.** Pointwise scoring without a rubric is barely better than
> guessing.

---

## 5 · Task-specific

| Domain | Metric |
|---|---|
| Code | **pass@k** — fraction where ≥1 of k samples passes tests |
| SQL | **Execution accuracy** — does running it give the right rows |
| Extraction | Field-level precision/recall |
| Classification | Accuracy, macro-F1, AUC-ROC |
| Multiple choice | Accuracy (MMLU-style) |
| Math | Final-answer exact match |

> **`pass@k` is the model for how all task metrics should work: execute the
> output and check the result.** It cannot be gamed by phrasing. Where your task
> permits an executable check, use it and ignore every text-similarity metric.

---

## 6 · RAG-specific

RAG has two failure points — retrieval and generation — and you must measure
them separately or you cannot tell which broke.

| Metric | Measures |
|---|---|
| **Context recall** | Did retrieval fetch the needed information? |
| **Context precision** | How much retrieved context was actually relevant? |
| **Faithfulness / groundedness** | Is every claim supported by the context? |
| **Answer relevance** | Does the answer address the question asked? |
| **Hit rate @ k** | Fraction of queries with the gold doc in the top k |
| **MRR / NDCG** | Rank-sensitive retrieval quality |

> **Diagnose in this order: if context recall is low, no amount of prompt
> engineering will help** — the information never reached the model. Teams
> routinely spend weeks tuning prompts for a retrieval bug.
>
> **Faithfulness is the one that catches hallucination**, and it is separable
> from correctness: an answer can be faithful to retrieved context that was
> itself wrong.

---

## 7 · Preference and alignment

| Metric | Measures |
|---|---|
| **Win rate** | % of pairwise comparisons won vs a reference model |
| **Reward model score** | Predicted human preference |
| **Elo / Bradley-Terry** | Rating from many pairwise outcomes |
| **KL from reference** | How far the tuned policy drifted |

> **Reward score is the most gameable number in the field.** A policy optimising
> against a reward model finds outputs that score highly and are useless —
> reward hacking. That is precisely why PPO carries a KL penalty, and why **you
> report win rate against a *held-out* judge**, never the reward model you
> trained against.

---

## 8 · Robustness and regression

**The category people skip, and the one that catches the expensive mistakes.**

| Check | Measures |
|---|---|
| **Catastrophic forgetting** | General ability after task tuning |
| **Standard benchmarks** | MMLU, HellaSwag, ARC, TruthfulQA, GSM8K |
| **Prompt sensitivity** | Variance across paraphrases of the same question |
| **Format adherence** | Does it still emit valid JSON / follow the schema |
| **Contamination check** | Is eval data in the training set |

> **Prompt sensitivity is badly underused.** Ask the same question five ways and
> measure the variance in answers. High variance means the model matched a
> surface pattern rather than learning the concept — and it predicts production
> failure far better than a single-prompt score.
>
> **Contamination is the silent invalidator.** If your eval questions appear in
> training, every number is fiction. This is why `build_dataset.py` splits by
> **page** rather than row.

---

## 9 · Operational

Quality metrics that ignore cost are incomplete.

| Metric | Is |
|---|---|
| **TTFT** | Time to first token — what users perceive as responsiveness |
| **TPOT / inter-token latency** | Time per output token — perceived speed |
| **Throughput** | Tokens/sec aggregate, or requests/sec |
| **VRAM peak** | What fits on the card |
| **Cost per 1k tokens** | The line item |

**TTFT and TPOT are separate experiences.** Low TTFT with slow TPOT feels
responsive then sluggish; the reverse feels broken then fast. Report both.

---

## 10 · Calibration

Does stated confidence match actual accuracy?

| Metric | Is |
|---|---|
| **ECE** | Expected calibration error — gap between confidence and accuracy |
| **Brier score** | Mean squared error of probabilistic predictions |
| **Selective accuracy** | Accuracy when the model is allowed to abstain |

> **Fine-tuning reliably damages calibration.** SFT on confident-sounding
> answers teaches the model to *sound* confident everywhere, including where it
> should not be. If your model will ever abstain or route to a human,
> **measure calibration before and after** — it is one of the clearest
> fine-tuning regressions and almost nobody checks it.

---

## 11 · What `evaluate.py` currently does

| Implemented | Family |
|---|---|
| Perplexity | §1 intrinsic |
| Token F1 | §2 lexical |
| ROUGE-L | §2 lexical |
| Embedding cosine (`nomic-embed-text`) | §3 semantic |
| Forgetting check | §8 robustness |

**Deliberately chosen so their blind spots do not overlap:** perplexity is
teacher-forced and cannot see generation quality; lexical metrics can see
generation but not meaning; embedding cosine sees meaning but not correctness;
the forgetting check sees none of those but catches the regression they are
blind to.

**The obvious next additions, in order of value:**

1. **Pairwise LLM-as-judge** using your local `qwen2.5:7b` — randomised order,
   written rubric
2. **Prompt sensitivity** — same question five ways, report variance
3. **Calibration** — before/after ECE on the held-out set

---

## 12 · Choosing a set

**Pick metrics whose failure modes differ. Three complementary beats six
correlated.**

| Your task | Minimum honest set |
|---|---|
| Style / format fine-tune | Perplexity + LLM-judge pairwise + forgetting |
| Factual QA | Exact match or F1 + faithfulness + contamination check |
| RAG | Context recall + faithfulness + answer relevance |
| Code | pass@k + regression suite |
| Anything shipping | The above **+ TTFT + cost + calibration** |

> **The final check on any evaluation: could a useless model score well?**
>
> A model that echoes the question scores non-trivial ROUGE. A model that
> memorised the eval set has perfect perplexity. A model that always answers
> "it depends, consider the trade-offs" scores decently on a lenient judge.
> **If you cannot name what your metric set would catch that a plausible-but-
> useless model does, the set is not finished.**
