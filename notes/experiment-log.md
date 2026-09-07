# Experiment log

A record of what was done, in the order it happened, and why each decision
was taken. Written as it went rather than reconstructed afterwards, so the
wrong turns are still in it — those are the parts worth reading.

**Hardware:** RTX 5060 Laptop · 8 GB VRAM · Blackwell (sm_120) · 16 GB RAM
**Goal:** fine-tune a model to answer technical interview questions in the
register of a set of handbooks — dense, opinionated, trade-off first.

---

## The headline finding

> **Every task metric improved substantially, and the model got measurably
> worse at something none of those metrics could see.**

| Metric | Base | Tuned (1 epoch) | Change |
|---|---|---|---|
| Perplexity | 197.24 | 20.87 | **−89%** |
| Token F1 | 0.1229 | 0.1748 | **+42%** |
| ROUGE-L | 0.0824 | 0.1483 | **+80%** |
| **`17 × 24`** | showed working | **`= 388`** | **wrong** (it is 408) |

Three green ticks and a model that does arithmetic incorrectly. **The only
thing standing between that and shipping was a five-prompt sanity check that
no metric in the table covers.**

---

## 1 · Gate the hardware before writing anything

**Why first:** Blackwell (`sm_120`) is new enough that PyTorch builds before
CUDA 12.8 have no compiled kernels for it. The failure mode is not a clean
error at import — it surfaces deep inside a training run as *"no kernel image
available"*.

Two gates, because passing the first does not imply the second:

```
gate 1  torch     sm_120 present in get_arch_list()  +  a real bf16 matmul
gate 2  bnb       NF4 forward AND backward with finite gradients
```

`bitsandbytes` compiles its own CUDA kernels, so a working torch tells you
nothing about whether 4-bit will run.

**Result:** torch 2.11.0+cu128, `sm_120` in the arch list, 4-bit compression
measured at exactly 4× (8.00 MB → 2.00 MB on a test layer).

**Why it mattered:** this is a fifteen-minute check that would otherwise have
been discovered forty minutes into a training run.

---

## 2 · Build the dataset — and split it by page

413 Q&A pairs harvested from four handbook repos, which use a consistent
`| Question | What to say |` table convention. That convention *is* a labelled
dataset.

**The one decision that determines whether any later number is real:**

> **Split by page, not by row.**

Two questions from the same page share vocabulary, framing, and often the
underlying answer. A random row split puts near-duplicates on both sides,
leaks the eval into training, and flatters every subsequent metric.

**8 whole pages held out → 364 train / 49 val.**

Median example: **92 tokens**. Short — which later made each run cheap enough
to iterate on.

---

## 3 · The bug hunt (four bugs, zero training runs spent)

### 3.1 — Perplexity was measuring the wrong tokens

First benchmark produced perplexity of **293** for a 3B model on English
prose. That is not plausible; typical is 5–20.

Isolation test, three conditions on one model:

```
plain prose                  6.44     <- the function itself is CORRECT
chat-templated, full        225.40    <- what was being measured
chat-templated, answer only  88.63    <- the honest number
```

**The bug:** 46 of 82 tokens were the system prompt and the user's question.
The model was being charged for failing to predict text it cannot possibly
anticipate. More than half of every measurement was noise.

**Why the isolation test mattered:** 6.44 on prose proved the *function* was
right, which meant the *labels* were wrong. Without that split, the obvious
move is to rewrite working code.

### 3.2, 3.3, 3.4 — Silent offload, contaminated memory, untimed warm-up

- `device_map` spilled fp32 to system RAM, so a run reported **11.5 GB of
  "VRAM" on an 8 GB card**. Those throughput numbers were measuring PCIe.
- Freeing a model inside a helper deleted the *parameter*, not the caller's
  reference — so each precision measured the previous one's leftovers.
- The first `generate()` pays kernel autotuning; timing it measures that.

### 3.5 — The same bug, twice

After fixing the masking in the benchmark and writing a long docstring about
it, **the identical code was still sitting in `evaluate.py`** — the file the
baseline depended on.

The tell was unambiguous: the reported **406.8583** was byte-identical to the
`nf4+dq` row from the earlier buggy benchmark. Same config, same broken
computation, same number.

> **Lesson: fixing a bug is not finishing it. Grep for the pattern elsewhere.**

---

## 4 · The smoke test — validate without training

`--smoke` runs the entire path — 4-bit load, LoRA attach, dataset, trainer
construction — and stops **before** the optimiser step.

It caught two bugs immediately:

| Bug | Would it have crashed? |
|---|---|
| `warmup_ratio` removed in transformers 5.x | Yes — instantly |
| `assistant_only_loss` defaulting to `False` | **No** |

The second is the dangerous one:

```
default              89 of 89 tokens supervised
assistant_only_loss  42 of 89 tokens supervised   <- correct
```

Nothing errors. Loss falls. The run looks healthy — and half the model's
capacity goes into learning to generate the question it was asked.

**Sixty seconds of smoke test, two bugs, zero wasted runs.**

---

## 5 · Run 1 — three epochs

```
train_loss   5.192 -> 1.553    (falling hard)
eval_loss    2.992 -> 3.019 -> 3.340    (RISING every epoch)
```

| | Base | 3-epoch |
|---|---|---|
| Perplexity | 197.24 | 29.77 (−85%) |
| Token F1 | 0.1229 | 0.1618 (+32%) |
| ROUGE-L | 0.0824 | 0.1256 (+52%) |

**The summary table said clear win. The training log said memorisation.**
Train loss fell 70% while validation loss rose every single epoch.

Implied validation perplexity per checkpoint:

| Epoch | Val perplexity |
|---|---|
| 1 | **19.9** ← best |
| 2 | 20.5 |
| 3 | **28.2** ← what was shipped |

Two compounding mistakes: the run shipped its *final* state rather than its
*best*, and `save_total_limit: 2` had already deleted the epoch-1 checkpoint.
**The best model was destroyed by a config default.**

### And the forgetting check found real damage

| Prompt | Base | 3-epoch |
|---|---|---|
| Haiku | proper haiku | `Waves kiss the shore, then go / Waves kiss the shore, th` — repetition loop |
| `17 × 24` | showed working | **`[Expanded form](expanded-form.html)`** |

The maths answer became a **markdown link**. The model absorbed the handbook's
markdown register so completely that it applied it to arithmetic. Textbook
format collapse — and entirely invisible to perplexity, F1 and ROUGE.

---

## 6 · Run 2 — one epoch

Three changes, each traceable to evidence from run 1:

| Change | Evidence |
|---|---|
| `epochs: 3 → 1` | eval_loss rose every epoch |
| `save_total_limit: 2 → None` | it deleted the best checkpoint |
| `load_best_model_at_end=True` | run 1 shipped its worst state |

Run 1's adapter was preserved as `outputs/qwen3b-3epoch-overfit` — keeping the
control is what makes this a comparison rather than a redo.

| | Base | 3-epoch | **1-epoch** |
|---|---|---|---|
| Perplexity | 197.24 | 29.77 | **20.87** |
| Token F1 | 0.1229 | 0.1618 | **0.1748** |
| ROUGE-L | 0.0824 | 0.1256 | **0.1483** |

**One third of the training produced a strictly better model on all three
metrics.** Overfitting diagnosis confirmed. Format collapse gone — the haiku
is a haiku again, the markdown link is gone.

### But the damage only changed shape

```
17 × 24 = 388 — I worked it out on my fingers and toes.
```

**17 × 24 = 408.** The model is confidently wrong, and has acquired a
conversational flourish that appears nowhere in the training data.

| Run | How general ability broke |
|---|---|
| 3 epochs | Format collapse — markdown links, repetition loops |
| 1 epoch | **Confident arithmetic failure** |

Arguably worse, because it is *plausible*. A markdown link where a number
should be is obviously broken; `388` is not.

---

## 7 · What the run changed about the evaluation

The failure was found by *reading five answers*. That is luck, not method. So
the eval was rebuilt around it:

| Added | Catches |
|---|---|
| **14 auto-graded checks** (7 paired phrasings) with verifiable answers | A wrong value, as a number — no reading required |
| **Embedding cosine** (`nomic-embed-text` via Ollama) | Correct answers phrased differently, which F1 cannot see |
| **`general_accuracy`** surfaced in the comparison | Regression called out explicitly, not buried in green ticks |
| **Open-ended prompts kept separate** | Repetition loops and tone drift, which have no right answer |

The comparison now prints a warning rather than a row when general ability
falls — because a bad trade is easy to miss in a list of ticks.

---

## 8 · Run 3 — and a confound I introduced myself

Same config as run 2, re-run after the new metrics were added. The training was
statistically identical:

| | Run 2 | Run 3 |
|---|---|---|
| Final train loss | 3.1469 | 3.1486 |
| eval_loss | 3.020 | 3.022 |
| Perplexity | 20.87 | 20.92 |
| Wall clock | 615.6s | **206.6s** |

Same seed, same config, same model to within noise. The 3× speed difference is
thermal, not algorithmic — which is its own reminder that **wall-clock numbers
from a laptop are not measurements.**

Full result against base:

| Metric | Base | Run 3 | Change |
|---|---|---|---|
| Perplexity | 197.24 | 20.92 | −89.4% |
| Token F1 | 0.1229 | 0.1886 | +53.5% |
| ROUGE-L | 0.0824 | 0.1516 | +84.0% |
| Embedding cosine | — | 0.6421 | no baseline |
| **General accuracy** | 12/12 | **12/12** | **0.00%** |

`17 × 24` now answers **408**. Correct. After run 2 answered 388.

### Except I had changed the question

| | Run 2 prompt | Run 3 prompt |
|---|---|---|
| Text | `What is 17 * 24?` **`Show your working.`** | `What is 17 * 24?` **`Give just the number.`** |
| Answer | `388` ✗ | `408` ✓ |

When the graded check set was built, that prompt was rewritten. **The model did
not improve — the test got easier.** Two near-identical models, two different
questions, and the difference was credited to the model.

This is the same class of error as the masking bug: a number that looked like a
result and was actually an artefact of how it was measured. It is worth noting
that it took the shape of *good* news, which is exactly why it nearly passed.

### What it actually reveals

`17 × 24 = 408` when asked plainly. The arithmetic was never damaged. What the
fine-tune damaged is **instruction-following when the requested format conflicts
with the trained register** — asked to "show your working", the model reaches for
the handbook voice it was trained into and the reasoning collapses with it.

| Run | Under `show your working` |
|---|---|
| 3 epochs | `[Expanded form](expanded-form.html)` — a markdown link |
| 1 epoch | `388` — confidently wrong |
| 1 epoch, asked plainly | `408` — correct |

That is a sharper finding than "fine-tuning broke arithmetic", and it only
became visible because the prompt changed by accident.

### The fix: paired phrasings

The check set now asks each arithmetic question **twice** — once plainly, once
demanding worked reasoning — and the pair is kept adjacent so a divergence is
visible in the printout rather than averaged away. **14 checks, 7 pairs.**

A metric set that can be made to look better by rewording a prompt is not
measuring the model. Holding the wording fixed across runs is not pedantry; it
is the entire basis of comparison.

### One gap left open

`eval_base.json` has `embed_cosine: null` — Ollama was not running when the
baseline was scored, and the comparison silently omits the row rather than
claiming a change. Correct behaviour, but it means **the cosine figure has no
baseline** and 0.6421 is currently uninterpretable. Re-scoring the base fixes it.

---

## 9 · What this cost

| | |
|---|---|
| Training runs | **3** |
| GPU time | ~32 minutes (17.7 + 10.3 + 3.4) |
| Peak VRAM | **3.51 GB** of 8 GB |
| Bugs found before training | **6** |
| Bugs found by training | **1** (overfitting) |

**Six of seven bugs were caught without spending a single training run.** The
gate script, the isolation test and the smoke test paid for themselves several
times over.

---

## 10 · What I would tell someone starting this

1. **Gate the hardware first.** Two gates, not one — torch and bitsandbytes
   compile separately.
2. **Split by page, not by row.** Everything downstream is fiction otherwise.
3. **Check what fraction of tokens you are supervising.** `89 of 89` and
   `42 of 89` look identical in a loss curve.
4. **A metric that cannot go down is not measuring anything.** Perplexity, F1
   and ROUGE all improved while the model broke.
5. **Read the eval_loss trajectory, not the final number.** Rising eval loss
   with falling train loss is the whole diagnosis.
6. **Keep every checkpoint.** A default deleted the best model here.
7. **Fixing a bug is not finishing it.** The same broken function was in two
   files.
8. **Never change a prompt between runs you intend to compare.** Rewording one
   check turned an unchanged model into an apparent fix.
9. **Audit the good news too.** Every bug here that survived longest was one
   whose output looked like success.

---

## 11 · Open questions

- **Does the format-conflict failure survive a lower learning rate?** Next
  lever is `2e-4 → 1e-4`, scored on the paired phrasings. If the plain prompt
  stays correct and the "show your working" prompt stays wrong, the cause is the
  register in the data, not the schedule.
- **Re-score the base with Ollama running** so `embed_cosine` has a baseline.
- **Where is the LoRA rank saturation point?** r ∈ {2,4,8,16,32,64} is six
  runs, about an hour.
- **How little data is enough?** 50 / 100 / 200 / 364 tests whether "a
  thousand good examples" holds at this scale.
- **Would RAG beat this outright?** Same questions, same base model, retrieval
  over the same pages. Needs no training at all, and it is the comparison the
  whole field argues about.
- **Is `int8` perplexity genuinely lower than `bf16`?** Measured twice at
  −6.5%. Quantization cannot improve a model, so something in that path is
  still not understood.
