# llm-finetune-lab

QLoRA fine-tuning on a single 8 GB consumer GPU, with the evaluation that
makes the result mean something.

## At a glance

- **Goal:** tell whether a fine-tune actually helped. It is for someone fine-tuning a model on a
  consumer GPU who needs more than a falling loss curve.
- **Result:** Qwen2.5-3B-Instruct, QLoRA, one epoch on 364 question-answer pairs. Perplexity
  188.3 → 22.2, ROUGE-L 0.081 → 0.131, token F1 0.124 → 0.188, embedding cosine flat at 0.628,
  general checks 14 → 13 of 14. Measured on 49 pairs from 8 pages the model never trained on,
  but those 49 pairs also picked the number of epochs (see *Evaluation*).
- **Conclusion:** the model learned the handbooks' answer style, not more meaning: the wording
  scores rose and the meaning score did not move. One general skill regressed: asked to show
  its working, it now says 17 × 24 = 388.
- **Status:** finished. Next: a separate test split (needs a GPU retrain). The GGUF export is not
  built.

Built and verified on an **RTX 5060 Laptop (Blackwell, sm_120, 8 GB)**.

![Base against tuned model: perplexity 188.3 to 22.2, ROUGE-L 0.081 to 0.131, embedding cosine unchanged at 0.628, general questions 14 to 13 of 14](eval/results.png)

Drawn by `python src/plot_results.py` from `eval/eval_base.json` and `eval/eval_tuned.json`.

---

## Prerequisites

- An NVIDIA GPU and the `llmlab` conda env from `environment.yml` (see *Hardware notes* for the
  CUDA build).
- [Ollama](https://ollama.com) with `nomic-embed-text` (`ollama pull nomic-embed-text`), for the
  embedding cosine metric only. If Ollama is not running when `evaluate.py` starts, it skips
  cosine for the whole run and says so.
- Step 1 (`build_dataset.py`) reads four handbook repos cloned beside this one: `dsa-handbook`,
  `llm-handbook`, `system-design-handbook` and `git-handbook`. Its output, `data/*.jsonl`, is
  committed, so you can skip step 1.

## Quick start

```powershell
cd llm-finetune-lab                                             # repo root
$py = "$HOME\miniconda3\envs\llmlab\python.exe"                 # the llmlab env

& $py src\check_env.py                                          # 0. gates
& $py src\build_dataset.py                                      # 1. data
& $py src\train_qlora.py --config configs\qwen3b.yaml --smoke   # 2. smoke
& $py src\evaluate.py --base Qwen/Qwen2.5-3B-Instruct           # 3. baseline
& $py src\train_qlora.py --config configs\qwen3b.yaml           # 4. train
& $py src\evaluate.py --base Qwen/Qwen2.5-3B-Instruct --adapter outputs\qwen3b-handbook-lora   # 5. compare
```

> **Use the env's python directly rather than `conda activate`.** On this
> machine `conda init` fails because the PowerShell profile sits on OneDrive
> under a path needing elevation. The absolute path avoids that and also avoids
> any other active virtualenv shadowing the interpreter. Point `$py` at
> wherever your Miniconda keeps the `llmlab` env.

**Do steps 0–3 before step 4.** A post-training number with no baseline to
compare against is not a result.

---

## Architecture

```mermaid
flowchart TD
    subgraph SRC["Source"]
        H["4 handbook repos<br/>58 pages with question tables"]
    end

    subgraph DATA["Data pipeline — build_dataset.py"]
        E["Harvest '| Question | What to say |' tables"]
        D["Dedupe on normalised question"]
        S["Split BY PAGE, not by row"]
        E --> D --> S
    end

    subgraph TRAIN["Training — train_qlora.py"]
        Q["Base model, frozen, NF4 4-bit<br/>~2 GB for 3B"]
        L["LoRA adapters, r=16<br/>attention + MLP, ~30M params"]
        M["assistant_only_loss<br/>mask the prompt"]
        Q --> L --> M
    end

    subgraph EVAL["Evaluation — evaluate.py"]
        P["Perplexity<br/>answer tokens only"]
        F["Token F1 + ROUGE-L"]
        G["Forgetting check<br/>unrelated prompts"]
    end

    H --> E
    S -->|"train.jsonl 364"| Q
    S -->|"val.jsonl 49"| P
    M --> A["Adapter<br/>~120 MB"]
    A --> P
    A --> F
    A --> G

    classDef key fill:#e4edf6,stroke:#1f4e79,stroke-width:2px
    class M,S key
```

**The two highlighted boxes are the ones that decide whether the numbers mean
anything.** Both are covered in *Two traps* below.

---

## Flow

```mermaid
sequenceDiagram
    autonumber
    participant U as You
    participant E as check_env
    participant D as build_dataset
    participant T as train_qlora
    participant V as evaluate

    U->>E: gate 0
    E-->>U: torch sm_120 ✓ · bnb NF4 fwd+bwd ✓
    Note over E: fails LOUDLY if the GPU<br/>has no compiled kernels

    U->>D: build
    D-->>U: 413 examples · 364 train / 49 val · 8 pages held out

    U->>T: --smoke
    T-->>U: 42 of 89 tokens supervised · no optimiser step
    Note over T: catches API drift and<br/>masking bugs for free

    U->>V: baseline (no adapter)
    V-->>U: ppl · F1 · ROUGE-L · general answers
    Note over V: RECORD THIS FIRST

    U->>T: train
    T-->>U: adapter + train_metrics.json

    U->>V: with --adapter
    V-->>U: base vs tuned table + forgetting delta
```

---

## What each script does

| Script | Does | Status |
|---|---|---|
| `check_env.py` | Two GPU gates + a memory budget table | ✅ run, passing |
| `build_dataset.py` | Harvest → dedupe → page-level split → JSONL | ✅ run, 413 examples |
| `benchmark_quant.py` | 7 precisions: VRAM, throughput, perplexity | ⚠️ run; fp32 and int8 rows unreliable |
| `train_qlora.py` | QLoRA SFT, `--smoke` to validate without training | ✅ 3 full runs |
| `evaluate.py` | Perplexity, lexical, embedding, 14 graded checks | ✅ run on base + both adapters |

`eval/eval_tuned_3epoch.json` is the 3-epoch adapter scored on 30 pairs, with no graded general
checks. Do not compare it with the 49-pair files.

`benchmark_quant.py` compiled cleanly and still had four bugs on its first real
run — which is why nothing here is trusted until it has been executed.

---

## Two traps this repo exists to avoid

### 1. Supervising the prompt

TRL's `assistant_only_loss` defaults to `False`, which trains the model on the
system prompt and the user's question as well as the answer.

```
default             : 89 of 89 tokens supervised
assistant_only_loss : 42 of 89 tokens supervised   <- correct
```

**Nothing crashes.** Loss falls, the run looks healthy, and the model has spent
half its capacity learning to generate the question it was asked. The smoke
test prints this ratio for exactly this reason — **if it ever reads `89 of 89`,
stop.**

The same bug appeared in the perplexity measurement, where it inflated the
number from 88.6 to 225.4.

### 2. Splitting by row instead of by page

Two questions from the same handbook page share vocabulary, framing, and often
the underlying answer. A random row split puts near-duplicates on both sides,
leaks the eval set into training, and flatters every metric afterwards.

**Eight whole pages are held out.** The model never trains on them. They did pick the
number of epochs, though, so they are a validation set, not a test set (see *Evaluation*).

---

## Evaluation

Four metrics, chosen so their blind spots do not overlap. See
[notes/evaluation-metrics.md](notes/evaluation-metrics.md) for the full map of
twelve metric families.

| Metric | Measures | Blind to |
|---|---|---|
| **Perplexity** (answer tokens only) | How likely the model finds the target answer | Generation quality — it is teacher-forced and never sees its own output |
| **Token F1** | Word overlap with the reference | Correct answers phrased differently |
| **ROUGE-L** | Longest common subsequence | Same |
| **Forgetting check** | General ability after tuning | The task itself |

> **Perplexity cannot see generation. Lexical metrics can see generation but not
> meaning. The forgetting check sees neither, and catches the regression the
> other three are blind to.** That is the whole reason for using four.

**Baseline (Qwen2.5-3B-Instruct, answer-only, 49 val examples): perplexity 188.34.**
The adapter brings it to 22.18 (`eval/eval_base.json`, `eval/eval_tuned.json`).

That is high for a 3B model on English, and legitimately so — the handbook
answers are dense and stylistically specific. It is the number a fine-tune
should move.

**These 49 pairs are not a clean test set.** `train_qlora.py` passes the same `data/val.jsonl`
as `eval_dataset` with `load_best_model_at_end`, and its eval loss is what set `epochs: 1` in
`configs/qwen3b.yaml`. There is no separate test split, so every number here may be a little
optimistic. The fix is a third split and a retrain, which needs the GPU. It is the next step.

### The test to apply to any metric

**Could a useless model score well?** A model that echoes the question scores
non-trivial ROUGE. One that memorised the eval set has perfect perplexity. One
that always answers *"it depends, consider the trade-offs"* scores decently on a
lenient judge. If you cannot name what your metric set catches that such a model
does, the set is not finished.

---

## Quantization measured on this card

From `benchmark_quant.py` on Qwen2.5-3B. **The VRAM column is solid; treat the
rest as provisional** — see the caveats below.

| Mode | VRAM | vs bf16 | Perplexity |
|---|---|---|---|
| bf16 / fp16 | 5.76 GB | 1.00× | baseline |
| int8 | 3.18 GB | 1.81× | anomalous — see below |
| fp4 | 2.06 GB | 2.80× | +24% |
| **nf4** | **2.06 GB** | **2.80×** | **+16%** |
| **nf4 + double quant** | **1.93 GB** | **2.98×** | +19% |

**nf4 beats fp4 at identical size.** That is the point of NormalFloat — a data
type shaped to the roughly-normal distribution weights actually follow.

**Known problems with this table, not yet fixed:**

- `fp32` reported 11.5 GB on an 8 GB card. Windows WDDM lets CUDA oversubscribe
  into system RAM, so it silently offloaded. That row is invalid.
- `int8` measured *lower* perplexity than bf16. Quantization cannot improve a
  model; this is unexplained and the likely cause (int8's compute path casts to
  fp16) does not account for the size of the gap.
- Throughput figures are noise — seven model loads back to back on a thermally
  throttled laptop. Comparable numbers need separate processes and cooldowns.

---

## Hardware notes

**Blackwell needs CUDA 12.8+.** Older builds have no `sm_120` kernels and fail
with "no kernel image available" — often deep inside a run rather than at
import.

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

`check_env.py` verifies `sm_120` is in `torch.cuda.get_arch_list()` **and** that
bitsandbytes can run a 4-bit forward and backward pass. bitsandbytes ships its
own CUDA kernels, so a working torch tells you nothing about whether QLoRA will.

### What fits in 8 GB

| Approach | Ceiling |
|---|---|
| Full fine-tune (bf16 + Adam, ~12 B/param) | ~0.5B |
| LoRA (bf16 frozen base) | ~3B |
| **QLoRA (NF4 frozen base)** | **~8B** |
| Inference (NF4) | ~11B |

### Expected runtimes

Your examples are short — median **92 tokens** — which makes runs cheap.

| Model | Epochs | Optimiser steps | Wall clock | Source |
|---|---|---|---|---|
| 3B | 1 (config) | 46 | **3.4–10.3 min** | measured, runs 2 and 3 |
| 3B | 3 | 138 | 17.7 min | measured, run 1 |
| 7B | 3 | 136 | ~25 min | **estimate, never run** — the same estimate said ~10 min for the 3-epoch 3B run |

The 3B rows come from `train_metrics.json` and
[notes/experiment-log.md](notes/experiment-log.md); the 3× spread between two
identical runs is laptop thermals. **A 3B run costs 3–10 minutes**, which is why
the config starts there. You can afford to iterate.

---

## Not built yet

| Missing | Notes |
|---|---|
| Separate test split | `val.jsonl` also picked the epoch; needs a third split and a GPU retrain |
| `merge_and_export.py` | Adapter → merged → GGUF for Ollama |
| Serving layer | LangChain / LangGraph / LangSmith |
| RAG comparison | The most valuable experiment; needs no training to start |
| Pinned versions | `environment.yml` uses `>=`, so it is not reproducible |
