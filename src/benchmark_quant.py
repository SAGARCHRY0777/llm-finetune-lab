"""Measure precisions on THIS machine -- size, speed, and accuracy.

    python src/benchmark_quant.py --model Qwen/Qwen2.5-3B-Instruct

Four correctness details that a naive version of this script gets wrong,
all of which produced nonsense on the first run here:

  1. PERPLEXITY MUST MASK THE PROMPT.
     Scoring the whole chat-templated sequence charges the model for
     failing to predict its own system prompt and the user's question --
     text it cannot possibly anticipate. In a 82-token example, 46 tokens
     were prompt. Measured ppl was 225; answer-only it is 88.6, and plain
     prose is 6.4. Score assistant tokens only.

  2. REFUSE TO OFFLOAD.
     device_map="auto" silently spills to CPU when a model does not fit.
     The run then reports 11.5 GB "VRAM" on an 8 GB card and a throughput
     figure dominated by PCIe traffic. We set max_memory and treat an
     offload as a failed configuration, which is the honest result.

  3. FREE MEMORY IN THE RIGHT SCOPE.
     Passing a model to a helper and deleting the parameter there leaves
     the caller's reference alive, so the next mode measures contaminated
     VRAM. Delete in the frame that owns the reference.

  4. WARM UP BEFORE TIMING.
     The first generate() call pays kernel autotuning and allocator
     costs. Timing it measures the wrong thing.
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from scoring import n_predicted

PROMPTS = [
    "Explain why an UPDATE in Postgres is not an in-place modification.",
    "When would you use QLoRA instead of full fine-tuning? Be concrete.",
]

MODES = ["fp32", "fp16", "bf16", "int8", "fp4", "nf4", "nf4+dq"]
BYTES_PER_PARAM = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1,
                   "fp4": 0.5, "nf4": 0.5, "nf4+dq": 0.5}


def build_kwargs(mode: str, vram_gb: float) -> dict:
    # Cap GPU memory so transformers cannot silently offload to CPU.
    k = {"device_map": {"": 0}, "max_memory": {0: f"{vram_gb - 0.4:.1f}GiB"}}
    if mode == "fp32":
        k["dtype"] = torch.float32
    elif mode == "fp16":
        k["dtype"] = torch.float16
    elif mode == "bf16":
        k["dtype"] = torch.bfloat16
    elif mode == "int8":
        k["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif mode in ("fp4", "nf4", "nf4+dq"):
        k["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="fp4" if mode == "fp4" else "nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=(mode == "nf4+dq"),
        )
    return k


def build_scored_examples(tok, rows):
    """Tokenise each example and mask everything but the assistant answer.

    This is the fix for bug 1. Labels of -100 are ignored by the loss, so
    only the tokens the model is actually being asked to produce count.
    """
    out = []
    for r in rows:
        msgs = r["messages"]
        full = tok.apply_chat_template(msgs, tokenize=False)
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False,
                                         add_generation_prompt=True)
        ids = tok(full, return_tensors="pt", truncation=True, max_length=1024)
        n_prompt = len(tok(prompt)["input_ids"])
        labels = ids["input_ids"].clone()
        labels[:, :n_prompt] = -100
        if (labels != -100).sum() < 2:
            continue                      # nothing left to score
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
        n = n_predicted(labels[0].tolist())  # tokens the loss averaged over
        if n <= 0:
            continue
        nll += out.loss.float().item() * n
        n_tok += n
    return math.exp(nll / n_tok) if n_tok else float("nan")


def offloaded(model) -> bool:
    """Did any weight land off the GPU?"""
    devs = {str(p.device) for p in model.parameters()}
    return any(not d.startswith("cuda") for d in devs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--out", default="eval/quant_benchmark.json")
    args = ap.parse_args()

    p = torch.cuda.get_device_properties(0)
    vram_gb = p.total_memory / 1024**3
    print(f"model : {args.model}")
    print(f"gpu   : {p.name}  {vram_gb:.1f} GB  sm_{p.major}{p.minor}\n")

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(l) for l in
            Path(args.val).read_text(encoding="utf8").splitlines()][:args.n_val]
    scored = build_scored_examples(tok, rows)
    total_scored = sum(int((lab != -100).sum()) for _, lab in scored)
    print(f"perplexity set: {len(scored)} examples, "
          f"{total_scored} scored (assistant-only) tokens\n")

    results = []
    for mode in args.modes.split(","):
        print(f"--- {mode} ---", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = None
        try:
            t0 = time.time()
            model = AutoModelForCausalLM.from_pretrained(
                args.model, **build_kwargs(mode, vram_gb))
            load_s = time.time() - t0
            model.eval()

            if offloaded(model):
                print("  SKIPPED: does not fit in VRAM (would offload to CPU)\n")
                results.append({"mode": mode, "error": "does not fit in VRAM"})
                del model
                gc.collect(); torch.cuda.empty_cache()
                continue

            vram = torch.cuda.memory_allocated() / 1024**3
            ppl = perplexity(model, scored)

            tps, sample = [], ""
            for i, prompt in enumerate(PROMPTS):
                text = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True)
                ids = tok(text, return_tensors="pt").to("cuda")
                with torch.no_grad():                       # warm up (bug 4)
                    model.generate(**ids, max_new_tokens=8, do_sample=False,
                                   pad_token_id=tok.eos_token_id)
                torch.cuda.synchronize(); t = time.time()
                with torch.no_grad():
                    out = model.generate(**ids, max_new_tokens=args.max_new,
                                         do_sample=False,
                                         pad_token_id=tok.eos_token_id)
                torch.cuda.synchronize(); dt = time.time() - t
                n_new = out.shape[-1] - ids["input_ids"].shape[-1]
                tps.append(n_new / dt)
                if i == 0:
                    sample = tok.decode(out[0][ids["input_ids"].shape[-1]:],
                                        skip_special_tokens=True).strip()

            r = {"mode": mode, "load_s": round(load_s, 1),
                 "vram_gb": round(vram, 2),
                 "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                 "decode_tok_s": round(sum(tps) / len(tps), 1),
                 "perplexity": round(ppl, 3), "sample": sample}
            results.append(r)
            print(f"  vram {r['vram_gb']}G  peak {r['peak_vram_gb']}G  "
                  f"{r['decode_tok_s']} tok/s  ppl {r['perplexity']}\n")

        except (torch.cuda.OutOfMemoryError, RuntimeError, ValueError) as e:
            msg = "OOM" if "out of memory" in str(e).lower() else type(e).__name__
            print(f"  {msg}\n")
            results.append({"mode": mode, "error": msg})
        finally:
            del model                       # bug 3: free in the owning scope
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"model": args.model, "gpu": p.name, "vram_gb": round(vram_gb, 1),
         "scored_tokens": total_scored, "results": results},
        indent=2, ensure_ascii=False), encoding="utf8")

    ok = [r for r in results if "error" not in r]
    base = next((r for r in ok if r["mode"] == "bf16"), ok[0] if ok else None)

    print("=" * 74)
    print(f"{'mode':8} {'vram':>8} {'tok/s':>8} {'ppl':>9} "
          f"{'ppl vs bf16':>12} {'vram vs bf16':>13}")
    print("-" * 74)
    for r in results:
        if "error" in r:
            print(f"{r['mode']:8} {r['error']:>30}")
            continue
        d = (f"{100*(r['perplexity']/base['perplexity']-1):+.2f}%"
             if base else "-")
        s = f"{base['vram_gb']/r['vram_gb']:.2f}x" if base else "-"
        print(f"{r['mode']:8} {r['vram_gb']:>7.2f}G {r['decode_tok_s']:>8.1f} "
              f"{r['perplexity']:>9.3f} {d:>12} {s:>13}")
    print(f"\nfull results: {args.out}")


if __name__ == "__main__":
    main()
