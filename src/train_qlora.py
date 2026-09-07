"""QLoRA supervised fine-tune, sized for a single 8 GB card.

    python src/train_qlora.py --config configs/qwen3b.yaml

What this does and does not do:

  * It teaches BEHAVIOUR -- answer in the handbook's register, name the
    trade-off, say what the choice costs, do not pad. With ~400 examples
    that is a realistic target.

  * It does NOT teach knowledge. 400 examples cannot add facts to a 3B
    model, and if the eval later suggests it "knows more", that is
    memorisation of the training set. This is why the split in
    build_dataset.py is by page rather than by row.

Memory notes for 8 GB:
  * 4-bit frozen base   -> ~2 GB for a 3B model
  * gradient checkpointing trades ~30% speed for a large activation saving
  * batch size 1 with gradient accumulation gives the effective batch
    without the memory of a real one
"""
import argparse
import json
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)
from trl import SFTConfig, SFTTrainer


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qwen3b.yaml")
    ap.add_argument("--smoke", action="store_true",
                    help="validate the whole path and stop BEFORE any "
                         "optimiser step -- catches API drift, wrong target "
                         "modules, template and dtype bugs without a run")
    args = ap.parse_args()
    cfg = load_config(args.config)

    print(f"model  : {cfg['model_id']}")
    print(f"output : {cfg['output_dir']}")

    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 4-bit frozen base. This is the line that makes 8 GB workable.
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"], quantization_config=bnb, device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.config.use_cache = False          # incompatible with checkpointing
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=cfg.get("gradient_checkpointing", True)
    )

    lora = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        # Attention AND the MLP projections. Attention-only is the common
        # default and it underfits noticeably on small datasets.
        target_modules=cfg["target_modules"],
    )
    model = get_peft_model(model, lora)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable: {trainable:,} / {total:,}  ({100*trainable/total:.3f}%)")

    ds = load_dataset("json", data_files={
        "train": cfg["train_file"], "validation": cfg["val_file"]})
    print(f"train {len(ds['train'])} / val {len(ds['validation'])}")

    # Optimiser steps = examples / (batch x accumulation) x epochs.
    # Needed because transformers 5.x wants warmup_steps, not warmup_ratio.
    steps_per_epoch = max(1, len(ds["train"]) // (cfg["batch_size"] * cfg["grad_accum"]))
    total_steps = steps_per_epoch * cfg["epochs"]
    print(f"steps: {steps_per_epoch}/epoch x {cfg['epochs']} = {total_steps}")

    targs = SFTConfig(
        output_dir=cfg["output_dir"],
        # Train on the ASSISTANT TURN ONLY. Default is False, which supervises
        # the system prompt and the user question too -- the model is then
        # partly learning to generate the question it was asked. The smoke
        # test caught this: 89 of 89 tokens were supervised.
        assistant_only_loss=True,
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["lr"],
        lr_scheduler_type="cosine",
        # transformers 5.x removed warmup_ratio in favour of warmup_steps,
        # so derive the step count rather than hard-coding it -- this stays
        # correct if epochs, batch size or dataset size change.
        warmup_steps=max(1, int(0.05 * total_steps)),
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        # Keep every epoch. The first run set this to 2, which deleted the
        # epoch-1 checkpoint -- and epoch 1 turned out to be the best model
        # by eval_loss. Disk is cheap; a lost best checkpoint is not.
        save_total_limit=None,
        # Ship the best checkpoint, not the last one. Without this the run
        # saves whatever state training happened to end in, which on an
        # overfitting run is the worst of the set.
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",     # paged: survives momentary spikes
        max_grad_norm=0.3,
        report_to=[],
        seed=cfg.get("seed", 17),
    )

    trainer = SFTTrainer(
        model=model,
        args=targs,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=tok,
    )

    if args.smoke:
        # Everything above is the real path: 4-bit load, LoRA attach, dataset,
        # trainer construction. Only the optimiser step is skipped -- which is
        # what makes this catch API drift, wrong target modules, chat-template
        # bugs and dtype errors without spending a run.
        batch = next(iter(trainer.get_train_dataloader()))
        print("\n--- SMOKE TEST ---")
        print("batch keys      :", sorted(batch.keys()))
        print("input_ids shape :", tuple(batch["input_ids"].shape))
        if "labels" in batch:
            n_lab = int((batch["labels"] != -100).sum())
            print("supervised toks : %d of %d" % (n_lab, batch["input_ids"].numel()))
        ex = tok.decode(batch["input_ids"][0][:100], skip_special_tokens=False)
        print("decoded sample  :", repr(ex[:200]))
        print("peak vram       : %.2f GB"
              % (torch.cuda.max_memory_allocated() / 1024**3))
        print("\nSMOKE PASSED -- no optimiser step was taken")
        return

    print("\ntraining…")
    result = trainer.train()

    trainer.save_model(cfg["output_dir"])
    tok.save_pretrained(cfg["output_dir"])

    metrics = {
        "train_runtime_s": round(result.metrics.get("train_runtime", 0), 1),
        "train_loss": round(result.metrics.get("train_loss", 0), 4),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "trainable_params": trainable,
        "trainable_pct": round(100 * trainable / total, 4),
        "config": cfg,
    }
    out = Path(cfg["output_dir"]) / "train_metrics.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf8")

    print(f"\nruntime   : {metrics['train_runtime_s']}s")
    print(f"final loss: {metrics['train_loss']}")
    print(f"peak vram : {metrics['peak_vram_gb']} GB")
    print(f"adapter   : {cfg['output_dir']}")


if __name__ == "__main__":
    main()
