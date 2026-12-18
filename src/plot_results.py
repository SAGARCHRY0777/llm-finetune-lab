"""Draw eval/results.png from eval/eval_base.json and eval/eval_tuned.json.

    python src/plot_results.py        (needs matplotlib; no GPU, no model)

Every figure on the picture is read from those two files. results-dark.png is the same
picture for GitHub's dark theme.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EVAL = Path(__file__).resolve().parents[1] / "eval"
# file suffix -> colours; the dark one sits on GitHub's dark page colour
THEMES = {
    "": dict(bg="white", base="#9dc8f7", tuned="#257de0", ink="#191919", dim="#666666", axis="#cccccc"),
    "-dark": dict(bg="#0d1117", base="#2a5a8f", tuned="#58a6ff", ink="#e6edf3", dim="#9da7b3", axis="#30363d"),
}


def draw(base: dict, tuned: dict, c: dict, suffix: str) -> None:
    panels = [
        ("Perplexity on held-out answers", "lower is better", "perplexity", "{:.1f}"),
        ("ROUGE-L on generated answers", "higher is better", "rouge_l", "{:.3f}"),
        ("Meaning match (embedding cosine)", "higher is better", "embed_cosine", "{:.3f}"),
        ("General questions still right", f"out of {base['general_total']}", "general_correct", "{:.0f}"),
    ]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": c["ink"]})
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.9), facecolor=c["bg"])
    for ax, (title, sub, key, fmt) in zip(axes, panels):
        vals = [base[key], tuned[key]]
        ax.set_facecolor(c["bg"])
        ax.bar([0, 1], vals, width=0.5, color=[c["base"], c["tuned"]])
        for x, v in enumerate(vals):
            ax.annotate(fmt.format(v), (x, v), xytext=(0, 5), textcoords="offset points", ha="center", fontweight="bold")
        ax.set_title(f"{title}\n", loc="left", fontsize=10.5)
        ax.text(0, 1.03, sub, transform=ax.transAxes, color=c["dim"], fontsize=9.5)
        ax.set_xticks([0, 1], ["base", "tuned"], color=c["dim"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, max(vals) * 1.15)
        ax.set_yticks([])
        ax.tick_params(length=0)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(c["axis"])
    fig.suptitle("After tuning: lower perplexity and higher ROUGE-L, but no closer in meaning", x=0.012, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.012, 0.02, f"{base['model']}, QLoRA on one 8 GB GPU, {base['n_eval']} pairs from pages unseen in training "
             "(also used to pick the epoch, so not a clean test set).",
             color=c["dim"], fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96), w_pad=2)
    fig.savefig(EVAL / f"results{suffix}.png", dpi=160, facecolor=c["bg"])
    plt.close(fig)
    print(f"wrote eval/results{suffix}.png")


def main() -> None:
    base, tuned = (json.loads((EVAL / f"eval_{n}.json").read_text(encoding="utf-8")) for n in ("base", "tuned"))
    if base["n_eval"] != tuned["n_eval"]:
        raise SystemExit("the two runs scored different numbers of pairs: not comparable")
    for suffix, colours in THEMES.items():
        draw(base, tuned, colours, suffix)


if __name__ == "__main__":
    main()
