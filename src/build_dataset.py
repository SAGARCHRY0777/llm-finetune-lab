"""Build an instruction dataset from the handbook repos.

The handbooks use a consistent '| Question | What to say |' table in their
interview-question sections. That convention is already a labelled
dataset -- this script harvests it into chat-formatted JSONL.

    python src/build_dataset.py --out data

Design notes:

  * The split is BY PAGE, not by row. Two questions from the same page
    share vocabulary and framing, so splitting randomly across rows leaks
    the eval set into training and flatters every metric you compute.

  * Deduplication is on the normalised question text. The same question
    appears on several pages by design (cross-references), and duplicates
    inflate the effective epoch count on whatever is duplicated.
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

REPOS = ["dsa-handbook", "llm-handbook", "system-design-handbook", "git-handbook"]
ROW = re.compile(r"^\|([^|]+)\|([^|]+)\|\s*$")
HEADER = re.compile(r"^\|\s*Question\s*\|", re.I)

SYSTEM = (
    "You are a technical interview coach. Answer precisely and concretely, "
    "naming the trade-off and what the choice costs. Do not pad."
)


def clean(s: str) -> str:
    s = s.strip().lstrip("⭐").strip()
    s = s.strip('"').strip("*").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def harvest(root: Path):
    records = []
    for repo in REPOS:
        content = root / repo / "content"
        if not content.exists():
            print(f"  skip {repo} (not found)")
            continue
        for md in sorted(content.glob("*.md")):
            text = md.read_text(encoding="utf8", errors="replace")
            in_table = False
            for line in text.splitlines():
                if HEADER.match(line):
                    in_table = True
                    continue
                if not in_table:
                    continue
                if not line.startswith("|"):
                    in_table = False
                    continue
                if set(line.replace("|", "").strip()) <= set("- :"):
                    continue                                  # separator
                m = ROW.match(line)
                if not m:
                    continue
                q, a = clean(m.group(1)), clean(m.group(2))
                if len(q) < 10 or len(a) < 40:
                    continue                                  # header noise
                records.append({
                    "question": q,
                    "answer": a,
                    "source_repo": repo,
                    "source_page": md.stem,
                })
    return records


def dedupe(records):
    seen, out, dropped = set(), [], 0
    for r in records:
        key = hashlib.sha1(r["question"].lower().encode()).hexdigest()
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        out.append(r)
    return out, dropped


def to_chat(r):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": r["question"]},
            {"role": "assistant", "content": r["answer"]},
        ],
        "source_repo": r["source_repo"],
        "source_page": r["source_page"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="..",
                    help="folder holding the handbook repos; the default "
                         "assumes they sit beside this one")
    ap.add_argument("--out", default="data")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    print("harvesting…")
    records = harvest(Path(args.root))
    print(f"  raw rows            : {len(records)}")

    records, dropped = dedupe(records)
    print(f"  after dedupe        : {len(records)}  (dropped {dropped})")

    # Split by PAGE so no page contributes to both sides.
    pages = sorted({(r["source_repo"], r["source_page"]) for r in records})
    rng = random.Random(args.seed)
    rng.shuffle(pages)
    n_val_pages = max(1, int(len(pages) * args.val_frac))
    val_pages = set(pages[:n_val_pages])

    train = [r for r in records if (r["source_repo"], r["source_page"]) not in val_pages]
    val = [r for r in records if (r["source_repo"], r["source_page"]) in val_pages]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        p = out / f"{name}.jsonl"
        with p.open("w", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps(to_chat(r), ensure_ascii=False) + "\n")
        print(f"  wrote {p}  ({len(rows)} examples)")

    print(f"\n  pages: {len(pages)} total, {len(val_pages)} held out")
    print(f"  split: {len(train)} train / {len(val)} val "
          f"({100*len(val)/max(1,len(records)):.0f}% val)")

    by_repo = Counter(r["source_repo"] for r in records)
    print("\n  by repo:")
    for repo, n in by_repo.most_common():
        print(f"    {repo:26s} {n:4d}")

    lens = [len(r["answer"]) for r in records]
    lens.sort()
    print("\n  answer length (chars): "
          f"min {lens[0]}  p50 {lens[len(lens)//2]}  "
          f"p90 {lens[int(len(lens)*0.9)]}  max {lens[-1]}")


if __name__ == "__main__":
    main()
