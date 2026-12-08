"""build_dataset.py: dedupe and the page-level split. CPU only."""
import json
import sys
from pathlib import Path

import build_dataset

DATA = Path(__file__).resolve().parent.parent / "data"


def rec(q, page, repo="dsa-handbook"):
    return {"question": q, "answer": "a" * 40,
            "source_repo": repo, "source_page": page}


def test_dedupe_is_case_insensitive_and_keeps_first():
    rows = [rec("What is a heap?", "p1"), rec("WHAT IS A HEAP?", "p2"),
            rec("What is a trie?", "p2")]
    out, dropped = build_dataset.dedupe(rows)
    assert dropped == 1
    assert [(r["question"], r["source_page"]) for r in out] == [
        ("What is a heap?", "p1"), ("What is a trie?", "p2")]


def write_handbook(root, pages=10, rows=4):
    content = root / "dsa-handbook" / "content"
    content.mkdir(parents=True)
    for p in range(pages):
        lines = ["| Question | What to say |", "|---|---|"]
        lines += [f"| Page {p} question number {i}? | {'answer text ' * 5}|"
                  for i in range(rows)]
        (content / f"page{p}.md").write_text("\n".join(lines) + "\n",
                                             encoding="utf8")


def run_build(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--root", str(tmp_path),
                                      "--out", str(out), "--seed", "17"])
    build_dataset.main()
    return load(out)


def load(folder):
    return [[json.loads(line) for line in (folder / f"{n}.jsonl").read_text(
        encoding="utf8").splitlines()] for n in ("train", "val")]


def pages(rows):
    return {(r["source_repo"], r["source_page"]) for r in rows}


def test_split_holds_out_whole_pages(tmp_path, monkeypatch):
    write_handbook(tmp_path)
    train, val = run_build(tmp_path, monkeypatch)
    assert len(train) + len(val) == 40
    assert len(pages(val)) == 1                    # 15% of 10 pages, floor 1
    assert not pages(train) & pages(val)


def test_split_is_reproducible_from_the_seed(tmp_path, monkeypatch):
    write_handbook(tmp_path)
    assert run_build(tmp_path, monkeypatch) == run_build(tmp_path, monkeypatch)


def test_committed_split_does_not_leak():
    """The data/ files every number in notes/ was measured on."""
    train, val = load(DATA)
    assert not pages(train) & pages(val)
    questions = [{r["messages"][1]["content"].lower() for r in rows}
                 for rows in (train, val)]
    assert not questions[0] & questions[1]


def test_val_prompt_carries_the_training_system_message():
    """evaluate.py generates from messages[:-1]: it must hold SYSTEM."""
    _, val = load(DATA)
    for r in val:
        assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]
        assert r["messages"][0]["content"] == build_dataset.SYSTEM
