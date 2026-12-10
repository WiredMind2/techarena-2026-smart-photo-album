"""Lane T feasibility: caption loading + token-length study.

Model: google/bert_uncased_L-2_H-128_A-2 (2 layers, hidden 128).
Input text built as "<TITLE> <GIST>" from the Caption JSON column of
train/athens.txt + train/barcelona.txt (READ-ONLY).

HF cache is kept inside .venv-tf/hf_cache so no project dirs are touched.
"""
import csv
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv-tf"
os.environ.setdefault("HF_HOME", str(VENV / "hf_cache"))

MODEL = "google/bert_uncased_L-2_H-128_A-2"
CITIES = ["athens", "barcelona"]
MAX_LEN = 48


def load_captions():
    """Return list of "<TITLE> <GIST>" strings from the lane's two city files."""
    texts = []
    for city in CITIES:
        path = ROOT / "train" / f"{city}.txt"
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                cap = row.get("Caption")
                if not cap:
                    continue
                d = json.loads(cap)
                title = (d.get("<TITLE>") or "").strip()
                gist = (d.get("<GIST>") or "").strip()
                text = f"{title} {gist}".strip()
                if text:
                    texts.append(text)
    return texts


def main():
    import numpy as np
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL)
    print(f"tokenizer loaded in {time.perf_counter() - t0:.1f}s; vocab_size={tok.vocab_size}")

    texts = load_captions()
    print(f"caption texts loaded: {len(texts)}")
    sample = texts[:2000]

    enc = tok(sample, add_special_tokens=True, truncation=False, padding=False)
    lengths = np.array([len(ids) for ids in enc["input_ids"]])
    print(f"n={len(lengths)}  (no truncation)")
    for q in (50, 90, 95, 99):
        print(f"p{q} = {np.percentile(lengths, q):.1f}")
    print(f"max = {int(lengths.max())}  mean = {lengths.mean():.1f}")
    over = int((lengths > MAX_LEN).sum())
    print(f"length > {MAX_LEN}: {over} of {len(lengths)} ({100.0 * over / len(lengths):.2f}%) -> truncated at max_len={MAX_LEN}")

    chars = np.array([len(t) for t in sample])
    print(f"chars: p50={np.percentile(chars, 50):.0f} p90={np.percentile(chars, 90):.0f} max={int(chars.max())}")
    print("EXAMPLE:", repr(sample[0][:220]))


if __name__ == "__main__":
    main()
