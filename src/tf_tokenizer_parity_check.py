"""Parity check: pure-Python WordPiece vs HF BertTokenizer on real texts.

Runs under .venv-tf (needs transformers).  Builds the fine-tune input texts
exactly as lane_t2_score_table.py does (key_photo_texts + context), samples
every album, and asserts token-for-token identical input_ids / attention
masks.  Any mismatch prints the first offending text — the serving
integration is dead on arrival until this is 100%.

Usage:  .venv-tf/Scripts/python.exe -I src/tf_tokenizer_parity_check.py
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from tf_tokenizer_py import PyWordPieceTokenizer, MAX_LEN  # noqa: E402

TOK_DIR = ROOT / "eval_out" / "lane_t2_tokenizer_final"


def main() -> int:
    from transformers import BertTokenizerFast

    hf = BertTokenizerFast.from_pretrained(str(TOK_DIR))
    tok_json = (TOK_DIR / "tokenizer.json").read_text(encoding="utf-8")
    vocab_map = json.loads(tok_json)["model"]["vocab"]
    vocab_lines = [t for t, _i in sorted(vocab_map.items(), key=lambda kv: kv[1])]
    py = PyWordPieceTokenizer(vocab_lines)
    assert vocab_lines[0] == "[PAD]" and vocab_lines[101] == "[CLS]", "vocab layout"

    texts: list[str] = []
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        album = pd.read_csv(p, sep="\t")
        cols = sp.resolve_columns(album)
        sub = album[cols["labels"]].tolist() if "labels" in cols else None
        texts.extend(sp.key_photo_texts(album[cols["caption"]].tolist(), sub))
    print(f"{len(texts)} real texts from {len(glob.glob(str(ROOT / 'train' / '*.txt')))} albums")

    # adversarial extras: unicode, long, empty, punctuation, accents
    texts += ["", " ", "café ☕ 東京 — naïve", "WEDDING!! rings… exchanged??",
              "a " * 300, "🎉🎉🎉", "<TITLE>Only-Title</TITLE>",
              "000123 __init__ don't we're naïve—café"]

    hf_enc = hf(texts, padding="max_length", truncation=True,
                max_length=MAX_LEN, return_tensors="np")
    hf_ids = hf_enc["input_ids"].astype("int64")
    hf_mask = hf_enc["attention_mask"].astype("int64")

    bad = 0
    for i, t in enumerate(texts):
        ids, mask, _tt = py.encode_batch([t])
        if ids[0] != list(hf_ids[i]) or mask[0] != list(hf_mask[i]):
            bad += 1
            if bad <= 3:
                print(f"MISMATCH #{i}: text={t[:90]!r}")
                print(f"  hf : {list(hf_ids[i])[:24]}")
                print(f"  py : {ids[0][:24]}")
    print(f"parity: {len(texts) - bad}/{len(texts)} identical "
          f"({100.0 * (len(texts) - bad) / len(texts):.2f}%)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
