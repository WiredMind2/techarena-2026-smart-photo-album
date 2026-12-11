"""Composition test, serving side (runs under .venv — the shipped env).

Builds the transformer inputs for a deterministic sample of real texts +
adversarial extras, runs them through the EMBEDDED tokenizer and the
SHIPPED ORT session exactly as `_tf_scores` does, and writes ids + sigmoid
scores for the reference side (.venv-tf) to compare.

Usage:  .venv/Scripts/python.exe -I src/tf_composition_serving.py
Writes: eval_out/tf_composition_serving.npz
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import INPUT_COLUMNS  # noqa: E402


def sample_texts() -> list[str]:
    texts: list[str] = []
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        album = pd.read_csv(p, sep="\t")
        cols = sp.resolve_columns(album)
        sub = album[cols["labels"]].tolist() if "labels" in cols else None
        texts.extend(sp.key_photo_texts(album[cols["caption"]].tolist(), sub))
    # deterministic 1-in-8 sample + adversarial extras
    picked = texts[::8][:480]
    picked += ["", " ", "café ☕ 東京 — naïve", "WEDDING!! rings… exchanged??",
               "a " * 300, "🎉🎉🎉", "<TITLE>Only-Title</TITLE>",
               "000123 __init__ don't we're naïve—café",
               "x" * 500, "\t\n\r mixed \t whitespace"]
    return picked


def main() -> int:
    pipe = sp.SolutionPipeline()
    texts = sample_texts()
    state = pipe._tf_state()
    assert state is not None, "ORT seam unavailable"
    tok = state["tokenizer"]
    sess = state["sess"]

    enc = tok.encode_batch(texts)
    xids = np.asarray(enc[0], dtype=np.int64)
    xm = np.asarray(enc[1], dtype=np.int64)
    xt = np.asarray(enc[2], dtype=np.int64)
    n = len(texts)
    sig = np.empty(n, dtype=float)
    b = 32
    for s in range(0, n, b):
        rows = min(s + b, n) - s
        xi = np.zeros((b, sp._TF_MAX_LEN), dtype=np.int64)
        xmz = np.zeros((b, sp._TF_MAX_LEN), dtype=np.int64)
        xtz = np.zeros((b, sp._TF_MAX_LEN), dtype=np.int64)
        xi[:rows] = xids[s:s + rows]
        xmz[:rows] = xm[s:s + rows]
        xtz[:rows] = xt[s:s + rows]
        logits = sess.run(None, {"input_ids": xi, "attention_mask": xmz,
                                 "token_type_ids": xtz})[0]
        sig[s:s + rows] = 1.0 / (1.0 + np.exp(-logits[:rows, 0].astype(float)))

    out = ROOT / "eval_out" / "tf_composition_serving.npz"
    np.savez_compressed(out, texts=np.array(texts, dtype=object),
                        ids=xids, mask=xm, sig=sig)
    print(f"wrote {n} rows -> {out.name}; sig range "
          f"[{sig.min():.4f}, {sig.max():.4f}], std {sig.std():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
