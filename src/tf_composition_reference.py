"""Composition test, reference side (runs under .venv-tf — torch+HF).

Recomputes the same deterministic text sample through HF's BertTokenizerFast
and the torch fp32 fine-tune (the export's source model) and compares:
ids must be identical; |sigmoid_ORT_int8 - sigmoid_torch_fp32| <= 0.01.

Usage:  .venv-tf/Scripts/python.exe -I src/tf_composition_reference.py
Reads:  eval_out/tf_composition_serving.npz, eval_out/lane_t2_model_final.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    import torch
    from transformers import AutoModelForSequenceClassification, BertTokenizerFast

    data = np.load(ROOT / "eval_out" / "tf_composition_serving.npz",
                   allow_pickle=True)
    texts = [str(t) for t in data["texts"]]
    ids_serving = data["ids"]
    sig_serving = data["sig"]

    tok = BertTokenizerFast.from_pretrained(str(ROOT / "eval_out" / "lane_t2_tokenizer_final"))
    model = AutoModelForSequenceClassification.from_pretrained(
        "google/bert_uncased_L-2_H-128_A-2", num_labels=1)
    sd = torch.load(str(ROOT / "eval_out" / "lane_t2_model_final.pt"),
                    map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    torch.set_num_threads(2)

    enc = tok(texts, padding="max_length", truncation=True, max_length=96,
              return_tensors="pt")
    ids_ref = enc["input_ids"].numpy().astype(np.int64)
    n_mismatch_ids = int((ids_ref != ids_serving).any(axis=1).sum())

    sig_ref = np.empty(len(texts), dtype=float)
    with torch.no_grad():
        for s in range(0, len(texts), 64):
            chunk = enc["input_ids"][s:s + 64]
            mask = enc["attention_mask"][s:s + 64]
            tt = torch.zeros_like(chunk)
            logits = model(input_ids=chunk, attention_mask=mask,
                           token_type_ids=tt).logits.ravel()
            sig_ref[s:s + chunk.shape[0]] = torch.sigmoid(logits).numpy()

    d = np.abs(sig_ref - sig_serving)
    print(f"rows: {len(texts)}")
    print(f"id mismatches: {n_mismatch_ids}")
    print(f"max |sigmoid delta|: {d.max():.5f} (budget 0.01)")
    print(f"mean |sigmoid delta|: {d.mean():.5f}")
    verdict = n_mismatch_ids == 0 and d.max() <= 0.01
    print("COMPOSITION PARITY:", "PASS" if verdict else "FAIL")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
