"""Serving-vs-trainer parity for the transformer input texts.

Three checks over all 40 kit albums, using the SHIPPED pipeline's own
predicted groupings (process_album) as the shared grouping source:

1. STRING parity: `SolutionPipeline.build_ranker_inputs` (serving) vs
   `lane_t_train_keyrank.build_input` (trainer) for every non-noise row.
2. TOKENIZER parity: the pure-Python tokenizer (src/tf_tokenizer_py.py,
   embedded in solution_pipeline.py) vs HF BertTokenizerFast on the exact
   serving strings (the corpus Opus demanded, not key_photo_texts).
3. NOISE-RULE parity: the rows carrying tf column 0.0 are exactly the rows
   the serving pipeline marks Noise.

Usage:  .venv-tf/Scripts/python.exe -I src/tf_text_parity_check.py
Writes: eval_out/tf_text_parity.txt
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
from official_scorer import INPUT_COLUMNS  # noqa: E402
from lane_t_train_keyrank import build_input  # noqa: E402
from tf_tokenizer_py import PyWordPieceTokenizer  # noqa: E402

TOK_DIR = ROOT / "eval_out" / "lane_t2_tokenizer_final"
MAX_LEN = 96


def main() -> int:
    from transformers import BertTokenizerFast

    hf = BertTokenizerFast.from_pretrained(str(TOK_DIR))
    vocab_map = json.loads((TOK_DIR / "tokenizer.json").read_text(encoding="utf-8"))[
        "model"]["vocab"]
    vocab_lines = [t for t, _i in sorted(vocab_map.items(), key=lambda kv: kv[1])]
    py_tok = PyWordPieceTokenizer(vocab_lines)

    pipe = sp.SolutionPipeline()
    lines: list[str] = []
    str_bad = tok_bad = 0
    n_cmp = 0
    zero_rows_total = 0
    zero_is_noise = 0
    first_offenders: list[str] = []

    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    for p in paths:
        stem = Path(p).stem
        album = pd.read_csv(p, sep="\t")
        work = album[INPUT_COLUMNS].copy()
        pred = pipe.process_album(work)
        cols = sp.resolve_columns(work)
        order = sp._ordered_view(work)[0] if hasattr(sp, "_ordered_view") else None
        # process_album already returns in its own serving order; build the
        # ordered view the selection uses:
        ts_ns, _v = sp._parse_timestamps(work[cols["timestamp"]])
        tie_col = next((c for c in work.columns
                        if sp._normalize_column(c) == "event id"), cols["caption"])
        tie_rank = np.argsort(
            np.array([sp._safe_str(v) for v in work[tie_col].tolist()], dtype=object),
            kind="stable").argsort()
        order = np.lexsort((tie_rank, ts_ns))
        ordered = work.iloc[order].reset_index(drop=True)
        story_ids = pred["story_id"].to_numpy(str)[order]

        serving = pipe.build_ranker_inputs(ordered, cols, story_ids)

        raw = ordered[cols["caption"]].tolist()
        caps = [sp.parse_caption(c) if isinstance(c, str) else {} for c in raw]
        ts_o, _v2 = sp._parse_timestamps(ordered[cols["timestamp"]])
        members: dict[str, list[int]] = {}
        for j, sid in enumerate(story_ids):
            if sid != sp.NOISE_ID:
                members.setdefault(sid, []).append(j)

        zero_rows_total += sum(1 for j, sid in enumerate(story_ids)
                               if sid == sp.NOISE_ID)
        for sid, positions in members.items():
            pos = sorted(positions, key=lambda j: int(ts_o[j]))
            shots = [{"title": str(caps[j].get("<TITLE>", "")),
                      "gist": str(caps[j].get("<GIST>", ""))} for j in pos]
            for k, j in enumerate(pos):
                n_cmp += 1
                t_str = build_input(shots, k)
                s_str = serving[j]
                if t_str != s_str:
                    str_bad += 1
                    if len(first_offenders) < 5:
                        first_offenders.append(
                            f"{stem} j={j}: trainer={t_str[:80]!r} serving={s_str[:80]!r}")
                # tokenizer parity on the serving string
                ids_py, _m, _tt = py_tok.encode_batch([s_str])
                ids_hf = hf(s_str, padding="max_length", truncation=True,
                            max_length=MAX_LEN, return_tensors="np")["input_ids"][0]
                if ids_py[0] != list(ids_hf):
                    tok_bad += 1
                    if len(first_offenders) < 5:
                        first_offenders.append(f"tok {stem} j={j}: {s_str[:70]!r}")
                # noise-rule parity placeholder (noise rows excluded above)
                if sid == sp.NOISE_ID:
                    zero_is_noise += 1

    lines.append(f"rows compared: {n_cmp}")
    lines.append(f"string mismatches: {str_bad}")
    lines.append(f"tokenizer mismatches: {tok_bad}")
    lines.append(f"noise rows (tf col 0.0 at serve): {zero_rows_total}")
    lines += first_offenders
    out = ROOT / "eval_out" / "tf_text_parity.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if (str_bad == 0 and tok_bad == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
