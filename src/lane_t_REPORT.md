# Lane T — Tiny-BERT caption-encoder feasibility

**Model:** `google/bert_uncased_L-2_H-128_A-2` (2 layers, hidden 128, 4.39M params). **Date:** 2026-12-09.
**Env:** local `.venv-tf` (Python 3.12.10, Git Bash on win32). Server target: Python 3.12, 1 core, 4 GB, zip ≤ 50 MB, inference ≤ 60 s per 10k captions, torch 2.15-cpu + onnxruntime 1.31.1 allowed.

## Verdict: FEASIBLE on all three axes — serve via ONNX Runtime int8-dynamic

| Question | Verdict | Key numbers |
|---|---|---|
| (a) Serve 10k captions ≤ 60 s on 1 core | **YES** | ORT int8-dynamic: **5.9–6.1 s/10k** (1 thread), stable across runs on a multi-tenant laptop (71% load observed); fp32 ORT ~10–27 s also fits. Plain torch fp32 is the fallback only (7.9–55 s/10k depending on machine contention). |
| (b) Zip budget | **YES** | int8 ONNX **4.43 MB** + vocab.txt 0.23 MB. Current submission zip measured **18.77 MB** (brief said 12.3) → ~23.4 MB total, well under 50 MB. Even fp32 ONNX (17.52 MB) fits (~36 MB). |
| (c) Fine-tune (4 epochs, ~57k captions) on this machine | **YES** | 136–139 ms/step measured (batch 32, len 48, 1 thread) → epoch ≈ **248–254 s (4.1–4.2 min)** → 4 epochs ≈ **993–1017 s (16.5–17 min)** under contention; likely ~10 min on an idle machine. |

## Install sizes (step 1)

- `pip install torch --index-url https://download.pytorch.org/whl/cpu` → **torch 2.15.0+cpu** (exactly the server-allowed version), plus transformers 5.27.0, onnxruntime 1.32.0, onnx 1.23.2, onnxscript (required by the torch 2.15 ONNX exporter), numpy 2.5.5.
- site-packages: **~1.0 GB** total — torch 552 MB, transformers 129 MB, onnxruntime 54 MB, onnx 26 MB (du, measured before onnxscript; final total: see §Probes).
- This bulk is **dev-machine only**: at inference the server needs neither torch nor transformers (see Serving design notes).

## Model download (step 2)

HF reachable. Snapshot = **18 MB**: `model.safetensors` 17.74 MB, `vocab.txt` 231.5 KB, `config.json` 382 B.

## Token-length study (step 3)

Input text = `<TITLE> + ' ' + <GIST>` from the Caption JSON column of `train/athens.txt` + `train/barcelona.txt` (3,009 rows; first 2,000 tokenized, uncased WordPiece, no truncation):

| p50 | p90 | p95 | p99 | max | mean | chars p50/p90/max |
|---|---|---|---|---|---|---|
| 40 | 54 | 57 | 63 | 73 | 42.3 | 154 / 191 / 258 |

- **max_len 48 truncates 20.2%** of captions (404/2000). **Recommend max_len 64** (~1% truncated, p99 = 63); for this tiny model cost scales ≈ linearly with seq len, so int8 @ 64 ≈ 8 s/10k extrapolated — still 7x headroom.
- HF fast tokenizer: 0.10–0.47 ms/caption — negligible next to model cost.
- Not used here: `<MAIN_ENTITY>` / `<SCENE>` JSON fields; a richer input string would push seq len up, but p99/max (63/73) bound the current TITLE+GIST design.

## Inference benchmark (step 4)

Batch 32, max_len 48, 1 thread (`torch.set_num_threads(1)` / `intra_op_num_threads=1`). The laptop was multi-tenant throughout (concurrent ZCode lanes, Chrome; CPU load measured at 71% during probing, and earlier runs raced other jobs) — treat all numbers as upper bounds. "Clean" = the least-contended run.

| Engine | ms/caption | s per 10k (extrapolated/measured) | Model size |
|---|---|---|---|
| torch fp32 (eager) | 0.79 clean — 5.51 contended | **7.9 – 55.1** | 17.7 MB safetensors |
| ORT fp32 (opset 17, static 32×48) | 1.00 clean — 2.71 contended | **10.0 – 27.1** | 17.52 MB |
| **ORT int8-dynamic** | **0.59 – 0.61** | **5.9 – 6.1** (3 runs) | **4.43 MB** |

- ONNX export: opset 17, **static shapes (batch 32 × seq 48)**, single file (`external_data=False`).
- Correctness: fp32 ORT vs torch `last_hidden_state` max abs diff **1.8e-05**.
- int8 speedup is 4.4x vs fp32 ORT; the int8 number is the only one that never moved across runs → most trustworthy.

## Training estimate (step 5)

`AutoModelForSequenceClassification` (19 labels) + AdamW, batch 32, max_len 48, 1 thread:
- **136.0 / 139.4 ms/step** (two runs, 13 steps each after warmup) → 500 captions in 2.2 s.
- Extrapolated epoch over 57k: **248–254 s**. 4-epoch fine-tune: **993–1017 s ≈ 16.5–17 min** (contended machine, upper bound).

## Final probes

- **RAM (4 GB cap):** serving-only process (numpy + onnxruntime, int8 session + batch-32×48 inputs, no transformers): **78 MB resident / 552 MB committed** (sampled by exact PID, Windows). Dev-convenience variant that also imports transformers+torch: 281 MB resident / 746 MB committed. Both orders of magnitude under the 4 GB cap.
- Final site-packages total incl. onnxscript: **1029 MB** (du; per-package breakdown above was measured just before onnxscript was added — onnxscript accounts for ~10 MB of the delta).

## Serving design notes (if adopted)

1. **No torch, no transformers on the server.** The allowed list (torch 2.15-cpu + onnxruntime 1.31.1) does not mention transformers; the serving path needs only ORT + `vocab.txt` (231 KB) + a minimal pure-Python WordPiece tokenizer (~40 lines: lowercase, punctuation split, greedy longest-match-first). Verify token-id parity against HF locally before shipping.
2. **Static batch-32 graph:** 10k = 312 full batches + 1 partial of 16 — pad the remainder to 32 (one extra batch, negligible). If variable batches are needed, re-export with dynamic batch via the `torch.export` `dynamic_shapes` API — NOT via legacy `dynamic_axes` (see quirks).
3. **int8 accuracy is unvalidated** — dynamic-int8 quantization can shift the downstream task metric; validate int8 vs fp32 on the scorer before adopting (out of lane scope).
4. ORT 1.31.1 (server) vs 1.32.0 (measured here): the graph is opset 17, supported since ORT ~1.12 — no risk.

## Export quirks found in torch 2.15 (for whoever wires this up)

1. `dynamo=True` is the default; exporting this model with legacy `dynamic_axes` produces a **broken attention Reshape** (batch dim resolves to 0 at runtime → `size != 0 && (input_shape_size % size) == 0 was false`). Export with **static shapes**.
2. `opset_version=16` fails the down-conversion (`No Previous Version of LayerNormalization exists`) — use **opset 17** (native LayerNorm; task rule says "opset 14+", 17 complies).
3. torch 2.15 writes weights to an external `bert_tiny_fp32.onnx.data` (17.5 MB) **by default** — pass `external_data=False` for a single-file model.

## Caveats

- All timings are laptop measurements under multi-tenant load (concurrent ZCode lanes; CPU load measured at 71% during probing); the eval server's 1 core is dedicated, so absolute numbers may differ in either direction. The int8 margin held under every load level observed (5.9–6.1 s).
- ORT session RAM and final venv size: see §Final probes.
- Machine: win32 laptop, Python 3.12.10, torch 2.15.0+cpu, transformers 5.27.0, onnxruntime 1.32.0.
- Scripts: `src/lane_t_tokenize.py`, `src/lane_t_bench_infer.py`, `src/lane_t_train_est.py`, `src/lane_t_mem_probe.py`; artifacts in `.venv-tf/lane_t_artifacts/`; raw logs `lane_t_*.log` in `.venv-tf/`.
