# Lane T2 — cross-fitted transformer column: GATE PASSED (both variants ADOPT)

**Date:** 2026-12-11 (overnight 12-10 → 12-11). **Question:** does the bert-tiny
key-photo score help stage-2 when its TRAINING rows carry cross-fitted (OOF)
scores, so train and serve see the same distribution?  **Answer: YES —
xfit +2.62 ± 0.21 total (12.2σ), Δhl +6.55, 5/5 folds; the Platt single-model
variant +2.74 ± 0.28 (9.7σ), 5/5.**  Pre-written gate (> 2 SE, > +0.3, Δhl > 0
in ≥ 4/5 folds) passed by both variants.  Kill-rule respected: exactly 2
variants measured, then stop.

| fold | base t / hl | xfit t (Δt) / hl (Δhl) | platt t (Δt) / hl (Δhl) | platt (a, b), n |
|---|---|---|---|---|
| 0 | 71.56 / 40.81 | 73.77 (**+2.22**) / 46.35 (**+5.54**) | 73.84 (**+2.29**) / 46.53 (**+5.72**) | (−0.264, 0.898), 41,405 |
| 1 | 75.00 / 42.15 | 77.55 (**+2.55**) / 48.52 (**+6.37**) | 78.09 (**+3.09**) / 49.88 (**+7.73**) | (−0.162, 0.917), 42,050 |
| 2 | 75.58 / 42.66 | 79.02 (**+3.45**) / 51.28 (**+8.62**) | 78.94 (**+3.36**) / 51.06 (**+8.40**) | (−0.148, 0.958), 41,832 |
| 3 | 72.22 / 42.48 | 74.85 (**+2.63**) / 49.05 (**+6.56**) | 74.54 (**+2.32**) / 48.29 (**+5.80**) | (−0.111, 0.943), 41,701 |
| 4 | 76.41 / 46.12 | 78.67 (**+2.26**) / 51.77 (**+5.66**) | 79.04 (**+2.63**) / 52.69 (**+6.57**) | (−0.082, 0.978), 42,293 |
| **mean** | **74.15 / 42.84** | **76.77 (+2.62 ± 0.21, +12.2σ) / 49.39 (+6.55)** | **76.89 (+2.74 ± 0.28, +9.7σ) / 49.69 (+6.84)** | |

- Base arm reproduces the project's calibrated anchor **74.15 / 42.84 exactly**
  (same construction as lane_d / Lane K / the FORENSIC gate — fit_artifacts +
  fold-fitted stage-2 + `process_album`; inherits the acknowledged shared
  caveat: the pipe's boundary sentinel lazy-loads the shipped all-40
  `boundary_model.pkl`, so held-album segmentation is in-sample — common to
  base, xfit, platt and to the anchor itself, so paired deltas isolate the
  column).
- xfit Δtotal per album was positive on 8/8 fold-0 albums; key flags changed
  vs base on **40/40** albums (the column is live everywhere, not a no-op).
- Within-album ranking signal of the cross-fitted column (ground-truth key
  AUC per held album): 0.72–0.92; whole-fold OOF AUCs 0.804 / 0.840 / 0.847 /
  0.827 / 0.858.

## What lane_t actually measured (verified from the sources — the "harmful" result was phantom)

The recorded stop of the transformer lane (commit 4a9d7030: "Δhl −6.73,
Δtotal −2.69 … distribution mismatch") never measured the column:

1. **v1** (`eval_out/lane_t_delta_results.txt`): the ext stage-2 trained with
   an ALL-ZERO tf column — `tf_scores.get(j, 0.0)` silently defaulted every
   train-album row (the OOF pkls cover held albums only).  A feature HGB never
   splits on is exactly a no-op: paired delta **+0.00, SE 0.00**.
2. **v3 / v6** (`src/lane_t_stage2_delta_v3.py`, `…v6.txt`): the fits went
   through `base_pipe` (31 columns) while serving extended the matrix to 32.
   sklearn 1.9.1 raises `ValueError` on the feature-count mismatch (probe
   reproduced tonight) and `solution_pipeline._stage2_scores` catches EVERY
   exception and returns `None` → the pipeline silently fell back to stage-1
   scores.  The "T_ext" arms therefore measured **stage-2 REMOVED**: v6's
   T_ext hl 36.56 equals v1's stage-1-only hl exactly.
3. The "28/29 columns" in every lane_t docstring are stale — the shipped
   builder allocates `(n, 31)`; the served matrix was 32.

So the column was never harmful — it was never *in* a stage-2 at all.  The
brief's proposed fix (cross-fitted training scores) was therefore never
tested until this lane.

## lane_t2 design

- **Models:** 5 bert-tiny fine-tunes, one per GroupKFold(5) outer fold
  (8 held albums each; identical recipe/seed to `lane_t_train_keyrank.py`).
  Fold 0 reused (`lane_t_model_fold0.pt`, loads strict); folds 1–4 retrained —
  **bit-identical to the originals** (re-score vs the saved
  `lane_t_oof_fold{f}.pkl`: max |Δ| = 0.00000 on all 5 folds).
- **Cross-fitted column:** album A is scored ONLY by the model whose fold
  excluded A (ts-keyed join via the trainer's own input builder;
  52,374 shots; 9.3% of album rows are outside the fine-tune dataset →
  column 0.0, the same rule at train and serve).
- **xfit arm:** stage-2 HGB on the 32-column matrix, TRAINED through the same
  ExtPipe builder used at serving (train rows carry cross-fitted scores,
  serve rows carry their own fold model's scores = OOF by construction).
- **platt arm (cheaper serving):** per fold, a logit-space linear calibrator
  (least squares, a/b in the table) maps fold-f raw scores → cross-fitted
  scores, fitted on the 32 train albums' in-story rows; applied to BOTH the
  train rows (raw = in-sample sharp) and the held rows (raw = OOF soft).
  Fitted a ∈ [−0.26, −0.08], b ∈ [0.90, 0.98] — near-identity with slight
  shrink, i.e. the sharp/OOF gap is real but modest; the calibrator still
  edges out raw xfit (+0.12 mean).

## Plumbing self-checks (fail-fast, all passed)

- Transformer column variance ≥ 0.01 on all 40 albums (v6's check, kept).
- **Engagement proof (new — the v3/v6 trap):** a CountingModel wrapper
  asserts exactly 1 `stage-2 predict_proba` call per held album per arm with
  width 31 (base) / 32 (xfit, platt); `_stage2_scores`' blanket
  `except Exception: return None` can no longer silently disable an arm.
- ExtPipe fingerprint lookup (len + sorted-ts tuple) raises on any unknown
  album — no silent zeros; per-album ts uniqueness asserted.
- Trainer-side scoring reproduced the saved OOF pkls exactly (see above).
- Base anchor reproduced 74.15/42.84 exactly (first harness draft did NOT —
  see below).

## Measurement hygiene: a real leak found and fixed before any number was trusted

The first harness draft built `train_albums` with
`if i not in held_set` where `held_set` holds album **names** and `i` is an
integer **index** — always True → arts + every stage-2 fit trained on **all
40 albums**, leaking the held albums (inflated base: 85.21/65.70, +11.06 /
+22.86 vs anchor).  Caught by comparing against the FORENSIC gate's fresh
anchor (their gate ran today 22:12, base 74.15/42.84) and bisected with a
stage-by-stage replication probe; v6's index-set exclusion was mutated into a
name set without changing the membership test.  Every number above is from
the fixed harness; the fixed base anchor matches the project anchor to two
decimals, and the fixed harness's athens base (74.79314…) equals the
independent probe's value bit-for-bit.

## Serving projection (final model trained on all 40, then exported)

- Final model: `lane_t2_model_final.pt` (52,374 shots, 3 epochs, 832 s).
- ONNX int8-dynamic (static 32×96, opset 17, single file): **4.47 MB**
  (fp32 17.61 MB); vocab 0.23 MB → zip ≈ 18.77 + 4.47 + 0.23 ≈ **23.5 MB < 50 MB**.
- int8 sanity vs torch fp32 logits: max |Δsigmoid| = **0.0087** (max |Δlogit|
  0.12) — quantization noise is far below the score gaps stage-2 acts on.
- **Latency (1 core budget 60 s/10k):** ORT int8 intra_op=1, best-of-3:
  **21.4 s/10k measured** on this (contended) laptop — a 2.8× margin.
  Torch fp32 fallback measured **6.1–7.3 s/10k** tonight (5 full 52,374-text
  passes, batch 64).  Quiet-machine int8 estimate ≈ 12 s/10k (lane_t's
  5.9–6.1 s/10k @ len 48 scales ≈ linearly with seq len).
- Stage-2 at width 32 (one extra feature): negligible per-row cost.
- **Deployment recipe (for the wiring lane; this lane applied nothing):**
  retrain stage-2 locally on the cross-fitted 32-column matrix over all 40
  albums (this harness is the reference implementation — `ExtPipe` +
  `crossfit_by_fp`), ship that `stage2_model.pkl` + the ONE final transformer
  (`lane_t2_model_final` int8 + vocab) + a pure-Python WordPiece tokenizer;
  serve server albums with the final model's scores, which are OOF-like by
  construction.  No 5-model ensemble at serve.  The platt variant adds two
  floats (a, b) and slightly better CV — either arm is defensible; xfit is
  the simpler artifact.

## Mechanism (the brief's question)

The distribution fix did not move the column from harmful to helpful — the
harm was a measurement phantom (stage-2 silently disabled).  What the fix did
was make the column *trainable*: with in-sample sharp scores on train rows,
any stage-2 split calibrated on them would mis-scale at serve; with
cross-fitted scores, train and serve distributions match by construction, and
the column's genuine within-album signal (OOF AUC 0.80–0.86) converts into
the largest measured highlights gain of the campaign (+6.55 hl; the previous
best adopted text-side gain was +1.87 hl / +0.748 total).

## Caveats

- **Transfer risk is the open question, not CV:** the ledger records three
  CV-pass/serve-fail cases at margins of +0.748 (P12) and +1.99 (P8).  This
  gate's margin (+2.62, 12.2σ) is larger than both, and the effect is
  mechanistically different (a stage-2 feature, not a selection rule), but
  only the server run decides.  CV gates are a no-go filter per the P12
  policy.
- int8 was validated only at score level (|Δsigmoid| ≤ 0.0087); the end-to-end
  int8-vs-fp32 scorer delta remains unmeasured (lane_t caveat carried over).
- The seg-in-sample caveat (shipped boundary model lazy-loaded by all local
  harnesses incl. the anchor) is shared by both arms and by every prior lane.
- Two background jobs in this lane were killed by an actor outside the
  session (never identified); per-fold checkpointing made the cost one fold.
- Artifacts: `src/lane_t2_train_keyrank.py`, `src/lane_t2_score_table.py`,
  `src/lane_t2_stage2_delta.py` (+ `src/lane_t2_build_provisional.py`,
  `src/lane_t2_train_final.py`, `src/lane_t2_export_bench.py`);
  `eval_out/lane_t2_model_fold{1..4}.pt` + tokenizers,
  `eval_out/lane_t2_model_final.pt` + tokenizer,
  `eval_out/lane_t2_scores.pkl`, `eval_out/lane_t2_per_album.pkl`,
  `eval_out/lane_t2_results.txt`, `eval_out/lane_t2_{train,dryrun_log,dryrun2_log,final_log,fixed_log,final_model}.txt`;
  `.venv-tf/lane_t2_artifacts/bert_tiny_keyrank_{fp32,int8}.onnx`.
