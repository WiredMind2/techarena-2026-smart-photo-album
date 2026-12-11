# Lane FORENSIC — caption/structure forensics of the shipped selection's misses (2026-12-10)

**Question.** The scorer's highlights term is album-level key Dice (weight 0.4); server h = 47.75 vs rank-10 ≈ 75+. The shipped system captures keys mostly through the beat-last artifact (62.5% of keys are the last shot of their title burst; D1: 48.4% of all misses are `ranked_below_cut`). **Characterize the missed keys that are NOT beat-last: what is in their captions/structure that the shipped 31 stage-2 columns + beat-last do not encode? Hunt for a deterministic annotation rule (like beat-last) in the remainder.**

**Deliverables.** `src/lane_forensic_taxonomy.py`, `src/lane_forensic_signals.py`, `src/lane_forensic_gate.py`, probes `src/lane_forensic_probe_smoke.py` / `src/lane_forensic_probe_bursts.py` / `src/lane_forensic_probe_final.py`; data `eval_out/lane_forensic_keys.pkl` (57,776 records), `eval_out/lane_forensic_{taxonomy,signals,crosstabs}.txt`, `eval_out/lane_forensic_rules.csv`, logs `eval_out/lane_forensic_*_run.log`. Nothing else touched; findings flow back to the parent.

## (a) Miss taxonomy conditioned on the shipped selection

Fold-fitted GroupKFold(5) reconstruction of the exact serving path (harness pattern from `src/lane_d_count_cv.py`: `fit_artifacts` + in-memory `fit_stage2_model` per fold, `process_album` per held-out album, selection replica asserted **0/40 album mismatches** — the dump is serving-exact). **Known caveat, stated per brief:** the pipe dict omits `boundary_model`, so `process_album` lazy-loads the shipped all-40 `boundary_model.pkl` — held-out segmentation is in-sample. Every contrast below shares this reconstruction on both sides, so paired comparisons stay internally valid; absolute levels inherit the caveat. DEFAULTS snapshot: `two_stage_keys/context_window_text/delta_text_features/learned_boundaries/noise_first = True`, `burst_selection/dice_optimal_keys = False`, noise 0.70, min_story_size 4.

All 4,845 true keys, 5 held-out folds (official-scorer Hungarian story matching):

| bucket | keys | share |
|---|---|---|
| tp (picked) | 2,061 | 42.5% |
| fn_below_cut (ranked at/after the k cut) | 2,630 | 54.3% |
| fn_selection_rule (rank < k, not picked — title suppression) | 120 | 2.5% |
| fn_noise / fn_unmatched (missed by segmentation) | 34 | 0.7% |

Picked non-keys (fp): 2,818. Split by the beat-last artifact (TRUE-story consecutive same-title burst scope):

| | keys | missed in-story (fn_below+fn_sel) | picked |
|---|---|---|---|
| beat-last | 3,496 | **1,768** (fn_bl) | 1,701 |
| NOT beat-last | 1,349 | **982** (fn_nbl) | 360 |

So the non-beat-last remainder is 27.8% of keys and 36% of in-story misses — and the beat-last keys themselves still miss 51% of the time (the shipped `is_last_occurrence` column helps but does not decide).

**Structural finding (the mechanism).** Every one of the 982 missed non-beat-last keys carries `occ_last_pred = 0` **and** `beat_last_pred = 0` (0/982 exceptions) — the shipped features demote them **by construction**. Their stage-1 scores are healthy — s1 p50 **0.430** (vs fp picks p50 0.720, fn_bl p50 0.276) — but stage-2 crushes them to s2 p50 **0.094** vs the ~0.37–0.47 pick zone. **Stage-1 already recognizes these shots; the positional prior (not-last-of-title) overrides it.** The beat-last artifact is therefore not just a captured signal — on the 982-key remainder it is an *active anti-signal* the pipeline has no counterweight for.

Where the key sits inside its true burst (fn_nbl): beat_pos 0 → 394 (40.1%), 1 → 300, 2 → 159, … — the milestone is most often stamped on the burst's **first** shot; burst sizes 2-4 cover 74%. These 982 keys sit in 566 distinct stories, 1.73 per story.

For contrast, fn_bl (1,768 missed beat-last keys) has **no caption signature at all**: its token table vs fp tops out at 1.9x (chest, flares, sunset — noise-level), its s1 (p50 0.276) is genuinely low, and the numeric sibling contrasts are null. The 320 fn_bl rows with `occ_last_pred=0` (non-consecutive title repeats, e.g. AA-BB-AA) are the only structurally visible slice.

## (b) Candidate signals — controls and effect sizes

Method: every candidate was screened with a **two-sided counterfactual accounting** before anything else: re-run the serving selection (`solution_pipeline._pick_story_keys`, replica verified 0/1,418 story mismatches) per matched story with the candidate's score bump applied, and count **keys gained AND keys lost** (a gained key is a promoted fn; a lost key is an evicted tp; fp-for-fp swaps are dice-neutral). The within-story label permutation (200 shuffles) was run as an association control — and turned out to be **necessary but not sufficient**: every rule survived it (P(null≤obs) = 1.000, including one rule that nets −780 keys), because a real association + a high non-key base rate still loses dice after evictions. The accounting, not the permutation, is the decider; both are reported per rule in `eval_out/lane_forensic_rules.csv`.

**Signal hunt (derivation-split disciplined).** Higher-power sibling contrast on `eval_out/burst_dataset.pkl` (31,261 predicted-scope bursts, true key flags): 2,909 multi-shot bursts holding exactly one key give "key shot vs its same-title siblings" pairs (1,332 derivation / 1,577 held-out half). A stable **milestone vocabulary** separates key from sibling shots on BOTH album halves: laughing (+40/+78), smiles (+44/+29), orientation (+52/+51), landscape (+33/+26), stage, crowd, selfie, portrait, detailed, together, group, toast, clapping, strings, overexposed. **Pre-registered freeze criteria** (per-row fire ≤ 3.5%, album-wide P(key|fire) ≥ 2.2x base, sibling net > 0 on both halves) select 13 tokens: `overexposed laughing smiles landscape orientation portrait detailed clapping pose selfie strings together toast` — 9 of 13 are NOT in the shipped `_EMOTION_WORDS`. Broad words (view 32% fire / 1.41x lift, group 12%, close 13%) were rejected on precision despite high sibling nets. Structured fields are dead ends here: facial_expression presence 17% on fn_nbl vs 31% on fp (wrong direction), main-entity type mixes / scene fields / rest-entity tags ~flat, numeric sibling contrasts (n_humans, gist_len, rest_n) all null.

**Two-sided accounting of frozen rules** (λ = additive bump on stage-2 within story; corpus = 5 held-out folds, 4,879 picks, 4,845 keys):

| rule | fired on | λ | keys gained (fn_nbl/fn_bl) | keys lost (tp_bl/tp_nbl) | **NET** |
|---|---|---|---|---|---|
| sharp_all_l025 | lexicon rows | 0.25 | 214 (116/154) | 116 (151/21) | **+98** |
| sharp_all_l035 | lexicon rows | 0.35 | 248 (142/189) | 163 (218/28) | **+85** |
| sharp_all_l050 | lexicon rows | 0.50 | 252 (157/206) | 216 (288/39) | +36 |
| sharp_all_l100 | lexicon rows | 1.0 | 255 (162/217) | 262 (346/40) | −7 |
| sharp_nbl_l035 | lexicon ∧ occ_last_pred=0 | 0.35 | 178 (189/55) | 183 (230/19) | −5 |
| sharp_nbl_l100 | lexicon ∧ occ_last_pred=0 | 1.0 | 184 (214/68) | 321 (392/27) | −137 |
| sharp_belowcut_l035 | lexicon ∧ rank ≥ k (pre-bump) | 0.35 | 257 (156/226) | 275 (317/83) | −18 |
| scene_nbl_l100 | fn_nbl-side word family | 1.0 | 203 (383/121) | 983 (1201/83) | **−780** |

Readings. (1) The surgical variants (restrict to non-last rows or below-cut rows) are all **negative**: the rows they promote evict beat-last TPs faster than they recover keys — the non-beat-last population has no positive-margin marker. (2) The only positive margins come from the plain soft lexicon bump at λ ≤ 0.35, and even those gains are majority fn_bl (189/331 gross at λ=0.35) — i.e., the survivor is a weak within-story re-ranking nudge on an existing artifact population, **not** a deterministic annotation rule for the non-beat-last remainder. (3) Dice arithmetic of +98 keys ≈ h +1.7 (from 42.5 → 44.2 pool-wide) ≈ total +0.7 — subject to the paired-CV gate.

## (c) Paired-CV gate

Serving-exact paired GroupKFold(5) (`src/lane_forensic_gate.py`): base arm = `process_album` output; treatment arm = the same reconstruction with the frozen bump applied to stage-2 scores inside the selection (segmentation/types/stage-1/stage-2 untouched — selection is the last step, so the paired delta isolates the rule); official scorer; selection replica asserted serving-exact per album (0 failures). Same harness caveat as (a), shared by both arms. Pre-written adopt rule: paired mean total delta > 2 SE AND > +0.3. Cap respected: exactly 2 gate variants.

| variant | dTotal (paired, n=40) | >2 SE | >+0.3 | dHl | fold dTotals |
|---|---|---|---|---|---|
| **sharp_all_l025** | **+0.748 ± 0.193** | yes (2 SE = 0.386) | yes | +1.870 ± 0.483 | +1.21 +0.37 +0.13 +1.01 +1.02 (5/5 positive) |
| sharp_all_l035 | +0.630 ± 0.252 | yes (2 SE = 0.504) | yes | +1.576 ± 0.631 | +1.01 +0.09 +0.13 +1.12 +0.80 (5/5 positive) |

Base anchors: mean_total 74.15, mean_hl 42.84 — identical to lane D's base arm on the same harness (calibrated). Internal consistency: Δtotal = 0.4 × Δhl exactly for both arms (the rule touches only key selection; cat/seg unchanged by construction). The accounting predicted ≈ +1.7 h from +98 keys; the gate measured +1.87 h — accounting validated.

**DECISION: ADOPT `sharp_all` at λ=0.25** (gate rule passed; λ=0.25 is the accounting peak and the stronger arm). Implementation: one additive constant on the stage-2 score of any row whose TITLE+GIST tokens include a `LEX_SHARP` word, computed inside the selection; 13 tokens, 9 absent from the shipped `_EMOTION_WORDS`; O(1) per photo, no new artifacts, no stage-2 repack (bump is downstream of stage-2).

Transfer caveat (P7/P8 lessons, stated before any build): selection-stage changes transferred at full strength historically (two-stage P4: +1.37 CV → +1.2 server; min_size P3: +0.93 → +0.8) while late-stage component refits did not (P7/P8 ≈ 0.1 of predicted). This is a selection-stage change — favorable class — but it must be server-verified on its own before anything builds on it.

## (d) Verdict

**ADOPT candidate found — and the hunted "deterministic rule in the non-beat-last remainder" does not exist.** Both halves of the answer:

1. **No rule for the non-beat-last misses.** The 982 missed non-beat-last keys are demoted *by construction* (0/982 carry a last-occurrence flag) and their stage-1 scores are healthy (p50 0.430 vs 0.094 after stage-2) — the pipeline's positional prior, not the captions, is what loses them. Their caption signatures are weak (top fn_nbl-vs-fp token lift 2.3x at ~3% coverage; sibling contrast only 140 pairs; facial_expression/scene/entity fields null; numeric sibling contrasts null), and every surgically targeted rule (lexicon∧non-last, lexicon∧below-cut, scene-word family) has a **negative** two-sided net (−5 to −780 keys): promoted non-beat-last rows evict more beat-last TPs than they recover. The permutation controls all passed — association is real, the intervention is not (the two-sided accounting is the decider).
2. **One adoptable rule survived its controls and the gate:** the soft milestone-vocabulary bump (13 frozen words, λ=0.25 on stage-2) — paired **+0.748 ± 0.193 total** (>2 SE, >+0.3, 5/5 folds positive, Δhl +1.87). It is a re-ranking nudge that mostly recovers missed beat-last keys (54-64% of gross gains), not a beat-last-grade artifact for the remainder; net +98 keys comes with −116 evicted TPs on the other side of the ledger.

Headroom note for the parent: even the adopted rule moves h by ~1.9 points of the ~52-point gap; the D1 `ranked_below_cut` mass on beat-last keys (1,768 keys, s1 p50 0.276 — genuinely low stage-1) is the larger, still-unexplained population, and it carries no caption signature we could find. The pipeline-side seam this lane leaves the parent is the s1-vs-s2 inversion on non-last rows (s1 0.430 → s2 0.094), which a learned fix (e.g. stage-2 regularization on `occ_last`) might attack — every hand-built counterweight measured here lost.
