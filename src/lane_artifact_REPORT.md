# Lane ARTIFACT — non-semantic generator-artifact census (2026-12-12, time-boxed)

**Question (US-017, final hunt).** Rank-10 = 89.8 implies highlights ≥ 74.5 even at perfect cat/seg; ours = 47.75. Every caption-semantic family is measured-closed. The never-examined family: **deterministic generator artifacts readable from the 13 input columns without reading caption meaning** — event_id structure, timestamp sub-second structure, Gap_from_prev format, raw-JSON Caption structure, lat/lng precision, row position. Census + honest gate; "no artifact exists" with the census table is an acceptable deliverable.

**Deliverables.** `src/lane_artifact_census.py`, `src/lane_artifact_gap_probe.py`, `src/lane_artifact_boundary_pairtest.py`, `src/lane_artifact_ceiling.py`; data `eval_out/lane_artifact_{features.pkl,census.txt,census.csv,gap_probe.txt,gap_probe.pkl,boundary_pairtest.txt,ceiling.txt}`. Nothing else touched; findings flow back.

**Data.** 40 albums, 57,776 rows, 4,845 keys (8.39%). File order == timestamp order in 40/40 albums (verified). `evt_NNNNNN` sequential from 1 per album.

## (a) Census — per-feature separation (key=1 vs non-key)

Method: per-row feature table (89 features from the 13 input columns), mid-rank AUC pooled / within-album / within-story (micro = pair-pooled, the decision-relevant metric — selection picks k of m inside one story; 1,426 stories). Positive control: the known beat-last artifact reproduces (below). Bar: any feature with within-story AUC ≥ 0.70 not already in the shipped 31-column stage-2 matrix is a candidate.

**Top-20 by within-story micro AUC** (full 89-row table: `eval_out/lane_artifact_census.csv`):

| feature | AUC story | AUC album | AUC pooled | key mean | non-key mean | vs shipped 31 cols |
|---|---|---|---|---|---|---|
| is_title_last_occ | 0.6038 | 0.5896 | 0.5891 | 0.625 | 0.447 | ENCODED (col 26; control — reproduced) |
| is_burst_last | 0.5773 | 0.5631 | 0.5587 | 0.722 | 0.604 | partially (col 26 is story-wide variant) |
| burst_pos | 0.5530 | 0.5694 | 0.5705 | 1.00 | 0.68 | partially (cols 13/14/26) |
| gap_is_s (string class) | 0.5399 | 0.5642 | 0.5645 | 0.815 | 0.686 | NOT encoded |
| gist_raw_len | 0.5360 | 0.5624 | 0.5631 | 134.7 | 129.7 | ENCODED (col 23, same value) |
| gap_dt_diff (Δt_pub − gap_sec) | 0.5357 | 0.5703 | 0.5699 | −689 s | −5643 s | NOT encoded |
| evt_dist_story_last | 0.5286 | 0.4623 | 0.4621 | 26.6 | 101.4 | ≈ cols 5/8 (size, rel_pos) |
| dist_story_end_rows | 0.5286 | 0.4777 | 0.4777 | 25.7 | 29.8 | ≈ cols 5/8 |
| title_seen_before | 0.5256 | 0.5461 | 0.5474 | 0.625 | 0.530 | ENCODED (col 15) |
| raw_len | 0.5192 | 0.5563 | 0.5548 | 479.5 | 465.6 | gist-dominant (col 23) |
| labels_len | 0.5157 | 0.5099 | 0.5118 | 7.57 | 7.49 | ENCODED (col 24) |
| title_len | 0.5108 | 0.5252 | 0.5276 | 24.9 | 24.1 | NOT encoded |
| second-of-minute | 0.5070 | 0.5039 | 0.5042 | 29.88 | 29.63 | NOT encoded |
| evt_mod3 | 0.5060 | 0.5084 | 0.5090 | 1.025 | 0.998 | NOT encoded |
| has_facial_expression | 0.5058 | 0.5278 | 0.5247 | 0.253 | 0.203 | NOT encoded |
| lat_abs_micro_mod5 | 0.5058 | 0.5033 | 0.5038 | 2.018 | 2.000 | NOT encoded |
| lng_last_digit | 0.5027 | 0.5012 | 0.5016 | 4.52 | 4.51 | NOT encoded |
| poi_len | 0.5025 | 0.5047 | 0.5044 | 17.99 | 17.89 | NOT encoded |
| is_story_last_evt | 0.5025 | 0.5032 | 0.5033 | 0.031 | 0.025 | ≈ col 10 (is_last) |
| n_entity_tags | 0.5011 | 0.5028 | 0.5032 | 6.50 | 6.48 | partially (cols 20-22) |

**Dead channels (all ≈ 0.500, no variation, or constant):**

- **event_id modular patterns: DEAD.** parity/mod3/mod5/mod10 all 0.500–0.506 within story. event numbers are a row counter.
- **Timestamp sub-second structure: DEAD.** micro_full AUC 0.5001; micro_is_zero never occurs on any row; micro_lt_1000 rate identical (0.12% vs 0.08%). The µs field is uniform noise.
- **lat/lng precision: DEAD.** lat_dec = lng_dec = 4 decimals on 100% of rows; trailing-digit distributions identical (lat_last_digit AUC 0.5000).
- **Raw-JSON field presence: CONSTANT.** Every caption carries `<TITLE>/<GIST>/<MAIN_ENTITY>/<SCENE>/<REST_ENTITY>` in that order (cap_has_* = 1.0 on 100%), SCENE always has exactly 4 fields, timestamp strings always 32 chars, Labels never equal POI_cat. The generator writes a fixed template — nothing varies to separate keys.
- **gap_val_mismatch / gap_cls_mismatch vs published Δt: degenerate** (mismatch on ~100% of rows — see mechanism below).

**Non-encoded candidates:** the best is **gap_is_s at 0.540**, then gap_dt_diff 0.536, title_len 0.511, second 0.507, has_facial_expression 0.506. **Nothing reaches 0.55; the pre-registered 0.70 bar is missed by every non-encoded feature.** The story_type breakdown (`eval_out/lane_artifact_ceiling.txt`) shows the length-family effects concentrate in Gym Workout / Outdoor Running / Dining Out — content-correlated, not a deterministic stamp.

## (b) Mechanism discovery: two timelines (the one real structure in the channel)

`Gap_from_prev` does **not** describe the published timestamp deltas. The published `timestamp` column is a **re-gridded timeline**: burst photos share the same second (Δt = 0–1 s inside bursts), gaps between bursts are compressed to 80–132 s, and within-story published-gap p95 = 530 s (the number already recorded in `DEFAULTS` comments). The gap **string** preserves the generator's internal semantic timeline: "3s" rapid-fire within bursts, "2m–6m" between bursts of one story, "22h/24h/36h" at story boundaries.

Consequences, all measured:
1. **Boundary oracle in an unused column.** `Gap_from_prev` is an input column the shipped pipeline never reads (`ROLE_CANDIDATES` has no gap role; the boundary model's features are `log1p(Δt_published), poi_ch, aoi_ch, poicat_ch, district_ch, city_ch, labels_ch, log1p(d_km), caption_cosine` — published Δt, not the string). String class vs true transition: P(new_story | h-class) = 0.683 (2,025/2,964 rows), P(new_story | m-class) = 0.114, P(new_story | s-class) = 0.015, base rate 7.4%.
2. **Keys avoid story starts:** P(key | story start) = 0.049 vs base 0.084; h-class rows carry keys at 0.0175 vs 0.098 on s-class. This is the entire content of gap_dt_diff's within-story AUC 0.536 — a boundary-proximity effect the stage-2 matrix already approximates with is_first/rel_pos/log-time-from-story-start (cols 8–12).
3. gap string value = the string's own unit applied to its number (internally consistent; the ms-confusion hypothesis tested and rejected — the "222h"-style rows are exactly the story-boundary rows of the semantic timeline).

## (c) Honest gates

**Boundary gate (pair level, cheap kill — executed before any end-to-end gate).** Pair-level link/no-link test on the non-noise consecutive-pair construction (`fit_boundary_model` layout), GroupKFold(5) by album, per-fold TF-IDF (no text leak), same HGB hyperparams as shipped (`src/lane_artifact_boundary_pairtest.py`, `eval_out/lane_artifact_boundary_pairtest.txt`):

| arm | held-out pair AUC | pair errors/fold (of ~10,490) |
|---|---|---|
| base 9 features (shipped layout) | 0.9995 | 9.4 |
| base + gap-string features (log1p gsec + s/m/h one-hot) | 0.9993 | 10.4 |
| gap-string features alone | 0.9944 | — |

The link/cut decision is **saturated by the existing POI/label/text features** (2–8 errors per fold); adding the gap string flips ~4 pairs per fold and net-worsens errors. With server seg already at **96.5** (P9/P10 probe decomposition) the residual lives in noise-marking/interleaving, which the boundary pair never touches. **KILLED — no end-to-end gate variant spent.** (Also the P7 lesson: boundary-adjacent refits are the class that did not transfer.)

**Keys ceiling (artifact family total).** GroupKFold(5) by album, held-out within-story AUC of the artifact features themselves (`src/lane_artifact_ceiling.py`):

| feature set | HGB within-story AUC (micro) | LR |
|---|---|---|
| A: all 13-column artifact features (54 cols) | **0.598** | 0.556 |
| B: A + true-story position features (71 cols) | **0.674** | 0.657 |

Anchors: stage-1 text model whole-fold OOF AUC 0.804–0.858 (lane_t2); the shipped beat-last feature alone = 0.604. **The entire non-semantic artifact family, held out, ranks keys at 0.60–0.67 within story — a family that cannot produce the rank-10 highlights level (74.5 requires discrimination far above the text models' 0.85), and most of family B is the beat-last structure already shipped as stage-2 column 26.**

**Phase-2 end-to-end gate: NOT entered.** The pre-written go bar (Δhl ≥ +15, 5/5 folds) presumes a candidate with strong per-row separation; no census feature clears even the 0.55 line. Per the kill rule (2 variants), zero gate variants were spent — the pair test was the cheap kill for the only structurally real signal found.

## (d) Verdict

**No generator artifact exists that moves highlights.** Complete sentence by channel:

1. **event_id** (position, parity, mod 3/5/10, distance from story ends): no signal (≤ 0.53, and the only >0.50 entries are story-position effects already encoded).
2. **Sub-second timestamp structure**: no signal — µs field is uniform noise, keys never cluster at specific values.
3. **Gap_from_prev**: the one real structure — a **semantic-timeline preservation** in an unused column with boundary-oracle properties (P(new_story|h)=0.68) — but the boundary decision it could improve is already at 99.95% pair accuracy, server seg is 96.5, and the pair-level gate shows the string net-worsens decisions. Its key-side content (story starts are rarely keys) is a weak (0.54) effect already approximated by encoded position columns.
4. **Raw JSON structure**: fixed template, zero variation in field presence/order; lengths carry only content-correlated (semantic) signal already dominated by the encoded GIST length.
5. **lat/lng precision**: constant 4 decimals, no trailing-digit pattern.
6. **Row position**: the known beat-last artifact (0.604, shipped) is the strongest position signal in the data; nothing beyond it.
7. **Cross-channel (× story_type)**: effects are content-heterogeneous, no category-conditional deterministic stamp found.

The rank-10 highlights ≥ 74.5 signal is therefore **not in the non-semantic artifact family** — it must come from caption semantics at a strength our measured-closed families did not reach, from a data source outside the 13 columns, or from an annotation process (LLM judge) whose "narrative milestone" judgment is only partially encoded in the captions (P0: 88% near-duplicate agreement). For the parent: the gap-string/two-timeline mechanism is documented here as the explanation for why published-Δt boundary features underperform — relevant if segmentation is ever reworked, but with seg at 96.5 and 4/4 transfer failures on the ledger, it is a documentation note, not a build.

Runtime total ≈ 40 min CPU, no GPU, no LLM calls. Kill rule respected: 0 of 2 gate variants spent (pair-level kill sufficed), 6 h limit respected (~2.5 h).
