# Handoff: TechArena 2026 Smart Photo Album

## Recommended if an extra attempt is granted · December 13

Use **`submissions/submission_focus.zip`**, SHA-256 prefix `5204749409007709`. Focus scored **98.8480 and 98.8332** in whole-album validation. The two distinct-title albums averaged **84.0601** and the other 38 averaged **99.6185**. The best reported server result remains **93.8** for Adaptive. No submission was made.

Continuity fits overlapping caption terms together and checks whether a title change starts a new scene. Focus learns subject limits on training albums and compensates for a head angle being counted as a camera defect in more than one caption field. Both changes leave story assignments and types intact. Against Gestures, Focus improved 14 albums on one split and 16 on the other, with no declines. Against Continuity it lost two albums per split.

The two historical server scores are compatible with results below and above 96.3. Reweighting local albums to reproduce both reported scores exactly, with at most 10% weight on any one album, gives **96.21 to 97.99**. These are extrema under a particular assumption. New caption styles or lower accuracy within a style can fall outside that range. Only two distinct-title albums informed repeated experiments.

Rebuild with `.venv/Scripts/python.exe -u hunt_out/build27.py`. Add `--cv sorted` or `--cv rotated` for whole-album scores. Check the extracted ZIP with `hunt_out/validate18.py --focus --inputs`. See [US-032](work/items/US-032.md) for the comparison, exhaustive searches and limitations. Preserve all earlier archives.

## Earlier Gestures candidate · December 13

The previous archive is **`submissions/submission_gestures.zip`**. Its SHA-256 starts with `421dbeb64199daad`. No attempt was used to produce this candidate.

Gestures scored **98.6508 and 98.6442** on the two whole-album splits. It improved both difficult albums from an average of 82.31 to **83.78**. The other 38 albums kept identical predictions. Intervals corrects interruptions in a story using elapsed time and nearby venues. Gestures then changes which frame represents a selected burst. In each split it gained six true highlights and lost one.

Repeating the average gap from Context and Adaptive gives 95.72. If only the share of difficult albums changes and reaches 20%, the estimate is 96.30. This leaves no margin. The server mix is unknown and the two difficult development albums have already informed many experiments. **96.3 remains unverified.**

Build with `.venv/Scripts/python.exe -u hunt_out/build25.py`. Add `--cv sorted` or `--cv rotated` to score held-out albums. Check the extracted archive with `hunt_out/validate18.py --gestures --inputs`. See [US-031](work/items/US-031.md) for tests, hashes, and the grouping-only alternative `submissions/submission_intervals.zip`. Preserve earlier archives.

## Earlier Spacing candidate · December 13

The previous archive is **`submissions/submission_spacing.zip`**. Its SHA-256 starts with `bd576c56efb5f937`.

Spacing scored **98.5813 and 98.5668** on the two whole-album splits. It gained 0.2801 points on average over Occasions. All ten fold means improved. Spacing changes only highlight selection. It separates nearby scenes, preserves subject variety when filling a minimum and avoids redundant portraits in stories with mostly distinct titles.

The two distinct-title albums averaged 82.31 and the other 38 averaged 99.43. If the last two local-to-server gaps average out, Spacing would score **95.64**. With the observed performance within each style and a 15% share of distinct-title albums it would score 96.86. At 20% it would score 96.01. These are separate assumptions. **96.3 remains unverified.**

Build with `.venv/Scripts/python.exe -u hunt_out/build23.py`. Add `--cv sorted` or `--cv rotated` to score held-out albums. Check the extracted archive with `hunt_out/validate18.py --spacing --inputs`. See [US-030](work/items/US-030.md) for the digest, stress tests and remaining errors. Preserve earlier archives.

## Earlier Occasions candidate · December 13

The previous archive is **`submissions/submission_occasions.zip`**. Its SHA-256 starts with `ef574350d792a5b7`.

Occasions scored **98.2945 and 98.2935** on the two standard whole-album splits. On each it improved 10 albums, tied 30 and lost none against Consensus. The two hardest albums rose from 80.66 to 82.10. Most of the improvement on those albums came from identifying more bursts containing a highlight. The other 38 averaged 99.15.

Only two development albums have mostly distinct titles. The gain on them weakens when facial expressions are removed and disappears when only titles and gists remain. Holding the observed performance within each style fixed, a 15% share of difficult albums gives 96.59 and a 20% share gives 95.74. The server mix is unknown.

Build with `.venv/Scripts/python.exe -u hunt_out/build21.py`. Add `--cv sorted` or `--cv rotated` for scores. Use `hunt_out/validate18.py --occasions --inputs` to check the extracted archive. [US-029](work/items/US-029.md) has the full digest, stress tests and commands. Preserve all previous ZIPs.

## Earlier Consensus candidate · December 13

The earlier **`submissions/submission_consensus.zip`** scored **98.1651 and 98.1489** on the two whole-album splits. Its mean of **98.1570** clears the local target and gains 1.1433 points over Balance. The largest improvement came from ranking photos against the final set of highlights selected for a story.

Consensus also averaged **98.01 by album size** and **98.10 by calendar quarter**. The same 40 albums informed the design and all validation groups. Only two have mostly distinct titles. The other 38 averaged 99.08, while those two averaged 80.66. Reweighting that style to 15% of albums gives 96.32 and 20% gives 95.39, assuming unchanged performance within each style. The server mix is unknown and 96.3 remains unconfirmed.

Build with `.venv/Scripts/python.exe -u hunt_out/build19.py`. For scores, add `--cv sorted` or `--cv rotated`. Run `hunt_out/validate18.py --consensus --inputs` to check the archive with shuffled rows, renamed IDs and compact JSON. See [US-028](work/items/US-028.md) for the exact ZIP, comparisons, dependencies and stress tests. The earlier `submissions/submission_variety.zip` scored 98.1225 with the same models and no distinct-title adjustment.

## Earlier Balance candidate · December 13

The unsubmitted `submissions/submission_balance.zip` is preserved.

Balance averaged **97.01 locally**, gaining 0.37 over adaptive on the same 40 albums. Each of the ten fold means improved. Almost all of the remaining loss is in highlights. Both albums with mostly distinct titles are unchanged. More examples of that style could reduce the server score substantially. [US-027](work/items/US-027.md) records the exact ZIP, commands, checks and limitations.

Run `.venv/Scripts/python.exe -u hunt_out/build17.py` to rebuild. Add `--cv sorted` or `--cv rotated` for the two local scores. Use `hunt_out/validate16.py --balance` to verify the archive and compare both with the adaptive results.

## Latest server result · December 13

**93.8/100 on the server** for submission 58577, up 1.4 points from 58550 and 1.2 short of the 95 goal. The team reported zero attempts left. The next reset at 00:00 CET on December 14 falls five minutes after the stated deadline.

The team uploaded `submissions/submission_adaptive.zip`. The verified local copy is `submissions/best_submission_20261213_sub58577_93.8.zip`. Preserve the scored archives and sequence ZIP. Rebuild adaptive with `.venv/Scripts/python.exe -u hunt_out/build15.py`. For scoring, add `--cv sorted` or `--cv rotated`.

Adaptive scored **96.61 and 96.67 locally**, averaging 2.84 points above the server result. The server reported only a total. See [US-026](work/items/US-026.md) for the digest and validation. The remaining sections record earlier decisions.

## Earlier sequence candidate · December 13

Rebuild `submissions/submission_sequence.zip` with `.venv/Scripts/python.exe -u hunt_out/build13.py`.

Sequence scored **96.52 and 96.51 locally**. Its gains over 58550 on those splits were 1.01 and 1.18 points. The only two albums with mostly unique titles are much harder, and the hidden mix is unknown. The gains fall short of the 2.6 points needed to reach 95 on the server if the earlier local gap persists. [US-025](work/items/US-025.md) records the exact archive, additional validation splits and limitations.

## Earlier sessions candidate · December 13

`submissions/submission_sessions.zip` is unsubmitted. Rebuild with `.venv/Scripts/python.exe -u hunt_out/build10.py`. It scored **95.91 and 95.81 locally**. [US-024](work/items/US-024.md) includes archive checks and simulations under changes of caption style.

## Earlier mixed candidate · December 13

The archive `submissions/submission_mixed.zip` is also unsubmitted. Rebuild with `.venv/Scripts/python.exe -u hunt_out/build9.py`. Two build runs agreed byte for byte.

The mixed model scored 95.88 and 95.78 across two sets of five folds on the same 40 albums. It improved every fold over 58550. It also fixed a large loss when combining albums of different caption styles in a simulation. We do not know whether that case appears on the server. [US-023](work/items/US-023.md) records the paired comparisons and archive checks. The 95 goal remains unconfirmed.

## Earlier coverage candidate · December 13

`submissions/submission_coverage.zip` passed the isolated runner and scored 95.79 and 95.70 in album-held-out tests. See [US-022](work/items/US-022.md) for its hash and results. All five folds improved on each split. The gain of 0.28–0.37 was smaller than the 2.6 points needed at the time.

## Previous server result · December 13

**92.4 on the server** for submission 58550. The team uploaded `submissions/submission_context.zip`. Preserve the identical archive `submissions/best_submission_20261213_sub58550_92.4.zip`.

Start with [the experiment record](work/items/US-021.md) and [the model notes](../hunt_out/FINDINGS.md). The new entry points are `hunt_out/build7.py` and `hunt_out/cv7.py`. Local five-fold totals were 95.51 and 95.33, both materially optimistic. Replacing the alphabetic folds with a second permutation tests sensitivity to the split. Both runs reuse the same albums.

## Historical handoff before submission 58550

Written 2026-12-13 ~05:10 CET for the next agent. The deadline is **2026-12-13 23:55 CET**. The goal set by the user is a server score of **at least 95**.

## 1. Where things stand

| | |
|---|---|
| Server best | **89.3** (submission 58545). ZIP: `submissions/best_submission_20261213_sub58545_89.3.zip`, sha256 `73e7925b…de0`. The same file is `eval_out/choice/submission_unique.zip`. |
| Previous | 88.7 (58542, `…sub58542_88.7.zip`), 84.7 (58532), 76.2 (the per-photo ranker era) |
| Leaderboard | top six teams at 95.7 to 96.3, rank 10 at 92.6, the team named "Baseline" at 87.0 |
| Submission slots | 5 per day, 15 min apart, the best one counts (a failed try costs nothing but the slot). As of 05:16 CET Dec 13: **2 slots left today**. The user uploads ZIPs; you cannot. |
| Upload | the user replaces the file on the Agorize form; the score arrives in the team chat |

Score = 0.3·categorization + 0.3·segmentation + 0.4·highlights, averaged per album (`kit_dl/local_score.py` is the official scorer).

Server decomposition:
- Measured earlier with probes: cat 93.8, seg 96.5.
- Highlights implied: 47.75 (76.2 build), 69.0 (84.7), 79.0 (88.7).
- The 89.3 build adds the balanced type model (out-of-fold cat 93.96 → 95.95).

**What 95 needs:** with cat ≈ 96 and seg ≈ 96.5, highlights must reach about 93 on the server; we are at about 79.

## 2. The shipped system (89.3)

The base is `solution_pipeline.py` (repo root): segmentation (learned boundaries, noise-first), story types, count model. `hunt_out/build6.py` copies it, patches in the highlight selector and the type changes, and writes the ZIP.

- **Selector code:** `hunt_out/serving5.py`, embedded verbatim: `scene_candidates4`, `unique_keys`, `scene_keys_rerank`. Model pickle `pipeline_data/scene_choice_rerank.pkl` (= `eval_out/choice/rerank_model.pkl`).
- **Selection logic:**
  1. Scenes inside predicted stories. Templated albums: a new scene at each non-variant gist suffix. Other albums: same title or Δt < 46 s.
  2. Row score = integer caption-cue weights (75 terms, `round(w/1.07)` of the pairwise fit in `hunt_out/research/fit.py`) + 0.5 for non-first shots of a scene.
  3. Best shot per scene (ties: latest), then title dedupe → one candidate per scene.
  4. HGB re-ranker over candidates: 144 features + predicted story type + subject tag.
  5. Quota from the count model. Stories with quota < 4 take the top `goal`. Bigger stories keep the top 3 plus candidates with p > 0.45.
  6. Unique-title albums (title-unique ratio > 0.6, not templated) use `unique_keys`: bursts with Δt < 30 s or the same title, first shot +2, people +2.
- **Type model:** `LogisticRegression(class_weight="balanced")` on the shipped word+char TF-IDF, and `DEFAULTS["serve_flattened_type_text"] = True`.

**Rebuild chain** (artifacts in the gitignored `eval_out/choice/`; all exist on this machine):
1. `hunt_out/research/profile2.py`: the research frame `profile2.pkl`. It needs `eval_out/review_ref_*.csv` from `hunt_out/baseline.py`.
2. `hunt_out/research/fit.py`: `coefboth.npy`, the integer weights.
3. `hunt_out/train_choice.py`: `model_all.pkl`, which holds the variant suffixes.
4. `hunt_out/train_rerank.py`: `rerank_model.pkl`, OOF 83.17, with a serving/training parity check.
5. `hunt_out/build6.py`: parity, build, isolated runner, 40-album official scoring.

Run everything from the repo root with `.venv/Scripts/python.exe -u …` and `OPENBLAS_NUM_THREADS=1`. Every build script checks that the embedded code flags exactly the same rows as the research code (0 mismatches) before writing a ZIP. Keep doing that.

## 3. How to measure (and how much to trust it)

- **Research frame:** `hunt_out/research/div.py` imports `fit.py`, which imports `explore.py`; together they give `d`, the design matrix `A`, and `predict()` / `quality()`. `quality()` prints album-mean highlight Dice by family (template / plain / unique) on **predicted stories with predicted quota**: the deployment setting.
- **Re-ranker harness:** `hunt_out/train_rerank.py` provides `collect()` (candidates + features) and `select()`. Saved OOF probabilities: `eval_out/choice/rerank_p_tt_d.npy`.
- **Honest estimate:** the fully nested CV (`hunt_out/research/nested_cv.py`) gives **82.12** vs 83.17 for the usual OOF protocol, which reuses all-album integer weights. The server is still about 3 lower (79). Transfer gap by selector: old per-photo ranker +0.4, scene selector −2.8, re-ranker −4.2. Expect the server to discount any local gain.
- **Out-of-fold by family** (seg / cat-balanced / highlights): templated 97.1 / 98.5 / 89.5, plain 95.9 / 93.7 / 82.3, unique 81.4 / 86.0 / 21–33.
- **Test-set mix:** the 89.3 result (+0.6, as predicted for a training-like mix) says the hidden test set looks like training: about 55% templated, 40% plain, 5% unique. Key density also matches training: the old ranker transferred exactly at counts near round(n/10).

## 4. What is known about the data generator

Album families, detected per album by the pipeline:
- **Templated (22/40):** titles like "Second shot of X", "Close view of X"; gists built from templates with a final variant clause.
- **Plain (16/40):** LLM-written captions; bursts repeat the same title with a varying trailing clause.
- **Unique (2/40, Bologna and Krakow):** natural captions; titles change inside a burst.

Keys:
- **One key per scene/beat** (only 1 of 6,484 templated scenes holds two). Choosing the right shot inside a key scene is solved (97.6% right). **The whole problem is which scenes are keys.** Missed scene vs wrong shot: 166 vs 58 (templated), 347 vs 63 (plain).
- **Count:** k = round(n/10) in 97% of plain stories. Templated: 80%, and every miss is a shortfall that grows with size and depends on type (wedding 6–8, hiking 3–5, festival 5–6; Dining Out never short). Perfect counts are worth only +1.2 highlights.
- **Quality clauses (templated final clause):** 19 clauses are never keyed in 30+ occurrences each (thumb, hand covers the lens, tilted, blurred, screen visible, eyes closed, grainy, "shoulders relaxed", "one arm extended toward the lens", ...). "the subject smiles" / "landscape orientation" / "portrait orientation" are 0.38–0.46. Plain albums show the same in free text: "laughing" 0.81 inside key beats; blurred, tilted, thumb ≈ 0.
- **Priority of generic templates** (recurring templated moments, same story type): almost strict. The lower-priority one wins in 2.9% of pairs (35% for shuffled labels). Example: festival "Programme view" outranks "Ticket view", and the ticket is keyed mainly when k ≥ 5–6. Our picks already respect this order (42/1369 violations vs 40/1422 in the truth).
- Templated museum stories: the person moment is always keyed, documents never. Album-specific landmark moments are keyed at 0.3–0.9 by type × tag; among landmarks, earlier ones win in 66% of pairs.
- **Keys are not "highlights" in the human sense.** In both graduation stories (Barcelona, Naples), receiving the diploma is never a key; crowds, the hall and bouquets are. A blind moment-level LLM pick matched 2/4.
- **Weak signals, already used:** scene size (key rate 0.1 for single shots up to about 0.65 for 8+), first beat of the story, a noise row right after the photo (templated 0.15 vs 0.085).
- **No signal at all:** event ids, microseconds, coordinates (precision, distance to the story median), JSON layout, Gap_from_prev (it is just the rounded published Δt in 40/40 albums), intra-burst timing, MAIN_ENTITY attributes, REST_ENTITY, SCENE fields, k-means medoids, centrality.

## 5. Measured and rejected

Full list with numbers: `hunt_out/FINDINGS.md`; scripts: `hunt_out/research/`. Highlights OOF unless noted; the reference is 83.17.

| Idea | Result |
|---|---:|
| Frozen bge-small embedding score (feature) | 83.04 |
| bge score alone | 46.8 |
| Title-template target encoding | 82.99 |
| Bagged HGB | 83.05 |
| Two-stage stacking | 83.20 |
| Pairwise HGB re-ranker | 79–80.5 |
| Full-JSON TF-IDF LR | 83.03 |
| Type-crossed word LR | 82.89 |
| Bradley-Terry moment priority | 83.06 |
| Noise adjacency + subject repetition + OOF clause tiers | 83.06–83.10 |
| Templated-only re-ranker | templated 88.85 vs 89.46 |
| Generator-style "top-N rows then dedupe" | templated 26–52 |
| Prefix-merged subject dedupe | templated 84.9 |
| Quota floors / top / min_goal / per-family thresholds | within ±0.15 |

Other components:
- Location tokens in the type model: worse.
- Type model stacked with POI/AOI/label context: 94.96 vs 95.95.
- POI-alternation story split: segmentation 95.8 → 89–90.
- Unique albums: burst LR 31.5; even with the right bursts, taking the first shot reaches only 56.

The earlier campaign (before the scene selector) also closed: per-photo TF-IDF, transformer BCE, listwise, burst models, the corpus-generation dataset, and the generator-artifact census (`docs/notes/submission-log.md`, `src/lane_*_REPORT.md`).

## 6. Ideas not yet tried, best first

1. **Fine-tuned cross-encoder with story context** (GPU: RTX 4050 6 GB, but both venvs have CPU-only torch, so install a CUDA build first). Score each candidate scene against the story's other scenes, with a listwise loss inside stories. Serving limits: ONNX, 1 CPU core, 60 s per 10k photos, ZIP ≤ 50 MB (now about 22 MB; `tf_model.onnx` 4.5 MB is unused). Score only candidates (about 25% of rows). Odds: frozen embeddings carried nothing, and labels contradict obvious semantics.
2. **Plain stories with k ≥ 5** miss 20–34% of keys (k ≤ 4: about 9%). Whatever orders the middle of long stories is the largest single error pool.
3. **Segmentation:**
   - About 4 points of seg headroom.
   - Noise marking alone is worth about +0.8 seg; templated "splits" are mostly real story photos marked Noise (Riga, 38 rows).
   - Merges and splits: the story count is wrong in 18 of 40 albums.
   - Interleaved stories are rare (10 stories in 4 albums).
   - Better stories also help highlights: true stories with true k gave +3.
4. **Categorization:** about 4 points left. Out-of-fold errors are mostly plain albums: festival vs Dining Out / Museum / Birthday, skiing vs hiking (Oslo), beach vs swimming. About 0.9 points come from noise rows.
5. **Transfer gap:** server −3 below the nested CV. Candidates: in-sample choices (the 75-term list was chosen by looking at all albums), and features built with in-sample predicted types and counts during training.

## 7. Rules and traps

- **`solution_pipeline.py` must stay standalone:** stdlib, numpy, pandas, scikit-learn 1.9.1; onnxruntime only lazily inside the transformer seam. Models load from `pipeline_data/`. A ZIP holds only `solution_pipeline.py` + `pipeline_data/`.
- **The repo is public on GitHub:** commit locally, **never push** without the user's explicit OK (competition in progress). Never commit `train/`, `test/` or `eval_out/`. Commit by explicit path; other sessions share this tree.
- **Never contact organizers or other participants** (user rule). Reading public pages is fine.
- **pandas 3:** parse timestamps per element (`_parse_timestamps`), never a bare `pd.to_datetime`.
- **Git Bash heredocs collapse backslashes:** write regex-heavy scripts with a file-writing tool, not a heredoc.
- **CV-harness lazy-load trap:** see `AGENTS.md`; segmentation inside `process_album` lazy-loads the all-40 boundary model.
- **Submission order:** the best counts. Use the remaining slots only on candidates with a real out-of-fold gain, ideally ≥ +1 total, since small gains have not transferred.

## 8. In flight when this session stopped (2026-12-13 morning)

- **Transformer long shot, ready to run:**
  1. CUDA torch was being installed into a separate venv `.venv-gpu/` (gitignored). The install log is `eval_out/choice/gpu_install.log`; check that it ends with `torch … cuda True`, or rerun the install command at the top of that log.
  2. Candidates are already exported: `eval_out/choice/cands.jsonl` (14,152 rows, from `hunt_out/research/export_cands.py`).
  3. Train with `.venv-gpu/Scripts/python.exe -u hunt_out/research/tf_listwise.py`: MiniLM-L6, listwise loss per story, 5-fold OOF → `tf_oof.npy`.
  4. Evaluate with `.venv/Scripts/python.exe -u hunt_out/research/tf_eval.py`: alone, z-blend, and as a re-ranker feature, against 83.17.
  5. Ship only on a clear OOF gain; serving would need ONNX int8 + the embedded WordPiece tokenizer + a latency guard.
- **Also measured this morning** (`hunt_out/FINDINGS.md`, last section):
  - re-ranker capacity sweep: 80.2–83.2;
  - noise style classifier: about +0.09 total, not integrated;
  - owner / kind / Labels / kNN / expected-F1 features or rules: all flat.
