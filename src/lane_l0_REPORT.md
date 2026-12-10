# Lane L0 — key-photo shortcut audit (non-caption-text signals)

**Question.** Top teams sit at implied highlights 74–81 vs our 46.5. What signal that is
**not caption text** could they be exploiting for `key_photo` selection?
**Script:** [src/lane_l0_shortcut_audit.py](lane_l0_shortcut_audit.py)
(`.venv/Scripts/python.exe -I -X utf8 src/lane_l0_shortcut_audit.py`; runs to completion,
twice verified end-to-end, single-threaded, well under a 10-minute cap on the 57,776-row
corpus; prints everything, writes nothing).
**Corpus:** 40 albums, 57,776 photos, 1,426 true stories, 4,845 keys. Base key rate
8.39% overall; **9.23% among story rows** (Noise rows — 9.1% of photos — carry zero keys).
Every story has ≥1 key; keys/story mean 3.40, max 15.

## Verdict (gates from brief)

| Gate | Result |
|---|---|
| A: any cell with key-rate lift ≥3× base on ≥5% of photos | **no single cell fires** (closest: title-last-of-beat contrast, gap-unit `h`, `daily_life`, story-size tail — see below; each is a 3.3–5.7× *contrast* but the lifted cell itself sits below the 3×/5% bar) |
| B: structure-only in-story AUC ≥ 0.65 | **FIRES for the story-scoped (oracle) model: 0.6710**; inference-available-only model: 0.6122 |

**PIVOT condition met (Gate B).** The exploitable artifact is **positional, not
textual**: the generator picks each key photo as the **last photo of its repeated-title
beat** within the true story. It is cheap to compute and our segmentation can supply the
story scope (lane A: predicted stories match ground truth on 1407/1426, so
story-scoped features are near-available at inference).

## The main artifact: key = last photo of its title-beat

Group rows by (album, story_id, exact `<TITLE>` string) — 26,677 beats, 46% of rows are
the **last** occurrence of their beat. Key rate by beat position:

| beat position | n | key rate | vs base 8.39% |
|---|---|---|---|
| first occurrence of the title | 11,697 | **4.56%** | 0.54× |
| middle occurrences | 17,236 | 7.45% | 0.89× |
| **last occurrence** | 11,697 | **14.92%** | **1.78× (3.3× vs first)** |

Corpus-wide: `title_last_story` rate 11.35% vs non-last 5.84% (single-feature in-story
**AUC 0.6038** — the strongest single feature of the whole audit). 62.5% of all keys are
the last occurrence of their beat (vs 46% base expectation). Album-scoped (no true story
needed) version: first-of-title-in-album 6.53% vs later 9.51%. The generator writes
several sibling photos per narrative beat and stamps the milestone on the temporally
**last** one (file order == timestamp order, 0 inversions corpus-wide).

## Supporting priors (all structure-only, no caption text)

**Gap from previous photo (burst semantics)** — single-feature in-story AUC 0.5404,
strongest inference-available feature:

| gap unit | n | cov | key rate | lift |
|---|---|---|---|---|
| s (≤60 s) | 40,274 | 69.7% | 9.81% | 1.17× |
| m | 14,498 | 25.1% | 5.81% | 0.69× |
| h | 2,964 | 5.1% | **1.75%** | **0.21× (4.8× down)** |

**Caption length** (keys get longer, richer captions): `cap_bytes` last decile 11.55%
(1.38×) vs first deciles 6.6–6.7% (0.79×); `cap_gist_len` last decile 11.58% (1.38×)
vs 6.1–6.3% (0.72–0.75×). Monotone gradient, AUC 0.536 / 0.519.

**Story size dilution**: key rate falls monotonically with true story length —
stories of 8–20 photos: 1.24×; 118–172 photos: **0.23×** (9.8% coverage).

**In-story position**: mild early peak — deciles 1–2: 1.23×/1.15×, deciles 7–8:
0.82×/0.86×; story-first photo 0.59× (2.5% cov); story-last 1.24× (2.5% cov).

**Distance from story centroid** (oracle): >2.5 km from centroid: **0.18×** (10% cov);
<0.25 km: 1.07–1.15×. `dist_prev_km` >0.68 km: 0.68×.

**Labels** (full table in script output; notable cells): `gathering` 1.41× (7.4% cov),
`portrait` 1.34× (12.1% cov); negatives `daily_life` **0.28×** (3.6% cov), `other`
0.64×, `wedding` 0.79×, `food` 0.83× (11.4% cov), `document` 0.71× (9.4% cov).

**POI_cat / AOI_cat**: negatives dominate — `RESIDENTIAL` 0.74× (9.4% cov),
`TRANSIT` 0.40×, `OFFICE` 0.28×, `SUPERMARKET` 0.00× (482 photos, zero keys!);
positives are tiny-coverage (`SPORTS_COMPLEX` 1.39× at 0.1%). `story_type` spread is
narrow: Swimming 1.23× … Wedding 0.88×.

**Clean (no signal — do not waste time):** `event_id` numeric/modulo patterns
(all 0.95–1.07×, incl. last-digit and mod-7); timestamp sub-second values
(uniform microseconds, deciles 0.95–1.12×, last-digit flat; Spearman(frac_us, row
order) ≈ 0 per album → no generation-clock fingerprint; **every** timestamp has
non-zero microseconds, so round-second is vacuous); hour-of-day / day-of-week (weak:
Mon 0.71×, Sun 1.04×); lat/lng decimals and grid rounding; caption JSON formatting
(single key order `TITLE|GIST|MAIN_ENTITY|SCENE|REST_ENTITY` on 100% of rows, scene
always 4 keys, 97.7% byte-identical to canonical `json.dumps`, zero double-spaces —
**no byte-level key marker**). Mild positives: `facial_expression` present 1.22×
(20.8% cov), 2 `<HumanN>` MAIN_ENTITYs 1.54× (1.9% cov), REST_ENTITY empty 1.14×.

## Combination check (Gate B mechanics)

HistGradientBoostingClassifier, structure-only features (labels, POI/AOI cat, gap,
time-of-day, position, geometry, caption-structure counts/lengths — **no caption text**),
5-fold GroupKFold by album (city holdout), OrdinalEncoder fit per fold, pooled
within-story pair AUC (219,503 pairs over 52,498 story rows):

| model | in-story AUC | gate 0.65 |
|---|---|---|
| AVAIL (no true-story, no story_type) | 0.6122 | below |
| ORACLE (+ true story pos/size, title-beat position, story_type) | **0.6710** | **PIVOT** |

Top single-feature in-story AUCs: `title_last_story` **0.6038**, `title_rank_frac`
0.5633, `gap_unit` 0.5404, `cap_gist_len` 0.5360, `cap_bytes` 0.5192,
`cap_title_len` 0.5108. Sanity: constant features score exactly 0.5000, `frac_us`
0.5004 — the pair metric behaves.

The AVAIL model already at 0.61 without knowing true stories shows most of this is
reachable at inference; the oracle +0.06 is the title-beat + story-scope bonus —
and our predicted segmentation reproduces 98.7% of true stories, so it is effectively
available too.

## Manual GIST diff (20 key vs 20 sibling non-key; full print in script output)

Reading 20 key/sibling pairs side by side: keys are framed as **moments** — people
reacting (dancing pair with swinging earrings, friends leaning into a selfie as lights
come up, fireworks finale, grating cheese over pappardelle) — while siblings are
**atmosphere/B-roll** (glass lifts, café receipt, buckets of roses, blurred dancer,
fortress in low cloud). Same-title siblings confirm the beat pattern (oslo
"Flash photos on the floor": key = "close blur of a shoulder … the flash harsh" — the
**later, candid** one; ghent/luxembourg identical-title pairs likewise).

**Vocabulary lift** (doc-level presence in GIST, min count 25, keys vs non-keys):

- Over-represented in KEY gists: `laughing` 10.3×, `smiling` 10.2×, `smiles` 7.9×,
  `landscape` 7.9×, `orientation` 7.0×, `portrait` 5.8×, `clapping` 5.4×, `pose` 4.0×,
  `detailed` 3.9×, `overexposed` 18.7× (n=18 — small).
- Over-represented in NON-KEY gists (the generator's defect/B-roll lexicon):
  `blurred` **0.04×** (2,734 non-key docs!), `tilted` 0.05×, `softly` 0.04×,
  `grainy` 0.11×, `focus` 0.21×, `screen` 0.13×, `empty` 0.06×, `entrance` 0.24×,
  `camera`-prefixed boilerplate.

**Camera/quality words** (in-story base 9.23%): the brief's hypothesis inverts —
`blur` is a strong **negative** (key rate 1.07%, **0.12×**, 5.7% coverage) as are
`focus` 0.22× and `screen` 0.13×. Positive markers are human-emotion/action words:
`laughing` **5.55×** (0.6% cov), `smiling` 5.51× (0.1%), `pose` 3.57× (0.4%),
`toast` 2.80×, `selfie` 2.77× (2.8% cov), `clap` 2.34×, plus framing words
`close` 1.35× / `wide` 1.32× / `crowd` 1.73×; `camera` itself 0.82×.

## What to do with it (for the parent lane to weigh)

1. **Key-photo rerank prior (cheapest, matches the artifact):** add to the existing
   text score a per-story prior ≈ `+w·title_rank_frac` (esp. last-of-beat),
   `+w·log-gist-len`, `+w·[gap unit = s]` − `w·[gap unit = h]`,
   `−w·[Labels ∈ {daily_life, document, food, wedding}]`,
   `−w·[POI_cat ∈ {RESIDENTIAL, TRANSIT, OFFICE, SUPERMARKET}]`,
   `−w·large-story-size`. All computable at inference; story scope from our own
   segmentation (98.7% faithful per lane A).
2. **GIST defect-word suppressor** (caption text, but single-token cheap): down-weight
   captions containing `blurred/tilted/grainy/focus/screen/softly`; up-weight
   `laughing/smiling/pose/selfie/toast/clap`. The 0.04–0.12× families cover ~10% of
   photos with ~10–25× rate contrasts — likely the biggest single bucket after the
   beat-position prior.
3. Do **not** bother with event_id, microseconds, time-of-day, coordinates, or JSON
   byte-formatting — measured flat.

## Caveats

- ORACLE features use true `story_id`; at inference they ride on our predicted
  segmentation (1407/1426 stories matched — lane A), so 0.671 is an upper bound with
  small bleed, not an unreachable ceiling.
- GroupKFold holds out whole cities; per-album key-rate spread is tiny (0.76–0.94×),
  so the score is not riding album identity.
- Gate A's literal 3×-on-≥5% bar is met by no *cell*; the pivot case rests on
  Gate B + the compound of ≥2× *contrasts* listed above (beat last-vs-first 3.3×,
  gap-h 4.8× down, `blurred` ~25× down at 5% doc coverage, story-size tail 4.3× down).
- Bug notes for anyone reusing the code: `event_id` strings collide across albums
  (numbering restarts per album) — title-beat grouping must key on row index, not
  `event_id` (first version of this audit got all-`title_first` from exactly that).
