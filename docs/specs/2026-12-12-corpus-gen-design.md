# corpus-gen — a competition-format corpus at 10× scale

**Date:** 2026-12-12 · **Status:** approved design (user-approved 2026-12-12) · **Goal framing:** capstone/portfolio asset; explicitly NOT a server-score lever before the Dec 13 deadline.

## 1. Problem and goal

The competition pipeline is metadata-only: 13 input columns (event_id, timestamp, Gap_from_prev, Labels, POI, POI_cat, AOI, AOI_cat, city, district, lat, lng, Caption — the Caption in the competition annotator's JSON template) plus three ground-truth columns (story_id, story_type, key_photo). All models are fitted on the kit's 40 albums (~62k photos, ~1,426 stories, 4,845 key photos, ~8.5% noise) — a corpus small enough that late-stage component changes measurably fail to transfer to the hidden test albums (the P7/P8/P12 transfer-failure pattern).

**Goal:** construct ~10× more data **in the competition's exact format** — 400 albums / ~600k photos — with hybrid content (kit-recombination volume + LLM-diversity layer) and hybrid labels (structure labels by construction; key labels from a validated LLM annotator). The corpus trains and tests the models past 40-album saturation and is the deliverable's capstone portfolio asset.

**Non-goals:** moving the leaderboard score before Dec 13 (the transfer evidence forbids relying on it); image-based data of any kind (the pipeline is metadata-only); personal-data redistribution (source datasets are public aggregated research sets; the output drops user identifiers).

## 2. Format contract (what "exact format" means)

Every generated album TSV must carry:

- The 13 input columns with kit-compatible value formats: ISO timestamps (the kit's mixed-precision style), `Gap_from_prev` computed between consecutive rows, `Labels` from the kit's 19 story categories, `POI`/`POI_cat`/`AOI`/`AOI_cat`/`city`/`district` from real venue data, `lat`/`lng` real, `Caption` a parseable JSON string in the kit's exact field template (TITLE/GIST/MAIN_ENTITY/SCENE/REST_ENTITY — the template's literal structure is copied from real kit rows at build time).
- The 3 label columns: `story_id` ("s0"… or "Noise"), `story_type` (one of the 19 categories), `key_photo` ("Y"/"-").
- Statistical conformance to the kit (the drift budget, §6): story sizes 40-48 photos, single-POI stories, 1-4-shot title bursts with one-clause sibling GIST deltas, ~8.5% Noise rows, album row counts ~1,200-2,000, per-field token distributions within the drift budget of the kit's.

## 3. Architecture — five stages

### Stage 1 — skeleton synthesis (`dataset/gen_skeleton.py`)

Input: the Foursquare global check-in dataset (Yang Dingqi's 33.3M-check-in release, or the Figshare 22.8M mirror; direct fallback: the Kaggle NYC/Tokyo subsets). Each row: user, venue, venue category, lat/lng, UTC timestamp.

- Split each user's check-in stream into **trips** (inter-check-in gap > trip threshold). A trip of the right length becomes one album candidate. The trip threshold is calibrated at build time so the generated album row-count distribution matches the kit's (checked by stage 1's validation report, not assumed).
- Cluster a trip's check-ins into **stories**: one venue-cluster = one story (single-POI semantics); stories keep real lat/lng/city/venue-name/category.
- Expand each story into **40-48 photo rows**: timestamps synthesized within the visit window (gaps consistent with the kit's gap distribution), bursts assigned in stage 2, Noise rows injected at the kit's rate.
- Field mapping: venue → POI, venue category → POI_cat (mapped into the kit's POI_cat vocabulary by a keyword/embedding mapping, drift-checked), AOI/AOI_cat = the enclosing area per the kit's semantics (verified from real kit rows at build time), city/district = the venue's city (reverse-geocoded or Foursquare-provided), Labels = the story's category mapped into the kit's 19.
- **Validation:** the skeleton-vs-kit statistical report (story sizes, gap distributions, POI repetition, per-city coverage) before stage 2 starts.

### Stage 2 — caption generation (`dataset/gen_captions.py`)

Two layers per the approved hybrid:

- **Volume layer (kit recombination):** per-field generative models learned from the kit's 62k captions — TITLE vocabulary conditioned on story category and POI, GIST clause structure (base clause + one-clause sibling deltas within bursts), MAIN_ENTITY/SCENE/REST_ENTITY vocabularies per category. Captions reference the skeleton's real venue names.
- **Diversity layer (~25% of stories):** travel titles/tags mined from a YFCC100M metadata slice, adapted into the template by the free gateway LLM (batched), drift-checked. The diversity fraction auto-reduces if the drift budget (§6) is exceeded.
- Noise captions (~8.5% of rows): sampled from the kit's own noise-caption distribution (learned separately — noise rows have a distinguishable style).

### Stage 3 — key labels: the validated annotator (`dataset/gen_labels.py`)

- **Validation gate (before any new labeling):** the annotator predicts keys for the kit's own 1,426 stories from kit captions; agreement is measured against the 4,845 real key choices. **Bar: ≥80% agreement.** Three prompt variants maximum (few-shot with real kit examples included in the prompt); on failure the corpus ships structure-only (the ranker stays kit-trained) — the pre-approved fallback.
- **Channel:** the tetrazero LiteLLM gateway's free OpenRouter route (`openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`, plus up to 2 rotated free models), batched 10-20 stories per call. **Paid quotas (Zai, claude subscription, gemini keys) are prohibited for this workload.** Local ollama is the unlimited fallback channel if free-tier rate limits stall the run.
- On pass: the annotator labels all ~14,300 new stories (~900 batched calls, ~2 h wall-clock at free-tier rates).

### Stage 4 — validation harness (`dataset/validate_corpus.py`)

- **Schema validation:** columns, JSON parseability, value-format conformance, burst statistics.
- **Drift validation:** per-field token distributions, story-size distribution, gap distributions, noise fraction — each within the §6 budget.
- **The re-gate:** the noise/boundary/count/type models retrained on kit+corpus vs kit-only, evaluated on the kit's held-out folds — **acceptance = non-degradation on every model**. The ranker (proxy-labeled) is measured the same way: held-out kit AUC/Dice non-degrading vs the kit-trained ranker.
- Honest scoping, stated in the report: the re-gate proves **non-degradation and diversity coverage locally**; server transfer is the server's verdict and is claimed by no one.

### Stage 5 — splits and packaging

- 400 albums → **320 train / 80 eval**; the eval slice is never trained on and is the corpus's own honest test set.
- Packaging: kit-format TSVs under `data/corpus/` (gitignored — data, not code), a **manifest** with per-album provenance (source venues, caption layer, annotator run id), licensing/provenance notes (Foursquare research-use license; YFCC100M CC licenses; no personal data in the output).

## 4. Data sources and licensing

| Source | Role | License / access |
|---|---|---|
| Foursquare global check-ins (Yang) / Figshare mirror / Kaggle subsets | Album skeletons: real POI sequences, categories, lat/lng, timestamps | Research-use; no personal data in the output |
| Foursquare OS Places (HuggingFace) | Venue-name enrichment | Open license |
| YFCC100M metadata slice (12.5 GB TSV, subset download) | Diversity-layer raw material (travel titles/tags) | CC-BY / CC-BY-SA per row; recorded per row in the manifest |
| The kit's 40 albums | Style anchor: caption templates, per-field vocabularies, burst/noise statistics | Competition-provided |

## 5. LLM channels

- Primary: tetrazero LiteLLM gateway → OpenRouter free route(s). Batched 10-20 stories/call; rotated across ≤3 free models.
- Fallback: local ollama (not installed; install on demand) — unlimited, slower.
- Prohibited for this workload: Zai, claude subscription, gemini keys (paid quotas).
- Opus (user-directed) for design review and ideation only.

## 6. Drift budget (pre-set, not post-hoc)

Per-field token distributions: chi-square or KL against the kit's, threshold fixed in `dataset/drift_budget.json` BEFORE generation (initial values derived from the kit's own split-half variance — the kit vs itself gives the noise floor; the budget = 2× that floor). The diversity layer's fraction auto-reduces (25% → 15% → 10%) on breach; below 10% the layer is dropped and the corpus ships recombination-only. The same budget governs the story-size and gap distributions.

## 7. Acceptance criteria

1. The corpus exists: 400 albums / ~600k rows in the exact format, schema- and drift-validated.
2. The annotator gate is measured and recorded (agreement % vs the 4,845 kit keys); the key-label decision (annotated vs structure-only) follows the pre-set bar.
3. The re-gate report: kit+corpus vs kit-only, non-degradation on every model, on the kit's held-out folds.
4. The manifest + provenance/licensing notes exist.
5. The corpus, manifest, and reports are committed (data gitignored, scripts+reports committed).

## 8. Risks and pre-approved mitigations

| Risk | Mitigation |
|---|---|
| Annotator agreement < 80% after 3 prompt variants | Structure-only corpus ships (pre-approved fallback) |
| Caption style drift beyond budget | Diversity fraction auto-reduces; recombination-only floor |
| Foursquare mirror unavailable | Kaggle NYC/Tokyo subsets scale the corpus down proportionally |
| Free-route rate limits stall annotation | Batch more stories per call; rotate free models; ollama fallback |
| Category mapping mismatches | Keyword mapping validated against the kit's POI_cat distribution before bulk use |
| Retrained models degrade on kit folds | The re-gate blocks acceptance (non-degradation is the bar) |

## 9. Deliverables

- `dataset/gen_skeleton.py`, `dataset/gen_captions.py`, `dataset/gen_labels.py`, `dataset/validate_corpus.py`, `dataset/drift_budget.json`
- `data/corpus/` — 400 kit-format album TSVs + manifest (gitignored data)
- `dataset/corpus_report.md` — the validation/agreement/re-gate report
- A README section documenting the corpus as the capstone asset
