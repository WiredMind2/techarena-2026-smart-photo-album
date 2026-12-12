# corpus-gen report — the capstone dataset experiment

**Date:** 2026-12-12 · **Spec:** `docs/specs/2026-12-12-corpus-gen-design.md` (user-approved) · **Outcome: built, measured, REJECTED for model training — documented as the capstone negative result.**

## The question

Would a 10× corpus in the competition's exact format improve the models' generalization past the kit's 40-album saturation? The campaign's transfer failures (P7/P8/P12) said local CV gains don't reach the server; the hypothesis was that more data fixes the root cause.

## What was built (stages 1-2)

- **397 albums / ~600k rows** in the exact competition format (16 columns, the nested caption JSON template, `activity_N` story ids).
- **Skeletons from real data**: Foursquare global check-ins (33M visits) → real POI visit sequences per user per city → trips → single-POI stories → photo rows; venue categories mapped into the kit's 155-value POI_cat vocabulary (TF-IDF nearest-neighbor, 69.3% venue coverage).
- **Captions by kit-burst recombination** (481,210 rows): the kit's 31,339 real caption bursts re-assembled into new stories by category — style-perfect by construction (the kit's captions are venue-agnostic scene descriptions, verified).
- Structure labels by construction (stories, boundaries, types, noise); key labels deferred to the validated annotator.

## Stage 4 — the honest measurements

| Check | Result | Verdict |
|---|---|---|
| Schema (397 albums) | 0 failures | PASS |
| Caption drift (title/gist TV) | 0.096 / 0.064 vs budgets 0.618 / 0.383 | PASS (well within) |
| Story-size drift | 1.13× kit p50 vs the 1.106 budget | marginal BREACH |
| Noise-rate variation | above the kit's tight per-album consistency | marginal BREACH |
| **In-sample re-gate** (kit+corpus vs kit-only on kit albums) | **−6.15 ± 0.34** | confounded by memorization asymmetry |
| **FAIR re-gate** (fold-fitted, genuinely held-out kit albums) | **−18.97 ± 0.78, every album worse** | **the corpus DEGRADES the models** |

## The verdict and its interpretation

The fair re-gate is decisive: models trained on the corpus mixture are ~19 points worse on unseen kit albums than kit-only models. Since the hidden test albums share the kit's generator (the same LLM annotator), the corpus would degrade hidden-album performance too. **The constructed corpus — real POI sequences, exact format, style-faithful captions — does not match the competition's album *semantics* (the LLM annotator's narrative structure), and mixing it destroys model calibration.** Distribution match at the schema level is not distribution match at the semantics level.

The two marginal drift breaches (story sizes 1.13×, noise variation) are real but cannot explain a −19 collapse; the cause is the deeper structural difference — Foursquare trip skeletons vs the annotator's narrative album design. Fixing the breaches would polish a rejected asset.

## What was rejected, with evidence

- The structure-model adoption (the fair re-gate, pre-written gate).
- The ranker training on corpus key labels (same distribution mismatch, guaranteed by the −19).
- Any submission built on corpus-trained models.

## What survives

- **The measurement infrastructure**: the drift budget derivation, the schema/drift harness, the fair fold-fitted re-gate design (fixing the in-sample confound) — reusable for any future dataset question.
- **The annotator validation** (in flight): the kit-agreement % answers "how well can a free LLM reproduce the competition annotator" — a datapoint independent of the corpus rejection.
- **The corpus itself** (397 albums, packaged 317/80 with the manifest): a negative-result asset with full provenance.

## Training-on-full-dataset outcome

**REJECTED with evidence**: the fair re-gate (−18.97 ± 0.78 held-out, 40/40 albums worse) shows corpus-mixed training degrades the models; the pre-written non-degradation gate fails. Recorded per the plan's requirement.
