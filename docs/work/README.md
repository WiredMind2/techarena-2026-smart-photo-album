# Work register — TechArena 2026 Smart Photo Album

Index of items. Deadline: **2026-12-13** (server), so this pack is sprint-scoped.
No `docs/agile/` existed; no archive. IDs scanned before minting: pack created empty on 2026-12-09.

| ID | Outcome | Points | Status |
|---|---|---|---|
| [US-001](items/US-001.md) | Baseline story pipeline runs end-to-end on an album | 5 | Done |
| [US-002](items/US-002.md) | Local evaluation harness (scorer-per-brief + GroupKFold by album) | 3 | Done |
| [US-003](items/US-003.md) | Submission builder with hardening gates | 3 | Done |
| [US-004](items/US-004.md) | Kit integration: real train data, official scorer, fitted models | 5 | Done |
| [US-005](items/US-005.md) | Trained key-photo ranker + per-story count model | 5 | Done |
| [US-006](items/US-006.md) | Photo-level noise classifier tuned end-to-end | 3 | Done |
| [US-007](items/US-007.md) | First server submission + decomposition probes | 2 | Done |
| [US-008](items/US-008.md) | Key-photo count calibration (top lever by headroom × weight) | 5 | Done |
| [US-009](items/US-009.md) | Two-stage key ranker (the measured within-story bet) | 8 | Done |
| [US-010](items/US-010.md) | Count model upgrade: 6-feature HGB-Poisson key counts | 5 | Done |
| [US-011](items/US-011.md) | Learned story boundaries (noise-first + union-find over predicted pairs) | 8 | Done |
| [US-012](items/US-012.md) | Highlights campaign: every text-model family measured and closed | 8 | Done |
| [US-013](items/US-013.md) | Context-window + delta-text features for the key ranker | 5 | Done |
| [US-014](items/US-014.md) | Caption forensics: miss taxonomy, controlled rules, P12 server verdict | 8 | Done |
| [US-015](items/US-015.md) | Cross-fitted transformer column in serving (tf32 seam) | 8 | Done (measurement: P14 75.9 vs 76.2 — rejected) |
| [US-016](items/US-016.md) | corpus-gen: 10x exact-format dataset, built and rejected by measurement | 8 | Done |
| [US-018](items/US-018.md) | Highlights picked by scene, not by photo (server 76.2 → 84.7 → 88.7) | 8 | Done |
| [US-019](items/US-019.md) | Rare story types stop being called "Dining Out" (balanced type model) | 3 | Done |
| [US-020](items/US-020.md) | Highlights for albums whose titles rarely repeat | 2 | Done |
| [US-021](items/US-021.md) | Story reconstruction and highlight ranking in context (server 92.4) | 8 | Done |
| [US-022](items/US-022.md) | Improve the last submission candidate and check sensitivity to album style | 5 | Done |
| [US-023](items/US-023.md) | Distill caption scores for rare albums and test mixed styles | 5 | Done |
| [US-024](items/US-024.md) | Handle short sessions and isolated off-topic photos | 3 | Done |
| [US-025](items/US-025.md) | Improve the last submission candidate beyond 96.3 locally | 8 | Done |
| [US-026](items/US-026.md) | Investigate remaining misses and improve transfer across albums (server 93.8) | 8 | Done |
| [US-027](items/US-027.md) | Test improvements over the 93.8 submission for a possible additional attempt | 8 | Done |
| [US-028](items/US-028.md) | Improve whole-album validation toward 98 locally | 8 | Done |
| [US-029](items/US-029.md) | Improve highlight choices on albums with mostly distinct titles | 8 | Done |
| [US-030](items/US-030.md) | Look for gains that transfer beyond Occasions | 8 | Done |
| [US-031](items/US-031.md) | Improve the two distinct-title albums without losing generality | 8 | Done |
| [US-032](items/US-032.md) | Measure remaining headroom and test improvements beyond Gestures | 8 | Done |

US-017 is the generator-artifact hunt recorded in `docs/notes/submission-log.md` (no item file). The scene selector took the server from 76.2 to 88.7. US-019 and US-020 reached 89.3 together in submission 58545. US-021 reached 92.4 in submission 58550. **US-026 reached the final reported best of 93.8 in submission 58577.** See `hunt_out/FINDINGS.md` for the measurements.

US-001…US-016 all closed through 2026-12-12. Server best **76.2** (Submission 58287/58405; decomposition: cat ≈ 93.8, seg ≈ 96.5, highlights = 47.75). Server progression: 68.0 → 68.8 → 70.0 → 75.9 → 76.0 → 76.2. **Transfer pattern: structural ≈ 0.85 slope; four late candidates (refits, a selection rule, the transformer column) delivered +0.1/+0.2/−0.1/−0.3 — the kit-album CV is a no-go filter only.** The corpus experiment (US-016) is the capstone negative result: a 10× exact-format dataset REJECTED by the fair held-out re-gate (−18.97). **The final artifact is `best_submission_20261211.zip` (99190a92 = sha1; 76.2 verified 5× on the form: 58287/58308/58316/58405 + P15). P16 (restore after the p8 probe) fires at 06:27 CET Dec 12.** All levers measured and closed in `docs/notes/submission-log.md`.

Rules: scan this index before minting an id; ids never reused; statuses `Ready | In progress | Done`.
