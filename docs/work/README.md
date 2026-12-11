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
| [US-015](items/US-015.md) | Cross-fitted transformer column in serving (tf32 seam) | 8 | In progress |

US-001…US-009 done 2026-12-09. Server progression: **68.0 → 68.8 (min_story_size 4) → 70.0 (two-stage ranker)**; every submission attributed by paired-CV prediction (3/3 confirmed). Dead levers measured and closed: count multiplier, ranker C/min_df, noise threshold, noise-aware keys, Dice-optimal selection, re-dissolve, suppression change. Remaining ideas (small): type-voting diagnosis, segmentation re-grid after noise — both ≤ +0.3 expected.

Rules: scan this index before minting an id; ids never reused; statuses `Ready | In progress | Done`.
