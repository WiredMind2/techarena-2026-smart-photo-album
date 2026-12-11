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

US-001…US-010 done 2026-12-09/10; US-011…US-014 done 2026-12-10/11 (learned boundaries, the highlights campaign, ctx/delta text, caption forensics); US-015 (the cross-fitted transformer seam) in progress - server verification = P14. Server best **76.2** (Submission 58287, Dec 10; server decomposition: cat ≈ 93.8, seg ≈ 96.5, highlights = 47.75). Server progression: 68.0 → 68.8 → 70.0 → 75.9 → 76.0 → 76.2. **Transfer pattern (8 change-bearing submissions): structural changes transferred at ~0.85 slope; late component refits and a controlled selection rule delivered ≈ 0 - the kit-album CV is a no-go filter only at margins ≤ +2.** All remaining score levers are measured and closed in `docs/notes/submission-log.md`; P14 is the last staged candidate.

Rules: scan this index before minting an id; ids never reused; statuses `Ready | In progress | Done`.
