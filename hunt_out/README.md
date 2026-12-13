# hunt_out: the scene-structured highlight selector

**Focus is the recommended unsubmitted candidate.** Build `submissions/submission_focus.zip` with `.venv/Scripts/python.exe -u hunt_out/build27.py`. Add `--cv sorted` or `--cv rotated` for whole-album scores of **98.8480 and 98.8332**. See [US-032](../docs/work/items/US-032.md) for commands, assumptions and the risk of reusing the two difficult albums. The best reported server score is 93.8.

- `continuity26.py` and `build26.py` resolve changes in title and fit related caption cues with the deployed selector. `focus27.py` and `build27.py` add the subject-limit fit and the pose correction.
- `validate18.py --focus` compares with Continuity. Use `--continuity` for the previous step, `--inputs` for archive checks, or `--by size`, `--by quarter` or `--by paired` for additional fits.
- `limits26.py --focus` checks every decision region of two distinct-title weights. `activities25.py --focus` holds out activity categories. `audit27.py --cv sorted` and `--cv rotated` refit for the subject-limit and perturbation checks. Run `audit27.py` without flags to summarize. `transfer27.py` calculates ranges compatible with the historical scores.
- `conditional27.py` fits separate conditional logit models for ordering bursts and choosing frames. It compares them on the same held-out story proposals and photo budgets.

**Gestures** scored 98.6508 and 98.6442. Build `submissions/submission_gestures.zip` with `.venv/Scripts/python.exe -u hunt_out/build25.py`. See [US-031](../docs/work/items/US-031.md).

- `intervals24.py` corrects short interruptions and isolated fragments. `build24.py` preserves the original proposals for highlight ranking. `gestures25.py` picks a representative within each selected burst. `build25.py` includes both changes.
- `validate18.py --gestures` compares Gestures with Intervals. Use `--intervals` to compare with Spacing. Add `--inputs` for the archive checks or `--by size`, `--by quarter` or `--by paired` for new fits.
- `audit25.py` checks assignments and burst choices, rescores omissions and reports server scenarios. `stress24.py --cv sorted` and `--cv rotated` refit and score altered inputs. Run it without arguments to check both sets of predictions. `activities25.py` holds out whole activity categories and measures frame choices using known story boundaries.

**Spacing** scored **98.5813 and 98.5668**. Build `submissions/submission_spacing.zip` with `.venv/Scripts/python.exe -u hunt_out/build23.py`. See [US-030](../docs/work/items/US-030.md) for the checks.

- `framing22.py` handles title changes and subject limits. `build22.py` isolates its effect. `spacing23.py` measures competition from nearby portraits. `build23.py` adds that adjustment and retains subject limits when filling shortfalls.
- `validate18.py --spacing` compares predictions with Framing. Use `--framing` to compare with Occasions. Add `--inputs` to verify the extracted ZIP or `--by size`, `--by quarter` or `--by paired` for fresh fits.
- `stress20.py --spacing` tests missing caption fields on the two distinct-title albums. `audit14.py --version 23 --archive` attributes errors. `transfer23.py` compares the saved runs with both recent server gaps.

**Occasions** scored **98.2945 and 98.2935**. Build `submissions/submission_occasions.zip` with `.venv/Scripts/python.exe -u hunt_out/build21.py`. See [US-029](../docs/work/items/US-029.md).

- `moments20.py` compares social cues within bursts, combines frame scores and checks for food traditions on movable feast days. `build20.py` isolates the changes for distinct titles. `build21.py` also initializes sparse celebration cues from related learned weights before fitting on whole stories.
- `validate18.py --occasions` compares the saved outputs of builds 19 through 21. Add `--inputs` for an archive check or `--by size`, `--by quarter` or `--by paired` for fresh fits. `audit14.py --version 21 --archive` reports gains and reweighting scenarios. `stress20.py` refits the distinct-title selector and removes caption fields on held-out stories.

**Consensus** scored 98.1651 and 98.1489. Build `submissions/submission_consensus.zip` with `.venv/Scripts/python.exe -u hunt_out/build19.py`. See [US-028](../docs/work/items/US-028.md).

- `variety18.py` chooses one frame per scene and title. It limits repeated subjects and fits caption weights by measuring errors in the final selections. `build18.py` isolates this change and averaged 98.1225.
- `consensus19.py` adjusts scores for the distinct-title albums using details shared across nearby photos. Its builder reuses Variety's fitted components.
- `validate18.py --consensus` compares saved scores and predictions from versions 17, 18 and 19. Add `--inputs` to exercise the extracted ZIP, or `--by size`, `--by quarter` or `--by paired` to refit with different groups held out. Omit `--consensus` to check Variety. `audit14.py --version 19 --archive` checks the archive and reports errors by caption style.

**Balance** is the previous candidate. Run `.venv/Scripts/python.exe -u hunt_out/build17.py` to build `submissions/submission_balance.zip`. Add `--cv sorted` or `--cv rotated` for the two local checks, or `--cv paired` to combine withheld albums of different styles. The standard checks scored **96.98 and 97.05**. See [US-027](../docs/work/items/US-027.md) for the transfer risk and verification.

`subjects16.py` trains a network that estimates how many selected photos cover a subject. `build16.py` isolates its contribution. `calibration17.py` adjusts the caption scores and learns which cues to limit when they repeat. `validate16.py --balance` compares the final candidate with adaptive. Add `--by size` or `--by quarter` to refit on grouped splits. `audit14.py --version 17 --archive` checks the ZIP and attributes the remaining loss.

**Adaptive scored 93.8/100 on the server** in submission 58577. The local archive is `submissions/best_submission_20261213_sub58577_93.8.zip`. Run `.venv/Scripts/python.exe -u hunt_out/build15.py` to create `submissions/submission_adaptive.zip`. Add `--cv sorted` or `--cv rotated` to reproduce the 96.61 and 96.67 local checks. Use `--cv paired` for combined albums. The neural networks train locally on CPU with PyTorch. The standalone ZIP runs them with NumPy. See [US-026](../docs/work/items/US-026.md) for the comparisons, stress tests and digest.

Run `hunt_out/build13.py` with the same flags to regenerate the earlier **sequence** checks (96.52 and 96.51). After both sets of checks, run `hunt_out/audit14.py --version 15 --archive` to compare highlights and verify the adaptive ZIP. [US-025](../docs/work/items/US-025.md) records the earlier model and its dependencies.

The earlier **sessions** model scored 95.91 and 95.81. Run `.venv/Scripts/python.exe -u hunt_out/build10.py` to create `submissions/submission_sessions.zip`. See [US-024](../docs/work/items/US-024.md) for the evidence and digest.

The preceding **mixed** candidate reached 95.88 and 95.78 locally. Run `.venv/Scripts/python.exe -u hunt_out/build9.py` to create `submissions/submission_mixed.zip`. [US-023](../docs/work/items/US-023.md) records the shared training dependency, archive digest and limits of the simulations.

The unsubmitted **coverage** candidate reached 95.79 and 95.70 on the two local splits. Build it with `.venv/Scripts/python.exe -u hunt_out/build8.py`. [US-022](../docs/work/items/US-022.md) records the gains, regressions and stress simulations. Its archive is `submissions/submission_coverage.zip`.

The previous server best was **92.4** from submission 58550. Build it with `.venv/Scripts/python.exe -u hunt_out/build7.py`. The verified ZIP is written to `submissions/submission_context.zip`. The archived server results stay separate. Run `hunt_out/cv7.py` with the same interpreter for album-held-out scoring or add `--rotated` for the alternate folds. See [US-021](../docs/work/items/US-021.md) for the measured results.

The code behind server scores 84.7, 88.7 and 89.3. The status and next steps live in `docs/HANDOFF.md`; every measurement, including the negative ones, is in `FINDINGS.md`. Artifacts (models, OOF predictions, ZIPs, logs) live in the gitignored `eval_out/choice/`.

| File | Role |
|---|---|
| `build15.py`, `authored15.py` | Normalize captions for ranking and detect sustained style changes inside albums |
| `shift15.py` | Test pairs and excerpts of held-out albums with and without a change in writing style |
| `build14.py`, `topics14.py`, `bursts14.py` | Learn subject overlap with earlier picks and compare moments within a burst |
| `blocked14.py`, `audit14.py` | Hold out groups by size, quarter or location, verify the archive and measure paired gains and remaining losses |
| `build13.py`, `conditional13.py` | Track plausible earlier highlights, limit repeat subjects, recover campsite photos and handle seasonal activities |
| `blocked13.py`, `compare13.py` | Hold out calendar or geographic groups and compare per-album results across versions |
| `build12.py`, `train12.py`, `relation12.py`, `expressive.py` | Train and export the two neural comparisons, score scene pairs and rank individual frames in mostly unique-title albums |
| `build11.py`, `venue11.py` | Learn caption patterns for off-topic photos and resolve changes of activity |
| `build10.py`, `sessions.py` | Handle short events and isolated photos, build the standalone ZIP and evaluate its source |
| `quarters10.py`, `stress10.py` | Hold out calendar quarters and check style changes in interleaved albums |
| `serving9.py`, `train9.py` | Handle changes in caption style, distill caption scores for rare albums and rank photos in bursts |
| `build9.py`, `stress9.py`, `paired9.py` | Build and validate the mixed model, check grouping in both orders and score combined albums end to end |
| `serving8.py`, `train8.py` | Style and venue handling, subject coverage and probability of a highlight given earlier choices |
| `build8.py`, `cv8.py`, `stress8.py` | Build, validate the embedded source and vary one input field at a time |
| `serving7.py` | Venue and time grouping, type evidence, scene comparisons and burst scoring |
| `train7.py` | Fits the venue map, integer ranking weights, tail classifier and rare-style logistic model |
| `build7.py`, `cv7.py` | Embed the same source in the release and the two validation runs |
| `serving.py` | v1 conditional-logit scene selector (84.7) |
| `serving2.py` | v2 integer caption weights + later-shot bonus |
| `serving3.py` | v3 + learned long-tail layer for big stories |
| `serving4.py` | v4 type-aware HGB re-ranker over scene candidates (88.7) |
| `serving5.py` | **v5 = v4 + `unique_keys` for unique-title albums (89.3, shipped)** |
| `build.py` … `build4.py` | build + parity + isolated-runner checks for v1–v4 |
| `build5.py` | v4 + class-balanced type model + `serve_flattened_type_text=True` |
| `build6.py` | **builds the 89.3 ZIP** (v5 + build5's type changes) |
| `train_choice.py` | v1 training; also produces `model_all.pkl` (variant suffixes) |
| `train_layer.py`, `train_rerank.py` | training + OOF + serving parity for v3 and v4/v5 |
| `check_choice.py`, `baseline.py`, `review.py`, `ablation.py` | v1 evaluation helpers and the per-fold reference predictions (`eval_out/review_ref_*.csv`) |
| `research/` | exploration scripts; the research frame is `research/div.py` → `fit.py` → `explore.py` (`quality()` = album-mean highlight Dice by family) |

Run from the repo root. The older builders compare their research and production implementations. The new validation harness executes the source emitted by the builder and raises on any attempt to load an already trained artifact.
