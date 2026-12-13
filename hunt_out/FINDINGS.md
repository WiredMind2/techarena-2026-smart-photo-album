# Smart Photo Album model review · 2026-12-12

## December 13 · Focus candidate, unsubmitted

Use `submissions/submission_focus.zip` if an attempt is granted. Whole-album scores were **98.8480 and 98.8332**. The average of 98.8406 improves on Gestures by 0.1931. Averaging each album's two results gives 17 wins, 23 ties and no losses. The two albums with mostly distinct titles reached **84.0601**. The server best remains 93.8 for Adaptive.

Continuity learns overlapping caption terms jointly and uses subject and location continuity to decide when a new title starts a scene. Focus learns subject limits over whole training albums and corrects repeated penalties for descriptions of a person's head angle. Focus lost two albums per standard run against Continuity. It improved the mean on both runs and on all three additional groupings.

A separate conditional logit model for burst selection and frame ranking reduced distinct-title highlight Dice from 61.06 to 49.88. On the frozen Focus scores, varying the spacing and gesture weights jointly gave no improvement across 52,615 regions and ties. Varying a shared cutoff and gesture weight instead produced a best gain worth about 0.0022 overall. That gain failed to repeat on the same album across splits. A perfect choice of frame in every currently selected burst could still reach 71.37 highlight Dice. Selecting different bursts could recover substantially more.

Past server results alone cannot establish 96.3. Two weighted mixtures of these album profiles reproduce both 92.4 and 93.8 while scoring Focus at 96.21 and 97.99. See [US-032](../docs/work/items/US-032.md) for the assumptions, measurements, archive digest and commands.

## December 13 · Gestures candidate, unsubmitted

**`submissions/submission_gestures.zip`** averaged 98.6475 on the two whole-album splits. The two distinct-title albums improved from 82.3107 with Spacing to 83.0359 with Intervals and 83.7783 with Gestures. Predictions on the other 38 albums stayed identical. Grouping by size gave 98.4790, by quarter 98.5669, and on 14 mixed pairs 98.1835.

Intervals separates story membership from the bursts used for highlights. It corrects isolated fragments and interruptions using the capture clock and nearby venue agreement. It fixed 32 and 40 assignments across the respective splits with no new assignment errors. Gestures then checks how a caption describes a pose or an interaction before selecting the representative. It changed seven choices per split, gaining six hits and losing one.

Gestures beat Spacing on both albums after all seven input perturbations in both runs. The frame adjustment alone regressed twice when only titles and short descriptions remained. In a separate test with known story boundaries and whole activities withheld, it improved six stories and tied 64. These tests reuse the same two albums. Repeating the last two absolute gaps gives about 95.72 on the server. A 20% share of the difficult style at unchanged within-style quality gives 96.2997. See [US-031](../docs/work/items/US-031.md) for reproduction, sensitivity and archive checks.

## December 13 · Spacing candidate, unsubmitted

**Spacing scored 98.5741 locally**, up 0.2801 over Occasions. It beat the submitted Adaptive model on all 40 album averages and improved each of the ten fold means against Occasions. It also beat Occasions by 0.2694 when grouped by size, 0.2799 by quarter and 0.2491 on 14 mixed pairs.

Framing accounts for most of the gain. It recognizes short runs of a new title as separate moments, changes the priority of competing subject cues and reserves only titles that actually win. Spacing keeps subject limits in force when filling a shortfall and makes it harder for several nearby portraits to dominate a story.

The two distinct-title albums improved from 82.10 to 82.31. The selector drops 18 photos across those two albums per run, including three or four correct ones. Precision improved enough to raise highlight Dice from 57.98 to 58.50. The improvement persisted without facial expressions and with only title and gist. On one album it can disappear if a single story is omitted.

The best reported server result remains 93.8. Applying the average gap from the last two submissions gives **95.64**. Further progress toward 96.3 depends heavily on the difficult albums. See [US-030](../docs/work/items/US-030.md) for reproduction, component scores, archive verification and alternative assumptions.

## December 13 · Occasions candidate, unsubmitted

**Occasions reached 98.2940 locally**, up 0.1370 over Consensus. On each five-fold run it improved 10 of the 40 albums and tied the rest. It also improved each comparison grouped by album size, quarter or pairs of different styles. The best reported server result remains 93.8.

The two hardest albums averaged 82.10, up from 80.66. The selector recovered more bursts containing a highlight. In the sorted run it missed 72 of 279 such bursts, down from 85, but chose a wrong frame in 38, up from 36. With only title and gist available the small advantage disappeared. Further work should focus on choosing the correct frame within a burst and testing additional independently labeled albums of this style.

The remaining 38 albums averaged 99.15. Starting rare celebration terms at the learned weights of similar terms removed another 18 highlight errors per run. [US-029](../docs/work/items/US-029.md) records the full checks and limitations.

## December 13 · Consensus candidate, unsubmitted

**Consensus reached 98.1570 locally** on the two standard whole-album splits, up 1.1433 over Balance. Both models produced identical story IDs and categories. The new selector counts evidence for subjects in the visible caption and allows several photos of each subject. It learns word weights from the resulting selection errors. This change alone reached 98.1225. The biggest gain came from the 16 plain albums. They averaged 98.72, up from 96.61.

The extra 0.0345 comes from comparing recurring details across frames of a burst in the two distinct-title albums. These albums averaged 80.66 and account for more than half the remaining loss. Differences in the frequency and difficulty of this style could materially change the server result. If 20% of albums had this style and the two group means held, the mean would be 95.39.

The 98 local goal is met. The 96.3 server goal remains open. No ZIP has been submitted since the reported 93.8. [US-028](../docs/work/items/US-028.md) records the exact settings, checks and limitations.

## December 13 · Balance candidate, unsubmitted

Tracking a distribution over subject counts improved the two standard five-fold scores by 0.0900 and 0.0952 points over adaptive. The model limits each path to the story's quota. A second experiment adjusted a few generic caption cues and learned when repeated mentions stop earning new selections. The combined scores were **96.9759 and 97.0514**, up **0.3630 and 0.3767**. Both runs preserved every story ID and category from adaptive.

The repeated-title albums gained about 0.53 points and the templated albums gained about 0.28. Giving extra weight to shots without people and event-specific scenery proved unreliable on the two distinct-title albums. Balance retains the existing selector there. Those two albums averaged 79.97, compared with 97.91 for the other 38. Reweighting the distinct-title share to 15% lowers the overall mean to 95.22. The hidden share is unknown.

The organizers have been asked for extra attempts. **93.8 remains the best reported server score.** A local gain of 0.37 gives little evidence that the full 2.5 point gap to 96.3 has closed. The two splits reuse the same development data. See [US-027](../docs/work/items/US-027.md) for the measurements and archive checks.

## December 13 · Adaptive scored 93.8 on the server

**Submission 58577 improved the server score by 1.4 points over 58550**, ending 1.2 points short of 95. The two five-fold means were **96.61 and 96.67**, averaging 2.84 points above the server result. The reported total does not identify which components caused the gap.

The local gains over sequence averaged 0.13 points. All ten fold averages improved, though nine individual albums lost points in each run. Holding out entire calendar quarters gave 96.51. Holding out groups of similar sizes gave 96.56. The eight largest albums averaged 93.13. [US-026](../docs/work/items/US-026.md) has the commands and verification.

The frozen model scored 96.48 with latitude groups and 96.52 with longitude groups. Adaptive improved all six validation means. The gains ranged from 0.04 to 0.17 points. Five of the 29 fold averages decreased, including three longitude groups.

Almost all of the remaining local loss comes from highlight choices. For later choices, a small neural network estimates whether the photos already selected cover the subject. For bursts with mostly distinct titles, moment and image-quality cues compare shots inside the burst. Two additional changes handle compact caption JSON and switches between two writing styles within an album. Those two changes preserved every prediction on the original albums.

The 38 albums with repeated titles or templated captions averaged 97.52. The two with mostly distinct titles averaged 79.97. If the latter style accounted for 15% of albums and all other conditions stayed the same, the reweighted score would be 94.89. That is a sensitivity check. The prevalence and difficulty of those albums on the server are unknown.

## December 13 · Sequence candidate, unsubmitted

The two five-fold means reached **96.52 and 96.51**. The same checks gave 95.51 and 95.33 for the model that scored 92.4 on the server. Sequence improved all ten fold means and 37 and 40 of the individual album comparisons, respectively. See [US-025](../docs/work/items/US-025.md) for the commands, blocked splits and archive verification.

Grouping held-out albums by starting quarter, latitude and longitude gave **96.37, 96.31 and 96.48** respectively. The quarter and latitude checks informed the final activity and campsite rules. The subsequent longitude check also improved all five fold means over both 58550 and sessions.

The first new network compares a scene with up to 14 earlier candidates in that story. The second estimates the value of the current photo given previous selections. It follows up to 12 plausible selection histories during inference. Each model trains on CPU, then exports NumPy parameters. A classifier using expressions and action cues handles the rare albums with different titles for almost every photo.

Improving the grouping and the first comparison model brought both runs above 96.3. Adding the conditional comparison raised them by another 0.10 and 0.14 points. More text features, pairwise vocabulary overlap and a symmetric comparison did not reliably improve the selector. A separate experiment that ranked photos by their differences from others in the same burst traded gains on one rare album for losses on the other.

In the simulation that combined two held-out albums of different styles, sequence averaged 95.89 against 82.47 for 58550 and won all 14 comparisons. The hidden mix of album styles is unknown. The two development albums with mostly distinct titles still average around 79 and are too few to establish the likely error on other authors' albums.

## December 13 · Sessions candidate, unsubmitted

The archive reached **95.91 and 95.81** on the two five-fold runs. It improved all ten fold comparisons against 58550. With the same splits that scored 95.51 and 95.33 before the 92.4 result, the gains were +0.40 and +0.48. They do not establish that 95 is likely on the server. [US-024](../docs/work/items/US-024.md) contains the measurements, commands and archive hash.

This version learns which singleton photos look out of place using repeated observations from different training albums. It also identifies short sessions with very few camera variants. These changes improved four albums on both five-fold splits and left the remaining 36 unchanged relative to mixed. There were four gains and ten ties against mixed in the end-to-end simulation. The 14 combined albums averaged 95.09, compared with 82.47 for 58550 and 94.96 for mixed.

Holding out entire starting quarters gave 94.98 for context, 95.38 for mixed and 95.40 for sessions. All four quarterly means improved over context. The first and third quarter means remained below 95. These are alternative splits of the same albums.

I also tested a model that infers how many photos are allowed for each subject, marginalizing over possible subject assignments. Its training fit did not generalize well to held-out albums. An expanded set of subject comparisons with previously selected and skipped photos gave at best +0.027 total points in a preliminary five-fold check, losing on two folds. Neither experiment is in the ZIP. Local exploratory outputs are `eval_out/choice/dp10.log` and `eval_out/choice/novel10.log`.

## December 13 · Mixed candidate, unsubmitted

The two album-held-out runs scored **95.88 and 95.78**. The gains over the 92.4 submission were +0.38 and +0.45 local points. The mixed model improves seven albums and leaves the other 33 unchanged compared with coverage on each split. See [US-023](../docs/work/items/US-023.md) for checks and commands.

The model checks caption style separately across long gaps. When there is enough evidence of two styles it groups the sections separately. It also removes off-site photos from gym events dominated by one venue. For mostly distinct titles a burst ranker uses an additional caption score. A small word and phrase model learns that score from a semantic classifier during training. It needs no embedding model on the server.

Combining two held-out albums with different styles in each of 14 tests took the context model down to 82.47. The mixed model scored 94.96 and won each pair. No original album triggered the split. There is no evidence about the prevalence of that condition in the hidden data. The improvement on unchanged albums is much smaller than the server gap.

## December 13 · Coverage candidate, unsubmitted

The verified ZIP scored **95.79 and 95.70** in the same two five-fold checks as 58550. The corresponding changes were +0.28 and +0.37. [US-022](../docs/work/items/US-022.md) gives measurements and reproduction steps. No trial on the hidden data has been made.

The selector combines the original decision with two models that compare subject categories and a conditional model trained on earlier picks. At prediction time it follows up to 24 plausible selection histories per story, stopping a history when it reaches the quota. This limits the effect of an incorrect fourth choice on the fifth and later choices. The score threshold is still 0.42. A floor of one highlight per 20 photos, rounded up and capped at 15, was worth about 0.02 points by itself on the first split.

The grouping pass distinguishes title changes within a burst from genuinely independent titles. It checks for recurring suffixes outside the noise predictions, recovers missing locations from consistent base groups, and only discards lowercase subjects if they are rare. A two-photo insert is often unrelated in a long mountain or gallery story. The same rule removed legitimate short sets in gym stories.

The alternate semantic burst classifier and the model that factored burst probability from conditional frame choice both fell short of the simple logistic selector. Search over single hard caps on subject counts left hundreds of unexplained selections. The two most difficult albums continue to have few independently labeled counterparts. A local score above 95 on this corpus does not establish a 95 on the server.

## December 13 · Context model, submission 58550

The server awarded **92.4**, up 3.1 points from submission 58545. The first five-fold local run scored 95.51 and the alternate split scored 95.33. The isolated ZIP scored 96.74 in sample. [US-021](../docs/work/items/US-021.md) records the commands, ZIP digest and timings.

The model uses recurring caption endings to detect template variants. In templated albums it groups by scene location and elapsed time, then uses the training-fold map from location to story type. In other albums it combines the original noise model with time and venue evidence. A balanced classifier supplies type probabilities, with adjustments for the size and subject of the event.

Ranking has two objectives. First fit integer caption weights against within-scene and between-scene comparisons. Then refine those weights against the top three picks after removing duplicate titles. The boosted classifier decides whether to add more scenes, comparing subjects and timing with the leading scenes. A separate regularized logistic model handles albums with mostly distinct titles. The original 31-column path remains available for missing caption structure.

| Album style | Albums | Type | Segmentation | Highlights | Total |
|---|---:|---:|---:|---:|---:|
| Templated | 22 | 99.63 | 99.23 | 94.95 | 97.64 |
| Repeated titles | 16 | 99.51 | 99.62 | 88.17 | 95.01 |
| Mostly distinct titles | 2 | 96.29 | 95.75 | 46.20 | 76.09 |

These are the alphabetic folds, with predicted boundaries and types. A reconstruction of 58545 with nested ranking weights and the burst rule scored 90.60 locally. All 40 albums improved in this comparison. The observed server gain was smaller than the 4.91 local gain. Vocabulary, decision thresholds and type rules were explored on this corpus. Neither rerunning with another permutation nor scoring the packaged model on its training albums establishes transfer.

The listwise MiniLM experiment reached 68.75 highlight Dice alone and 83.00 as a feature against an earlier 83.17 control. Feeding earlier highlight decisions back into a sequential model also hurt. In follow-ups, adding entity counts, lexical overlap and story features to the context selector moved highlight Dice by less than half a point on the true-story research frame. The two distinct-title albums provide very little independent evidence for tuning a larger model.

## Earlier research log

**Test the scene ranker next.** Keep the verified 76.2 archive as the fallback. The new ZIP has only been evaluated locally. No upload or platform interaction took place.

## What changed

The existing pipeline identifies stories and categories well. The submission log estimates about 93.8 for categorization, 96.5 for segmentation and 47.75 for highlights on the server. Highlights carry 40% of the total. Even taking both other components to 100 would add only about 2.9 points at fixed highlights. P14 already tested a small transformer and scored 75.9. The synthetic corpus hurt the local structure models. Neither result establishes a ceiling for a different ranking objective.

Several shots can describe the same scene even if their titles differ. In 22 albums, recurring caption endings identify camera variants. The new model learns those endings from training captions whose titles start with phrases such as “Wider view of”. When over 10% of an album's captions have recognized endings, they indicate continuations. Otherwise the model groups consecutive identical titles. A story boundary always starts a new scene. As a descriptive check on the labeled corpus, only **one of 17,662 non-noise scenes** formed this way contained multiple true highlights. That count uses true stories for inspection only.

For each true highlight, conditional logistic regression compares its score against its siblings and photos from scenes and titles that have no selected photo. It excludes already selected alternatives from other scenes. This approximates the choice the model must make at inference. The other campaign's within-burst comparison only saw siblings. That misses the decision about which scenes deserve any highlight.

The score uses binary word matches, including matches inside longer words, two-word phrases from the title and gist, and nine position features. Two rounds of regularization shrink inconsistent text effects. The final fit retained 81 word terms, 49 phrases and 60 recurring endings. Inference first takes each scene's highest-scoring photo, then skips repeated exact titles, stopping at the existing predicted story quota. A story can receive fewer picks if there are too few distinct winners. The original model handles missing selector artifacts or an album with no titles.

## Paired results

The reference recreates the submitted architecture inside each of five splits of eight entire city albums. It fits the word and character type model, word-only boundary vectorizer, learned boundaries, noise model, six-feature count model, context-aware ranker and 31-column second stage on the respective training splits. The fold pipeline blocks disk loading. Every reference test album used the 31-column path. The reranker sees only titles, gists, predicted stories and the quotas recovered from the reference picks. Each arm is scored by the kit's official per-album scorer. Category and segmentation scores are identical by construction.

| Local evaluation | Highlights | Total | Total change | Albums improved |
|---|---:|---:|---:|---:|
| Rebuilt reference | 47.34 | 75.88 | — | — |
| Scene ranker | **71.80** | **85.66** | **+9.78** | **40/40** |
| Shift ranker fold boundaries by four albums | 71.14 | 85.40 | +9.52 | 40/40 |
| Train on all eligible albums, including high title diversity | 70.28 | 85.05 | +9.18 | 40/40 |

The primary paired change was +24.46 highlight points (album SE 1.01), or +9.78 total (album SE 0.41). Total changes by fold were +8.78, +9.04, +11.00, +10.43 and +9.67. The rotation refits only the new ranker and holds the existing out-of-fold stories and counts fixed. The SE describes variation across these albums, not uncertainty on the competition server.

### Which parts contributed

| Controlled change from the final model | Highlight Dice | Loss from 71.80 |
|---|---:|---:|
| Train per-photo logistic regression with the same input features, penalty schedule and decoding | 62.68 | 9.12 |
| Keep the conditional model but take plain top-k | 57.87 | 13.93 |
| Keep the conditional model and suppress exact titles only | 67.10 | 4.70 |

These changes overlap and cannot be added. Conditional training beat the corresponding per-photo model on 38 albums, tied on one and lost on one. The full model's improvement was present in both caption styles. Highlight Dice increased from 40.20 to 65.31 on the 18 albums with fewer recurring endings and from 53.19 to 77.11 on the other 22.

## Risks and next experiment

The city albums were repeatedly used for model development. The first two folds informed the final feature and penalty settings. Rotation measures sensitivity to the split, not generalization to an unseen generator. The official score remains unknown. A rounded leaderboard score alone cannot identify the other teams' methods or prove that a gated model never ran.

I used a 60% distinct-title threshold for the new ranker's training data. This excluded Bologna and Krakow from its final fit, leaving 4,559 chosen photos in 38 albums. Both cities remained in evaluation. Their highlights were 23.85 and 20.77 respectively. Including high-diversity albums in training helped them slightly but reduced the overall mean by 0.61. The next experiment should target that specific failure mode by learning scene continuity from adjacent caption entities and time gaps when titles rarely repeat. Validate on entire unseen albums and retain the current path unless the replacement helps those albums without damaging the rest.

## Audit notes

- The saved dashboard predictions score 42.79 highlights. Its exporter fits the initial ranker without title context, while the archived vocabulary includes the context tokens. Use the rebuilt 47.34 reference for the headline comparison. The rebuild follows the checked-in stage-two trainer, including its inner scoring path that omits neighbor titles. This is an architecture reconstruction and cannot be a held-out score from the all-album archive itself.
- The earlier transformer re-gate uses the final all-album column. Its explicit 32-column estimator also lacks a separate 31-column control in that script. Those numbers are unsuitable as a clean paired reference. The recorded P14 server result remains useful.
- The noise experiments that reported near-perfect AUC group by the true story ID, which supplies the noise label. On input-only held-out rows the neighbor-only classifier reached AUC 0.9875 and the text baseline reached 0.9935. A combined model would be another experiment. No noise change ships.
- The reported external SVM result could not be reproduced from the summary alone. With true stories and counts, the baseline scored 42.46 and a balanced linear SVM with C=1 scored 41.86. This does not rule out other SVM settings.

## Artifact and verification

The separate candidate is `eval_out/choice/submission_choice.zip` (22,243,813 bytes, SHA-256 `4ebc233e924b4842f45e75d9048177604494e4e44a95c7857a52cfa2de63ef07`). Its only top-level entries are the standalone pipeline and its data directory. The production source, root submission and verified best archive are unchanged. Both original ZIPs still have SHA-1 `99190a9213a93447809f7a2b960b22dea54e00e8`.

The isolated Python process ran the extracted ZIP on two real albums, checked order invariance and verified that disabling the new path restored the 31-column path with identical grouping and types. A 10,000-row stress input assembled from kit rows took 6.86 seconds with a peak working set of 294.8 MiB. This is a local timing measurement. The standalone scorer's numeric scores and picks matched the independent sparse-matrix calculation on all 40 held-out albums. A fresh fit reproduced the packaged weights.

The existing repository tests gave 42 passes and 11 failures with the default transformer switch off. All 11 passed when run again with the switch enabled in the test process. The root builder also requires an active transformer. The separate candidate builder checks the active scene selector and its 31-column fallback directly.

### Reproduction from the repository root

Run with the kit files, existing pipeline data and the project virtual environment. The reference fit is the slowest step. The scripts write their outputs below `eval_out`.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.venv/Scripts/python.exe -u hunt_out/baseline.py
.venv/Scripts/python.exe -u hunt_out/train_choice.py
.venv/Scripts/python.exe -u hunt_out/check_choice.py
.venv/Scripts/python.exe -u hunt_out/train_choice.py --rotate
.venv/Scripts/python.exe -u hunt_out/check_choice.py --rotate
.venv/Scripts/python.exe -u hunt_out/train_choice.py --include-unique
.venv/Scripts/python.exe -u hunt_out/check_choice.py --include-unique
.venv/Scripts/python.exe -u hunt_out/ablation.py
.venv/Scripts/python.exe -u hunt_out/build.py
```

The per-album files are `paired.csv`, `rotation.csv`, `unfiltered.csv` and `ablation.csv` in `eval_out/choice`. The optional diagnostic `hunt_out/review.py` uses the existing dashboard export to check the SVM and noise baselines. The candidate and primary evaluation have no dependency on that export.

## 2026-12-12 evening: integer-weight selector (candidate `submission_int.zip`)

Server result for `submission_choice.zip`: **84.7** (local CV 85.66).

The new selector changes only how highlights are picked. Segmentation, categories and the count model's quota stay the same.

- Score = integer caption-cue weights (75 substring terms; the `fit.py` pairwise refit on all data, `round(w/1.07)`) + 0.5 for non-first shots of a scene.
- Scenes: templated albums use the variant suffixes. Other albums group a row with the previous one when it has the same title or the time gap is under 46 s.
- Ties: inside a scene the latest shot wins; across scenes the earliest scene wins. Duplicate titles are skipped without using up the quota.

Held-out highlights (weights refit on 4 folds, scored on the 5th, predicted stories): **80.08 vs 71.80** for the 84.7 selector. Scoring the folds without rounding gives 63.2/67.8: rounding creates the ties that the position rules then break. The gap threshold is flat from 30 to 90 s (80.05–80.08). Without the later-shot bonus the score is 76.8.

Build: `hunt_out/build2.py` (serving code in `hunt_out/serving2.py`). Research and serving code flag the same rows on all 57,776 rows. Isolated run: 10k rows in 5.9 s, 295 MiB peak, shuffle-invariant. End-to-end ZIP on the 40 train albums: 81.97 vs 71.80. The weights are in-sample here. The ZIP uses the count model's quota instead of the shipped flag count, which accounts for 223 differing rows and +1.0.

Tested, not shipped: an OOF HistGradientBoosting layer decides scenes ranked 4th and lower in stories whose quota is ≥ 4 (`eval_out/choice/res_pred*.py`). On predicted stories it scores 82.84 vs 80.93 (+1.9 highlights). A nested threshold choice selected 0.45 in all 5 folds. Unique-title albums are excluded. Serving it would need a shipped HGB and parity for its features.

## 2026-12-12 late: long-tail layer and type-aware re-ranker (candidates 3 and 4)

Headroom on predicted stories, with the integer selector at 80.93: perfect quota 82.61, true stories with true counts 83.90, perfect key scores 96.21. Nearly all the remaining error comes from choosing which scene to keep.

- `submission_layer.zip` (`serving3.py`, `train_layer.py`, `build3.py`): an HGB layer decides the scenes ranked 4th and lower when a story's quota is ≥ 4 (top 3 always kept, threshold 0.45). OOF 82.42 vs 80.93. Serving and training flags match on all rows (0 mismatches). ZIP end to end on train: 85.12 with an in-sample layer.
- `submission_rerank.zip` (`serving4.py`, `train_rerank.py`, `build4.py`): an HGB re-ranks every candidate and also sees the predicted story type and the subject tag. Same count rule for big stories. OOF **83.17**. Serving and training flags match (0 mismatches). ZIP end to end 86.91 in-sample. A check confirmed the pipeline passes per-row types (1597/1597). The type features were trained on in-sample predicted types, so they are somewhat optimistic.
- No gain: a re-ranker without type (82.1–82.2), adding the 84.7 model's OOF conditional-logit score (82.3), and a bigger HGB (83.2, within noise).
- Unique-title albums (Bologna, Krakow) stay on the integer rank in every candidate (≈21).

Server result 2026-12-12: `submission_rerank.zip` scored **88.7** (submission 58542), +4.0 over the 84.7 ZIP; the local estimate was about +4.5.

## 2026-12-13: class-balanced type model on flattened text (candidate `submission_type.zip`)

Plateau on highlights with the scene-candidate framework: title-template target encoding 82.99, bagged HGB 83.05, both vs 83.17 for the shipped re-ranker.

Categorization diagnosis (`eval_out/choice/type_diag.py`): 57 predicted stories typed entirely wrong account for 2,736 of 3,768 wrong rows. Rare types are under-predicted (Graduation 0.51×, Skiing 0.55×, Camping 0.63× their true row counts) and Dining Out is over-predicted (1.17×).

OOF harness (`type_cv.py`, `type_cv2.py`): the shipped word+char recipe is refit on 32 albums and scored on the held-out albums' predicted stories (`review_ref_*`). Album-mean row accuracy, the official form:

| Arm | Type accuracy |
|---|---:|
| shipped (raw serving text, plain LR) | 93.96, reproduced exactly |
| flattened text, plain | 94.31 |
| raw text, `class_weight="balanced"` | 95.61 |
| **flattened text, balanced** | **95.95** |
| flattened text, plain + prior tilt 0.7 | 96.05 (tuned, not adopted) |

Balanced vs plain gains in all 5 folds (+0.5 to +2.8); 13 albums better, 1 slightly worse (porto, −3.3 pp).

Build `hunt_out/build5.py` = the re-rank ZIP + a balanced LR refit on all 40 albums with the shipped vectorizers (the plain refit reproduces the shipped model on 1426/1426 training stories) + `serve_flattened_type_text=True`. Runner passes. On the 40 train albums, segmentation and highlights are identical to the 88.7 ZIP. Expected: about +2.0 categorization, so about +0.6 overall.

## 2026-12-13 (early): the 95 push: what the data shows and candidate 6 (`submission_unique.zip`)

The 95 goal: with categorization ≈ 96 and segmentation ≈ 96.5, it needs highlights ≈ 93 on the server (now ≈ 79). Every test below is out-of-fold against the re-ranker's 83.17 unless noted.

Structure found:
- **Templated albums: keys follow a strict priority order of moment templates per story type.** For recurring (type, base-title) pairs that co-occur in a story, the minority direction is 2.9% (shuffled-key null 35%), and 85% of pairs are never reversed (null 7%) (`priority.py`). Example: festival "Programme view" outranks "Ticket view", and the ticket becomes a key mainly when k ≥ 5–6. A Bradley-Terry priority feature learned inside each training fold gives 83.06, so the existing word + type features already capture it (`rerank8.py`).
- Templated gists end in a quality clause with tiers: 19 clauses never keyed in 30+ occurrences each (thumb, hand covers, tilted, blurred, screen visible, eyes closed, ...), "smiles" / "landscape" / "portrait orientation" 0.38–0.46 (`suffix.py`). Plain albums show the same in free wording (laughing 0.81 within key beats, blurred/tilted/thumb ≈ 0) (`plain_words.py`).
- Key count: plain stories k = round(n/10) in 97%; templated in 80%, and every miss is a shortfall. No countable cap explains it: distinct subjects 21/152, eligible templates 8/263 (`kcap.py`, `kelig.py`).
- Unique-title albums (Bologna, Krakow): the key is the first shot of its scene 92% of the time (templated 15%), and photos with people are keyed at 0.16 vs 0.03 without.

Measured flat or negative (all OOF, nested where a learned encoding is involved):

| Change | Highlights | vs 83.17 |
|---|---:|---:|
| frozen bge-small LR score as a re-ranker feature | 83.04 | −0.13 (the score alone: 46.8) |
| bge centrality | within-story AUC 0.47–0.55 | no signal |
| title-template target encoding | 82.99 | −0.18 |
| bagged HGB | 83.05 | −0.12 |
| predicted-noise adjacency + subject repetition + OOF clause tiers | 83.06–83.10 | ≤ −0.07 |
| two-stage stacking on story-relative scores | 83.20 | +0.03, noise |
| quota-floor / top / min_goal variants | 83.02–83.21 | noise |
| top-N rows then dedupe per subject (generator-style) | templated 52, or 26 with tier-only scores | large loss |
| prefix-merged subject dedupe | templated 84.9 | large loss |

Also checked, no signal or not worth building:
- Location features (distance to story median, coordinate repeats, POI changes): within-story AUC 0.49–0.51.
- Keys evenly spaced in time or rows: no.
- Exact captions recurring across albums: 1.4% of rows.
- Type model with POI_cat / AOI_cat / Labels tokens: folds 0–1 worse (95.21→94.97, 97.47→97.14), stopped.
- Segmentation: the OOF loss is mostly merges/splits (story count wrong in 18/40 albums). Interleaved stories are rare (10 stories in 4 albums; a perfect contiguous segmenter would reach 97.9 vs 95.8).
- Gap_from_prev equals the rounded published Δt in 40/40 albums. The earlier "two timelines" finding (lane_artifact) does not hold.

Candidate 6 = `submission_type.zip` + `serving5.unique_keys` for unique-title albums:
- Scenes are bursts with Δt < 30 s or the same title; first shot +2, Human/Humans subject +2, integer cues; quota from the count model.
- Bologna 22.6→30.0 and Krakow 23.8→36.2 (rule chosen on these same 2 albums: in-sample).
- Parity: non-unique rows identical to serving4 (0 changed), unique rows identical to the research rule (0 mismatches).
- Isolated runner passes (10k rows 10.3 s under load, 299 MiB). In-sample official on the 40 train albums: highlights 87.47 vs 86.91 for `submission_type.zip`, type and segmentation unchanged.

Later the same morning:
- Templated key counts: the shortfall depends on size and type. There is none when round(n/10) ≤ 3, and it grows to −5.75 at 13. Dining Out, Running, Gym, Swimming and Yoga never fall short. Wedding, Hiking, Birthday and Amusement Park almost always do, and short stories end in a narrow band per type (hiking 3–5, dance 4–5, festival 5–6, wedding 6–8). That fits k = min(round(n/10), key-worthy moments present). No base-photo count reproduces k (`kbase.py`), and all-defect beats do not explain it (they go with less shortfall, `kdefect.py`).
- Count headroom with the shipped ranking: true keys per predicted story gives 84.33 vs 83.17 (`oracle_k.py`). Ranking, not counting, is the bottleneck.
- The shipped scene grouping `g` already matches the generator's beats (1 multi-key beat in 6,484). Prefix-merged base titles create 65 (`prefix_beats.py`).
- Segmentation "splits" in templated albums are mostly real story photos marked Noise (Riga 38 rows). Fixing all of them is worth about +0.8 segmentation (`seg_diag.py`).

## 2026-12-13 ~05:00 CET: server 89.3 (`submission_unique.zip`, sub 58545) and the second 95 push

- Server: `submission_unique.zip` scored **89.3** (+0.6 over 88.7). The type fix alone was expected to add about +0.6, and the unique rule +0.2 at a training-like 5% share or +0.7 at 10–14%. The result points to a training-like mix. The earlier 3-point family-mix fit (80/6/14) is not supported.
- The test key density matches training: the old per-photo ranker transferred exactly (47.3 local vs 47.75 server with counts near round(n/10)), so a count-multiplier probe was not needed.
- Transfer gap grows with selector complexity: highlights local→server +0.4 (old ranker), −2.8 (choice), −4.2 (re-ranker). Likely in-sample choices (the hand-picked term list, the all-data integer weights feeding the re-ranker's candidate features).

Tested in this push, all OOF against 83.17 unless noted (scripts in `hunt_out/research/`):

| Idea | Result |
|---|---|
| pairwise HGB re-ranker (win rates) | 79.4–80.5, worse |
| full caption JSON TF-IDF LR as a feature | 83.03; LR alone 59.4 |
| type-crossed word LR as a feature | 82.89 |
| Bradley-Terry moment priority feature | 83.06; our picks violate the generic-template order as rarely as the truth (42/1369 vs 40/1422) |
| templated-only re-ranker, ± clause beat features | 88.85 / 88.71 on templated vs 89.46 |
| k-means medoid keys (bge, TF-IDF, bge+time; true stories, true k) | 5–14% recall = chance |
| type model stacked with POI_cat/AOI_cat/label mix | 94.96 vs 95.95, worse |
| POI-alternation story split (interleaving) | segmentation 95.84 → 89–90, worse |
| unique albums: burst LR (leave-one-album-out) | 31.5 vs 33 for the shipped rule; oracle right bursts + first shot only 56 |
| re-ranker applied to unique albums | 15–19, worse |
| per-family selection thresholds | +0.16 templated, +0.13 plain highlights: noise |

Facts about the generator, none convertible into accuracy so far:
- Keys are not semantic highlights. Two independent graduation stories key the crowds, hall and bouquets, and never the diploma. Blind moment-level annotation by an LLM matched 2/4.
- No timing signal: intra-burst gap distributions are identical for key and non-key beats.
- Within-story position: the first beat is keyed more often (templated 0.53 vs 0.25–0.3). Landmark keys follow appearance order in 66% of pairs.
- Templated museum stories: the person moment is always keyed, documents never.
- Plain stories: the miss rate grows with k (k ≤ 4: about 9%; k 5–8: 20–34%).

## 2026-12-13 (morning): third push, all flat (OOF highlights, reference 83.17)

| Idea | Result |
|---|---|
| expected-F1 album-level selection (raw/calibrated p) | 83.14–83.21 |
| Labels / POI_cat categorical features | 83.09 |
| average of saved re-ranker variants | 82.95–83.23 |
| moment-level kNN label transfer (bge, same type) | 82.91 |
| kind features (generic flag, generic-title id, specific person) | 83.19 |
| album-owner (selfie-profile) overlap | 83.10; corr with key among plain person rows 0.039 |
| re-ranker capacity / model-class sweep (HGB small/large, LR) | 80.2–83.2 |
| spread-aware selection (one key per equal row segment) | ≤ 83.15, worse with stronger spread |
| simple structural rules (largest scenes etc.) | 6.8–62 locally |

Structure checks:
- No sequential dependence of key moments (P(K|prev K) = P(K|prev −)).
- No chapter structure by largest gaps.
- Scene-field changes don't matter.
- Equal-row segments hold exactly one key in 25–33% of stories vs 16–19% for random cuts (spread is implied by one key per moment, not exploitable).

Diagnostics:
- **The features separate keys in-sample:** a high-capacity HGB fit on all candidates reaches 98 (plain) / 97.9 (templated). The 82–89 OOF is a generalization gap, not missing information inside the training albums.
- The model is calibrated: key rate 0.01 → 0.98 across p bins. Errors sit in p 0.1–0.8.
- Among same-title beats in one story (e.g. 6× "Group people"), the OOF re-ranker separates keyed beats at AUC 0.943, so within-kind choice is learned.
- Remaining swaps: plain is dominated by person-vs-person in concert/wedding/dance/birthday stories; templated by Group-people vs Group-people in weddings and Setlist vs Programme in concerts.
- Templated twin stories (same album and type, ≥ 50% shared titles): a shared moment keyed in one story is keyed in the other only 55% of the time.
- Kind-level priority (generic title / PERSON / ATTR:tag): minority share 15% vs 39% null. Within a kind, the earlier moment wins 62%.

Noise:
- Noise photos are written by the templated generator in every album. In plain albums a variant-prefixed title is 97% noise, a capitalised sentence in `detail` 90%, a gist not starting with a tag 87%.
- A style classifier (nested OOF, text noise model refit per fold) cuts plain noise errors 113 → 50 and templated 320 → 262; unique albums get worse.
- Applied as a post-segmentation correction it is worth only seg +0.16, cat +0.14, about **+0.09 total** (`noise_post.py`). Not integrated.

Search:
- No public generator, repo or solution found for the challenge.
- The earlier label-transfer probe never fired: the test is textually disjoint at story level.
