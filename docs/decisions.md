# Decisions A–AE

The code, the config and the run logs refer to analysis decisions by letter ("decision F",
"decisions L–Q"). This file lists them. Each was fixed in `configs/default.yaml` before the data it
concerns was read: a review stage wrote the evidence, the value was set in the config, and the
production stage refuses to run while its value is `null`. The letters S and T are skipped (they name
data sets). The reasons and evidence for each choice are in the report (Method and Appendix A).

| | Decision | Value | Config key |
| --- | --- | --- | --- |
| **E0: data audit and mask QC** | | | |
| A | Brain mask; failed synthetic MRI | pixels > 0.02, every region ≥ 30 px kept, filled; an MRI with < 20 px of tissue counts as failed (flag only, never excludes its mask) | `brain` |
| B | What counts as a lesion | an 8-connected component of at least 4 px | `lesions.connectivity`, `lesions.min_lesion_area` |
| C | Specks near a lesion | a smaller component within 2 px of a lesion is attached to it (stray); others are dropped (speck) | `lesions.attach_gap` |
| D | Noisy synthetic masks | more than 9 isolated specks: left out of the main audit, reported separately | `qc.max_isolated_specks` |
| E | Sampling filters on the held-out sets | only the pixel-sum limit (< 2,000 px) is applied; it removes no real slice | `filters` |
| **E1–E3: detectors and calibration** | | | |
| F | Lesion position (E2) | pixel coordinates; position factor with σ = 0.05 × 128 = 6.4 px; prefilter 25.6 px | `detectors.lesion` |
| G | Informative lesion (E2) | at least 12 px: the smallest area from which the chance lesion-match rate stays ≤ 10% | `calibration.informative_bound_px` |
| H | Copy thresholds | 95th percentile of H-cal, separately for single- and multi-lesion slices, for both detectors | `calibration.strata` |
| **E4: planted-copy validation (the gate)** | | | |
| I | Planting design | 20 training patients × 5 lesion slices (10 with ≥ 3 multi-lesion slices); variants P1 exact, P2/P3 shift 2/5 px, P4 rotate 5°, P5 erode/dilate 1 px, P6 remove/add a lesion; the gate counts only masks that keep every informative base lesion | `validation.bases`, `validation.variants`, `validation.gate` |
| J | A planted copy is caught | flagged, and the named source patient is the base patient | `validation.caught` |
| K | Go/no-go criteria | P1 100% by both detectors; P2, P4 ≥ 90% by either; P6 ≥ 80% by E2; H-eval false positives ≤ 7% (E1 copy, E2 full) and ≤ 12% (E2 flagged); P3, P5 reported only. Three false-positive criteria failed by 0.1–0.4 points and were accepted as a recorded deviation | `validation.criteria`, `validation.accepted_deviation` |
| **E5: main audit (scored once; analysis locked)** | | | |
| L | Audit sets | S main = clean + minor masks; noisy masks as separate rows | `audit.sets` |
| M | Main test | excess of S over H-eval for E1 copy and E2 full, single and multi (4 tests), Holm-adjusted, α = 0.05 | `audit.primary` |
| N | Counting copies | per source patient; source slices within 2 of each other form one chained group | `audit.window` |
| O | Sensitivity variants | 99th-percentile thresholds, σ = 0.08 × 128, informative bound 10 and 25 px, drop-only lesions | `audit.sensitivity` |
| P | H2 at equal false-positive rate | E1 threshold lowered on H-cal to E2 flagged's false-positive rate (τ_D*) | `audit.h2` |
| Q | Near-exact copy | E1 score ≥ 0.9 and above every held-out score in its stratum and size bin | `audit.near_exact` |
| **E6: exposure, rarity, duplication** | | | |
| R | Exposure | one source per flag; expected share from H-eval's nearest neighbours, smoothed with m = 52.5 (105 as sensitivity) | `exposure.expected` |
| U | Copying vs typical placement | dispersion against its null, and the AUC of margin and source rarity of S flags vs H-eval chance flags; rule amended after the placement mock, before S | `exposure.reading` |
| V | Rarity and H3 | slice rarity; patient rarity from five features (k = 5 nearest patients); Spearman with 10,000 permutations | `exposure.rarity` |
| W | 3D lesions and H1 | slice-to-slice linking (26-connectivity as sensitivity); H1 = weighted mean over size bins of ρ(S) − ρ(H-eval) | `exposure.lesions3d`, `exposure.h1_size_bins_px` |
| **E7: match reports** | | | |
| X | Report selection | one report per chained group of the strong tiers, the top 5 exposed patients, 10 random S multi-lesion flags, 10 random H-eval chance flags | `reports.selection` |
| Y | Deletion test | remove the top vs the smallest contributor; drop in C, drop in E1, and a full re-match | `reports.deletion` |
| Z | Correctness and taxonomy | source patient ≥ 90% (P1, P2, P4, P6), lesions ≥ 80% (P6), slice window ± 2; rule-based taxonomy | `reports.correctness`, `reports.taxonomy` |
| **E8: paired-MRI check** | | | |
| AA | Group A | E7's strong cases (one per chained group), compared with their source slice | `paired.group_a` |
| AB | Group B | 5 matched masks novel to both detectors per case (lesion count, size, brain area) | `paired.controls` |
| AC | Measure | SSIM (σ 1.5 px, data range 10) in the lesion neighbourhood (+8 px), after z-scoring each image in its brain and aligning by E1's shift; whole brain and ring as secondary | `paired.measure` |
| AD | Test and reading | AUC of group A vs B, judged against H-eval flagged vs novel | `paired.test` |
| AE | Rehearsal | H-cal as null, planted P1/P2 copies as positive mock, before S's MRIs are read | `paired.rehearsal` |
