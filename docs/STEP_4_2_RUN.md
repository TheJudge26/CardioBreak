# Step 4.2 real-data evaluation

**Status: complete.** The ten counter-features, real clean/A-D benchmark,
paired component confidence intervals, audit and Figure 6 are complete. This
clean-only 61-feature model does not demonstrate improved attack resistance on
the evaluated DFD cohort.

The 2026-12-09 run uses the supplied public
[CardioBreak_Data Drive](https://drive.google.com/drive/folders/1FOFKjwQAWsqsZ958UAOtzy1g_iSNugil).
Its DFD inventory contains 3,432 source videos. The existing seeded pair selector
(`max_pairs=80`, `n_splits=5`, `seed=42`) chose 160 sources, which were downloaded
without transcoding (1.255 GiB). Each source byte size matches its original v2
ROI cache. Transfer records include the Drive ID, local path, byte size and SHA-256.

The source cohort is staged in `data/step42/dfd_dataset`; local copies of the
existing ROI caches are in `data/step42/cache/m2_roi_signals`. The frozen baseline
reproduces the published ROC-AUC `0.6685483870967742`, with 122 usable clips
(62 real, 60 fake), 36 clean true-positive fake targets, and five connected
identity components. The same five folds are used for both defense classifiers.

Clean perimeter extraction completed for all 122 baseline clips and 348 windows,
with no per-clip failures. All 36 original attack targets completed A-D injection
and feature extraction (144 attacks, zero skipped attacks); every saved feature
archive passed provenance validation. One lossless sample per variant is retained.

The final defense cohort requires usable matched real/fake partners. This leaves
116 clean clips (58 real, 58 fake) and 335 clean windows, with 35 attacked targets
per variant. Six baseline clips lack a usable matched partner and are excluded
from both classifiers; one of those six is an original attack target. No archive
is missing or corrupt. The result's `skipped` list records the six clean exclusions
and that target's four corresponding attack exclusions. The five original fold
assignments remain intact.

## Measured results

The two classifiers are refitted on identical clean inputs and scored on the
original identity-disjoint folds. Each attack scenario retains all 116 clean
cohort members, replacing only the 35 attacked fake scores. Fake acceptance is
the fraction of those 35 targets classified as real by window-majority vote;
the targets were selected by the original 122-clip model. It is not conditioned
on being a clean true positive of each refitted classifier.

| Input scenario | 51-feature AUC | 61-feature AUC | Paired AUC gain (95% CI) | Targeted fake acceptance, 51 → 61 |
|---|---:|---:|---|---|
| Clean | 0.6837 | 0.6959 | +0.0122 [-0.0017, +0.0421] | — |
| Variant A | 0.6186 | 0.6213 | +0.0027 [-0.0277, +0.0723] | 37.1% → 40.0% |
| Variant B | 0.6085 | 0.6034 | -0.0051 [-0.0292, +0.0384] | 31.4% → 42.9% |
| Variant C | 0.6034 | 0.5910 | -0.0125 [-0.0342, +0.0382] | 40.0% → 45.7% |
| Variant D | 0.6115 | 0.6133 | +0.0018 [-0.0169, +0.0542] | 28.6% → 34.3% |

The augmented model's clean accuracy rises from 62.9% to 65.5%, while real-clip
false positives rise from 32.8% to 37.9%. AUC differences are small and mixed
under attack, all five paired gain intervals include zero, and targeted fake
acceptance increases for every variant. These observations do not establish a
robust defense. Training uses clean clips only; no attacked held-out examples
are used to tune the models. Five identity components, geometric control-region
contamination and the single additive amplitude limit the result's scope.

![Figure 6: Clean and A-D ROC curves for the same-cohort 51- and 61-feature models.](figures/fig6_defense_roc.png)

The [audited prediction JSON](results/step42_spoof_defense.json) contains per-video
scores, ROC curves, exclusions and all 1,000 valid paired bootstrap draws' summary
statistics. The [provenance JSON](results/step42_provenance.json) records fold
identity separation, source and feature-archive hashes, package versions, code
hashes and the original attack metrics.

The separate original-fold attack measurements below cover all 36 targets on
the original 122-clip baseline (clean AUC 0.6685483871). They differ from the
51-feature refit above and from the historical A-C publication run:

| Variant | Original-model bypass (n=36) | Full 122-clip attacked AUC | Mean PSNR (dB) |
|---|---:|---:|---:|
| A | 38.9% | 0.6140 | 54.35 |
| B | 38.9% | 0.6094 | 54.35 |
| C | 36.1% | 0.5901 | 54.35 |
| D | 36.1% | 0.6062 | 54.36 |

## Reproduction

Run from `D:\CardioBreak` with the Python 3.12 `.venv`. These commands keep one
sample per variant and archive compact defense features before deleting the
remaining temporary lossless attack videos:

```powershell
make attack DRIVE_DATA=data/step42 MAX_PAIRS=80 MAX_CLIPS=36 KEEP_SAMPLE_VIDEOS=1 PURGE_ATTACKS=True DEFENSE_FEATURES=cache/spoof_defense/attack_features ATTACK_CACHE=cache/step42/attack_roi_signals ATTACK_RESULTS=cache/step42/attack_results.json
make defense DRIVE_DATA=data/step42 MAX_PAIRS=80 ATTACK_RESULTS=cache/step42/attack_results.json SPOOF_DEFENSE_RESULTS=cache/step42/spoof_defense_results.json
```

Defaults for this run are additive modulation, amplitude `0.8`, seeded target BPM
`62–82`, attack duration up to `15 s`, clean duration up to `20 s`, target height
`720`, and `10 s` feature windows at `5 s` stride. Clips shorter than these limits
retain their actual duration. The baseline and augmented models train on clean
windows only. Each attacked clip is evaluated by the fold that excluded all of
its connected identities. The attack cohort is selected once using the original
51-feature baseline; the final comparison refits both feature sets on identical
usable paired skin/perimeter windows.

Feature archives record the original fold signature, video ID, variant, source
content hash/size, model hash, extraction settings and ordered 51+10 columns.
They use an independent versioned format; the original RGB/ROI/landmark schemas
remain `3`/`2`/`1`. Missing feature archives regenerate on attack resume. Invalid
archives and unusable clips appear in the defense result's `skipped` list.

## Artifacts

| Local path | Contents |
|---|---|
| `cache/step42/drive_inventory.json` | Source Drive IDs and relative paths |
| `cache/step42/selected_sources.json` | Original seeded selection and metadata |
| `cache/step42/staging_report.json` | Verified downloads, sizes and hashes |
| `cache/step42/baseline.json` | Frozen baseline signature, folds, predictions and targets |
| `cache/step42/clean_extraction.json` | Clean feature-window counts, control coverage and failures |
| `cache/step42/attack_results.json` | Complete 36-target A–D attack metrics and feature artifact paths |
| `cache/spoof_defense/attack_features/` | Aligned attack feature archives |
| `cache/step42/spoof_defense_results.json` | Final clean/A–D ROC and acceptance metrics |
| `figures/fig6_defense_roc.png` | Final plotted comparison |
| `docs/results/step42_spoof_defense.json` | Audited, shareable clean/A-D predictions, ROC curves and paired intervals |
| `docs/results/step42_provenance.json` | Source hashes, paired counts, identity-fold audit and metric checks |
| `docs/figures/fig6_defense_roc.png` | Report copy of Figure 6 |

Export the completed report artifacts with:

```powershell
.venv/Scripts/python.exe scripts/finalize_spoof_defense.py
```

The exporter rechecks every staged source's byte size and SHA-256, original fold
membership, train/test identity separation, matched real controls and attacked
target cohorts, then recomputes each AUC from the saved video predictions. It
requires all four variants and finite JSON before copying the results and figure.

Implementation verification passed all 175 tests in 784.451 seconds with
`PYTHONWARNINGS=error`, zero failures/skips and no Python warnings. All 30 Python
source/test/script files compile and `git diff --check` passes. The real MediaPipe
extraction logs contain native startup/feedback diagnostics; those are distinct
from Python warnings in the offline test suite.

`make defense` also computes paired 61-minus-51 AUC intervals using 1,000
connected-identity-component bootstrap draws (`DEFENSE_BOOTSTRAPS=1000`). Every
draw uses the same videos for both classifiers. These are percentile intervals
over fixed OOF predictions; training is not repeated per draw. With five identity
components they remain exploratory. The non-skin control is a geometric upper
face ring, so pose and adjacent skin can contaminate it.

`cache/`, generated `figures/`, staged sources and lossless samples remain local.
The run does not supply the missing FF++ c23 data required by Step 4.1, and its
five DFD identity components retain the original finite-sample limitation.
