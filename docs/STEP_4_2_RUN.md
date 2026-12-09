# Step 4.2 real-data evaluation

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

The clean perimeter and attack extraction jobs are running. Defense results
will be recorded only after extraction and scoring finish.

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
| `cache/step42/attack_results.json` | Incremental A–D attack metrics and feature artifact paths |
| `cache/spoof_defense/attack_features/` | Aligned attack feature archives |
| `cache/step42/spoof_defense_results.json` | Final clean/A–D ROC and acceptance metrics |
| `figures/fig6_defense_roc.png` | Final plotted comparison |

`cache/`, generated `figures/`, staged sources and lossless samples remain local.
The run does not supply the missing FF++ c23 data required by Step 4.1, and its
five DFD identity components retain the original finite-sample limitation.
