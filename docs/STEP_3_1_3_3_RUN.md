# Steps 3.1 and 3.3 real-data evaluation

**Status: complete.** This run uses the supplied DFD sources staged for Step
4.2 and the unchanged frozen baseline signature
`5231a5d6aa3668fc2e4a71e5aa57e7ee49f04df486f7789a0ca1b83dbd31f293`.
It does not use FF++ or UBFC for classification.

## Step 3.1: additive versus multiplicative

All 36 original frozen-model true-positive DFD targets were processed for each
of Variants A-D at amplitude `0.8`. Additive and multiplicative runs use the
same target order, BPM schedule, waveform seeds, dither seeds and frozen
identity-disjoint OOF detector folds. Every variant has 36 paired successful
targets and zero failures.

| Variant | Additive bypass | Multiplicative bypass | Additive attacked AUC | Multiplicative attacked AUC | Additive PSNR (dB) | Multiplicative PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|
| A | 38.9% | 33.3% | 0.6140 | 0.6091 | 54.349 | 54.355 |
| B | 38.9% | 38.9% | 0.6094 | 0.6097 | 54.349 | 54.355 |
| C | 36.1% | 33.3% | 0.5901 | 0.5925 | 54.349 | 54.354 |
| D | 36.1% | 30.6% | 0.6062 | 0.6086 | 54.360 | 54.363 |

The clean full-cohort AUC is `0.6685483871`. Multiplicative modulation lowers
measured bypass for A, C and D, leaves B unchanged, and changes PSNR by less
than `0.006 dB` per variant. These are exploratory five-component results.

## Step 3.3: H.264 compression survival

The real grid covers A-D, amplitudes `{0.8, 1.2, 1.6, 2.2}`, and target bitrates
`{2000, 1000, 500}` kbps. It contains 48 valid points and zero skipped points.
Each variant uses one fixed original-model true-positive target, so the result
is a per-variant curve and not a 36-target aggregate. Every encoded stream is
real `libx264`, `yuv420p`; temporary MP4s are removed after scoring.

| Variant | 2000 kbps detector / pulse | 1000 kbps detector / pulse | 500 kbps detector / pulse |
|---|---:|---:|---:|
| A | 0/4 · 4/4 | 0/4 · 4/4 | 0/4 · 4/4 |
| B | 0/4 · 4/4 | 0/4 · 4/4 | 0/4 · 4/4 |
| C | 0/4 · 4/4 | 0/4 · 3/4 | 2/4 · 3/4 |
| D | 0/4 · 4/4 | 0/4 · 4/4 | 0/4 · 3/4 |

The amplitude order within each cell is `0.8/1.2/1.6/2.2`. Compression PSNR
is approximately `40.2`, `38.2`, and `35.8 dB` at 2 Mbps, 1 Mbps, and 500 kbps.
The compact audit includes measured bitrate, encoded size/duration, attack and
compression PSNR, recovered BPM, pulse survival, detector probability and
frozen-fold bypass survival.

## Artifacts and reproduction

- `cache/roadmap/modulation_comparison.json` — complete paired Step 3.1 data
- `cache/roadmap/multiplicative_results.json` — multiplicative per-target records
- `cache/roadmap/compression_sweep.json` — complete 48-point Step 3.3 data
- `docs/results/roadmap_step31_step33.json` — validated compact audit and hashes
- `scripts/run_missing_roadmap_evals.py` — resumable runner
- `scripts/finalize_roadmap_evals.py` — finite-JSON, cohort/grid and hash audit

Run from `D:\CardioBreak`:

```powershell
make roadmap-evals
.venv/Scripts/python.exe -W error scripts/finalize_roadmap_evals.py
```

The runner reuses valid per-target/per-variant checkpoints and completed
compression JSONs, so an interrupted invocation does not need to regenerate
finished attacks.
