# CardioBreak Upgrade Roadmap & Handoff Playbook

Audience: engineers and coding assistants resuming work in `D:\CardioBreak`.
This records the user's updated roadmap. Completed capabilities should be reused.
Research measurements are complete only when the specified datasets have been run;
synthetic tests establish implementation behavior and do not establish bypass gains.

## Current implementation and constraints

The repository includes `rppg_core.py`, `deepfake_detector.py`, `pulse_attacker.py`,
`forensics_benchmark.py`, the standalone `webcam_demo.py`, the four-act `ui/`
console, and Makefile shortcuts. The web UI was added in commits
`c7054a1`–`533dda5` and already supplies:

- Live POS/CHROM BPM and FFT spectra over 6/10/15-second windows through
  `LiveRPPGTracker` and `compute_cardiac_spectrum`.
- Multi-ROI detector telemetry (coherence, coherence contrast, PLV, entropy,
   PAPR, BPM spread), a deepfake simulator, and live pulse Variants A/B/C/D.
- Feathered skin injection, split/delta/boost views, and amplified pulse heatmaps
  through `render_delta_heatmap` and `compose_delta_comparison`.
- Offline presenter packs (`ui.prepare_demo`), browser-camera WebSockets,
  uploaded MP4/AVI/MKV/MOV files, charts, and session scorecards.

Ground rules:

- Preserve `CACHE_VERSION = 3`, `ROI_CACHE_VERSION = 2`, and
  `LANDMARK_CACHE_VERSION = 1`, including the existing Drive `.npz` schemas.
- UBFC validates heart-rate MAE only. DFD/FF++ real/fake comparisons remain
  matched to same-corpus sources and use `split_by_connected_identities`.
- Preserve `/api/*`, the `DemoManifest` schema, and compatible `PreviewWorker`
  public methods. New optional settings must preserve existing callers.
- Use the project's Python 3.12 `.venv` on Windows. Unit/integration tests mock
  MediaPipe. Codec tests use actual bundled FFmpeg.
- After each phase, compile all source/tests, run `git diff --check` and
  `make test` with zero errors/skips/warnings, smoke-check `make ui` whenever
  changing `ui/`, and sync verified counts/options in README, Makefile and REPORT.
- Native smoke checks must state their input and limits; a synthetic no-face
  clip does not validate physiological recovery or research accuracy.

## Status

| Step | State |
|---|---|
| 1.1 Docs, prepare command, charts | Complete |
| 1.2 Trained 51-feature UI detector | Complete |
| 1.3 Optional real H.264 verification | Complete |
| 2.1 UBFC cache/lifecycle hardening | Complete; original 6-gt recording rerun on supplied Drive data |
| 2.2 SVM warning cleanup | Complete, including Starlette test-client warning cleanup |
| 2.3 Camera/clip pipeline extraction | Complete; standalone detection badge remains optional |
| 3.1 Multiplicative modulation | Complete: real 36-target additive-vs-multiplicative comparison audited |
| 3.2 Multi-harmonic Variant D | Complete: real amplitude/bitrate compression survival measured separately |
| 3.3 Attack compression-survival sweep | Complete: 48-point real DFD H.264 grid, zero skipped points |
| 4.1 Expanded identity clusters | Multi-corpus loader/matching, pair-failure isolation, bootstrap metadata and `make bootstrap` implemented; real `>=20`-component run and revised CIs pending FF++ c23 data |
| 4.2 Spoof-aware defenses | Complete: real matched clean/A-D comparison, paired CIs, audited JSON and Figure 6; no demonstrated defense gain |

## Phase 1: UI model fidelity, docs and presentation

### 1.1 Prepare, README and REPORT (complete)

- `make prepare` invokes `python -m ui.prepare_demo --drive <DRIVE_DATA>` to copy
  clips, figures, metrics manifest and available weights into `demo_assets/`.
- `check-drive` provides a readable missing-mount tip for Drive-dependent targets:
  demo, compare, results, figures, ubfc, rppg-clip, detector, attack, benchmark,
  prepare, and new data-dependent comparison targets.
- README documents preparation, all four acts, uploads and browser/OpenCV cameras.
- Five published PNG figures are tracked in `docs/figures/` and embedded in REPORT
  sections 3–6. Generated `figures/` and presenter assets remain ignored.
- REPORT section 6.4 covers the web console and standalone viewer. Counts reflect
  the verified suite; original roadmap counts (108/111) are historical.

### 1.2 Actual trained detector in Acts 2–3 (complete)

- Portable JSON export contains ordered 51 features, StandardScaler mean/scale,
  and binary LogisticRegression coefficients/intercept, with no pickle dependency.
- `save_detector_weights` / `score_detector_weights` are tested against sklearn
  `predict_proba` to `1e-10`; `models/dfd_detector.json` ships with the project.
- Preparation can copy weights or explicitly validate/refit from matching v2 DFD
  ROI traces. Saved metrics alone cannot reconstruct coefficients.
- Proxy remains the default. Trained mode uses `extract_video_window_features`
  plus portable probabilities; `/api/detector-config` accepts `scoring_mode`.
- UI displays model and threshold (`0.50` proxy, `0.65` trained UI). Offline
  benchmark voting remains `0.50` and ROC-AUC success gating is separately `0.65`.
- Trained scoring is covered on uploaded/prepared clips and both comparison sides.

### 1.3 True H.264 option (complete)

- Uploaded stress clips can pre-encode asynchronously with
  `reencode_h264_bitrate`, `preset="ultrafast"`, TV-range `yuv420p`, no audio.
- Original/encoded frame positions remain aligned through playback and looping.
- Source/codec/bitrate changes cancel pending work and clean temporary files after
  decoder release. API/session telemetry records target and measured bitrate,
  encoded size/duration, codec and pixel format.
- Fast JPEG Sim preserves the 24 FPS live-camera path. H.264 encodes uploads
  as supplied; upload an attacked clip to examine compression survival.

## Phase 2: Stability, warnings and UI refactoring

### 2.1 Harden `evaluate_ubfc_clip` (complete)

- Share size-indexed `_index_rppg_rgb_cache` in `rppg_core.py`, reused by
  `forensics_benchmark.py`; support optional `rgb_cache_dir` in the core helpers.
- Try local fingerprint caches first, skip incompatible/corrupt/ambiguous portable
  entries, and preserve the portable caches without rewriting them.
- Refresh MediaPipe every 500 raw frames, preserving EMA coordinates, motion and
  timestamps. `landmarker_reset_interval` permits overrides.
- `make rppg-clip` passes Drive `cache/rgb_signals`. Cached synthetic evaluation
  and a 2,001-frame native tracker-lifecycle smoke passed. The original `6-gt`
  recording was rerun from the supplied Drive using its portable RGB cache; the
  result is recorded in `cache/roadmap/ubfc_6_gt_result.json`. It produced 13
  valid windows: Green MAE `8.043 BPM`, CHROM `3.680 BPM`, and POS `3.559 BPM`.
  This remains an UBFC heart-rate check only and does not enter DFD classification.

### 2.2 sklearn SVM calibration (complete)

- Replace `SVC(probability=True)` with explicit sigmoid `CalibratedClassifierCV`,
  `cv=3`, `ensemble=False`; support RBF/linear aliases and old constructor names.
- Use two calibration folds for minority count two; use balanced logistic
  (`C=0.2`) for one minority training sample. Select using training counts only.
- `fold_classifiers` records actual classifier, calibration and fallback reason.
- `make test` rejects ResourceWarning and FutureWarning. `httpx2` resolves the
  newer Starlette TestClient warning while retaining `httpx` for older releases.
- Published logistic metrics and weights remain preserved. Fresh SVM probabilities
  can differ from the former libsvm calibration.

### 2.3 Modularize `ui/capture.py` (complete)

- `camera_pipeline.py` and `clip_pipeline.py` handle per-frame analysis/rendering;
  `PreviewWorker` retains resource ownership, source state, locks and publishing.
- Existing methods/API and MediaPipe/compression test hooks remain compatible.
- Regression tests reject detection results arriving after stop/source changes.
- Optional remaining enhancement: an opt-in standalone `webcam_demo.py --detect`
  badge reusing the live analyzer/portable model. Do not duplicate detector logic.

## Phase 3: Attacker algorithmic upgrades

Goal: test whether spoofing realism/bypass can exceed the published 38.9% at
amplitude 0.8 FFV1 and measure survival under H.264. Improvements are hypotheses
until the corresponding evaluations have been run.

### 3.1 Beer–Lambert contrast-normalized modulation (real DFD run complete)

- Add `modulation_mode: Literal["additive", "multiplicative"] = "additive"`
  to `inject_variants_into_video` and `LivePulseInjector`, propagated through
  `inject_pulse_into_video`, `run_pulse_attack` and the live API.
- Multiplicative mode scales each channel's delta by
  `clip(source_intensity / 128.0, 0.4, 1.8)` before TPDF dithering/clipping, to
  approximate constant delta-I/I through shadows and highlights.
- Preserve additive defaults, feathered masks and display-only boost semantics.
- Compare additive vs. multiplicative on the 36 clean TP DFD fakes using bypass,
  full-baseline ROC-AUC collapse and PSNR. Freeze OOF models once, use the same
  seed/targets for both modes, and report paired successful counts and failures.
- Keep results/outputs distinct and reject resuming one mode's results as another.
- Verification: the pre-Variant-D baseline passed 146 tests with `PYTHONWARNINGS=error`;
  the suite at the Step 3.1 checkpoint passed 162 tests, including 47 UI tests, with
  `PYTHONWARNINGS=error` and zero failures, skips, or Python warnings.
  All 27 source/test Python files compile, `git diff --check`
  passes, and browser smoke checks confirm the Relative/additive control and API
  state with no console or network errors. The smoke server/log are cleaned up.
- The supplied Drive DFD cohort is staged under `data/step42/dfd_dataset`. The real
  36-target comparison is run by `make roadmap-evals`; it reuses the frozen Step 4.2
  folds and keeps additive and multiplicative outputs separate. Synthetic or mocked
  tests are not used as research measurements.

The completed comparison paired all 36 targets for every variant at amplitude `0.8`.
The clean baseline AUC is `0.6685483871`; full-cohort attacked AUCs are additive
versus multiplicative: A `0.6140` vs `0.6091`, B `0.6094` vs `0.6097`, C
`0.5901` vs `0.5925`, and D `0.6062` vs `0.6086`. Bypass rates are A `38.9%`
vs `33.3%`, B `38.9%` vs `38.9%`, C `36.1%` vs `33.3%`, and D `36.1%` vs
`30.6%`. Mean PSNR remains `54.349–54.360 dB` additive versus `54.354–54.363
dB` multiplicative. The result is exploratory and remains limited by five
identity components.

### 3.2 Multi-harmonic arterial waveform: Variant D

- Add `generate_variant_d`, reusing `_hrv_instantaneous_phase`.
- Waveform: `sin(phi) + 0.25 * sin(2*phi - 0.6)`, with slow respiratory amplitude
  modulation at 0.25 Hz and ±12%; normalize to the requested amplitude.
- Wire `variant_d` through `_generate_variant_waveforms`, `run_pulse_attack`,
  `LivePulseInjector`, UI controls, demo manifests and tests.
- Add unit/spectral checks for harmonic content, normalization and temporal behavior.

Implementation status: offline and causal live paths share the arterial carrier
definition. The offline path reuses the seeded HRV phase, adds
`0.25*sin(2*phi - 0.6)`, applies a seeded `0.25 Hz` respiratory envelope with
`±12%` depth, and normalizes each requested window to its amplitude. The live
path uses the same seeded carrier/envelope causally with a conservative bound,
so it does not peek at future frames. Variant D is selectable in Act 3 and is
accepted by the offline attack runner and presenter-pack manifest. The Step 4.2
real run measured D on the 36 original TP fakes: 36.1% bypass, full 122-clip
attacked AUC 0.6062 and PSNR 54.36 dB at amplitude 0.8. These results are separate
  from the published A-C table; the completed Step 3.3 grid supplies D's real
  compression-survival measurements separately.

Verification includes exact `0.25²` second-harmonic power and respiratory
sidebands without HRV, seeded HRV spectral bands, peak normalization, FFV1 pulse
recovery in both modulation modes, live harmonic recovery, and D API configuration.
The default offline runner adds D to legacy A–C
results; explicit per-variant seeds preserve waveform/dither pixels when a
resumed call processes D alone. At the Step 3.2 checkpoint, `make test` passed
162 tests (47 UI) with
`PYTHONWARNINGS=error` and zero failures, skips, or Python warnings. Native
HTTP smoke verifies `/`, `/api/health`, D configuration in both modulation modes,
and null unmeasured D metrics; the smoke server and temporary files are removed.

### 3.3 Compression-resilient pulse sweep

- `evaluate_attack_under_compression(attacked_ffv1_path,
  bitrates_kbps=(2000, 1000, 500), ...)` uses the real H.264 encoder and
  `_score_attacked_video_oof` with a supplied frozen clean detector fold.
- It sweeps amplitudes `{0.8, 1.2, 1.6, 2.2}` and reports amplitude vs. attack
  PSNR, FFV1-to-H.264 PSNR, measured bitrate, pulse survival, and detector
  bypass survival. Results include both per-point records and an aggregated
  `survival_curve`.
- Input can be an amplitude mapping, ordered paths, or an amplitude-labelled
  directory. Multi-amplitude single-path input is rejected. Temporary MP4s are
  cleaned by default; `keep_encoded=True` requires an explicit output directory.
- Programmatic use is preferred because the caller must supply the frozen fold
  model or detector bundle/video ID. The completed real run uses one fixed
  original-model true-positive DFD target per variant; it is not a 36-target
  aggregate.

Verification: focused synthetic tests cover the four-by-three grid, actual
bundled-FFmpeg H.264 output, yuv420p telemetry, mocked pulse/detector survival,
aggregate curves, validation, cleanup, and JSON-safe results. Step 3.3
implementation verification passed the 162-test suite (47 UI) in 214.070 seconds
with `PYTHONWARNINGS=error`
and zero failures, skips, or Python warnings. All 27 Python files compile and
`git diff --check` passes.
The supplied DFD sources and frozen folds were staged. The completed run evaluates
all four variants at amplitudes `{0.8, 1.2, 1.6, 2.2}` and bitrates `{2000, 1000,
500}` kbps: 48 valid points, zero skipped points, real `libx264` `yuv420p` output,
and measured bitrate/PSNR/pulse/detector telemetry. The compact audit is
`docs/results/roadmap_step31_step33.json`; raw curves remain under `cache/roadmap/`.

## Phase 4: Detector and counter-defense upgrades

Goal: increase disjoint identity clusters from 5 to at least 20 and evaluate
features that expose synthetic pulses. A larger cluster count does not guarantee
that a particular confidence interval excludes zero; report actual estimates.

### 4.1 Expand identity clusters with DFD + full FF++ c23

- Implemented parser/loader matching DFD by target and scene and FF++ by its
  target/source filename to the target's original video in the same corpus.
  Corpus-prefixed identities (`dfd_06`, `ffpp_003`) and video IDs are applied
  before matching and BFS component splitting.
- Detector, frozen-fold attack, corneal/window sweep and top-level benchmark
  runners accept an optional FF++ root. `make detector` and `make benchmark`
  expose it as `FFPP_DATASET=<path>`; UBFC remains separate. c40/raw copies are
  excluded when several FF++ compression levels are present. ROI directories
  separate FF++ methods without altering portable cache schemas or DFD paths.
  A requested corpus must contain its own matched real/fake cohort; c40-only
  downloads cannot silently pass as c23. Combined detector and window sweeps
  remove both pair members when either fails feature extraction.
- Bootstrap output now includes usable video count, identity-component count and
  corpus counts with the component-based metrics. Combined benchmarks enforce
  at least 20 usable components unless a caller explicitly lowers the diagnostic
  minimum. Saved attack provenance must match the frozen baseline; benchmark
  intermediates and Make result files stay separate from DFD-only runs.
- Synthetic tests verify parsing, exact corpus matching, ID namespaces, explicit
  c23-root validation, pair removal on feature-extraction failure, frozen-fold
  isolation and 1,000 valid Step 2/Step 3 bootstrap replicates from 20 synthetic components.
  The shared Drive has DFD/cache assets but not FF++; local G: is unmounted. The
  real run and CIs are pending a separate FF++ c23 dataset. Once available, use at
  least 20 usable components and report observed CIs rather than assuming they
  narrow or exclude zero.

All DFD-only roadmap evaluations are now complete. The real UBFC rerun, the
36-target modulation comparison and the 48-point compression grid are audited
under `docs/results/roadmap_step31_step33.json`; their detailed run record is
`docs/STEP_3_1_3_3_RUN.md`. The only remaining data-dependent roadmap item is
Step 4.1's combined DFD+FF++ c23 evaluation.
- Reproduce paired combined-cohort attacks and CIs with the same pair cap:
  `make attack FFPP_DATASET="<c23 root>" MAX_PAIRS=80 MAX_CLIPS=36`, then
  `make bootstrap FFPP_DATASET="<c23 root>" MAX_PAIRS=80`. Bootstrap rebuilds the
  frozen clean fold and recomputes the Step 2/Step 3 component intervals only; it skips
  corneal, H.264, window and UBFC sweeps.
- FF++ IDs are sequence IDs. Verifying person-level disjointness for repeated
  people across sequences additionally requires identity metadata.

### 4.2 Spoof-aware defenses

- Non-skin perimeter control trace alongside forehead/cheeks: quantify skin vs.
  hair/background pulse energy and matte boundary bleed.
- Hemoglobin-vector residual: measure whether RGB variation locks to the rigid
  `(0.3, 1.0, 0.3)` injection vector vs. physiological dispersion.
- Harmonic power ratio `P(2*f0) / P(f0)` features.
- Benchmark baseline 51 features vs. the spoof-aware detector on clean and
  attacked Variants A–D; export `fig6_defense_roc.png` through
  `forensics_benchmark.generate_benchmark_plots`.
- Introduce additional feature/cache artifacts separately; do not mutate the
  existing three Drive cache schemas or the published portable model silently.

Implementation status: `spoof_defense.py` extracts a non-skin perimeter control
trace to its own cache (`SPOOF_DEFENSE_CACHE_VERSION = 1`) and adds ten features:
skin/perimeter cardiac log-power ratio and coherence, hemoglobin-vector residual
per skin ROI plus the mean, and fundamental/second-harmonic log-power ratio per
ROI plus the mean. It aligns the extra features with the original Step 2 51-feature set.
`evaluate_spoof_aware_models` fits the 51-feature baseline and 61-feature
augmented detector on the same connected-identity folds; saved attacks are
scored only on their held-out identities, replacing scores only for corresponding
clean true-positive fakes. `run_spoof_aware_benchmark` verifies the frozen
baseline signature, reports clean and A-D ROC curves, and exports
`figures/fig6_defense_roc.png`. Missing/pruned attack files are recorded as
skips. The existing RGB/ROI/landmark cache versions and portable DFD model are
unchanged.

Eleven focused synthetic tests exercise the residual and harmonic features,
perimeter extraction/cache behavior and cleanup, aligned feature windows,
identity-disjoint A-D scoring, missing-artifact/provenance handling, `fig6`
export, and compact feature archives surviving FFV1 cleanup. Set
`DEFENSE_FEATURES=cache/spoof_defense/attack_features` on `make attack` to save
aligned 51+10 windows before temporary-video deletion. Each separate archive
records the original clean-fold signature, attack identity, source/model hashes,
feature ordering and extraction settings; the defense runner validates these
before accepting an archived attack. Resuming regenerates missing archives.
`compute_spoof_defense_bootstraps` adds paired 61-minus-51 AUC intervals from
1,000 whole-component draws over fixed OOF predictions, retaining clean scores
outside each variant's attacked subset. Tests check component sampling, paired
cohort validation and zero gain for identical predictions. Figure 6 explicitly
labels the 51-feature comparator as a refit on the same usable windows. The
report exporter in `scripts/finalize_spoof_defense.py` checks source hashes,
original fold membership, identity separation, matched controls and prediction
AUCs before writing compact JSONs under `docs/results/` and the report figure.
The full suite passes 175 tests in 784.451 seconds with `PYTHONWARNINGS=error`,
zero failures/skips and no Python warnings. All 30 source/test/script Python
files compile and `git diff --check` passes.

On 2026-12-09 the supplied public Drive was inventoried (3,432 DFD videos), and
the seeded `MAX_PAIRS=80` selection was staged under `data/step42/dfd_dataset`:
160 sources, 1.255 GiB, each byte-size checked against its existing ROI cache.
Original Drive caches remain untouched; local portable copies are at
`data/step42/cache/m2_roi_signals`. Rebuilding the frozen baseline reproduces
the published `0.6685483871` AUC on 122 usable clips (62 real, 60 fake), with
36 true-positive attack targets and five connected identity components.
The clean perimeter job completed for all 122 baseline clips and 348 windows
with no per-clip failures. All 144 A-D attacks completed (36 original targets
per variant), and every archived feature artifact passed validation. Pair matching
leaves 116 clean clips/335 windows and 35 targets per variant for both refitted
models; six unmatched clean clips and the corresponding attack target are
explicitly excluded. Clean AUC rises from 0.6837 to 0.6959, but attacked AUC
changes are mixed and every paired 95% interval includes zero. Targeted fake
acceptance rises under every variant. This completes the requested evaluation
with no demonstrated spoof-resistance gain under clean-only training.

Figure 6 is saved in `docs/figures/fig6_defense_roc.png` and embedded in REPORT
Section 6.8. Audited predictions/intervals and source/fold/artifact provenance
are tracked in `docs/results/step42_spoof_defense.json` and
`docs/results/step42_provenance.json`. The audit verifies all staged source
SHA-256 values, original fold membership, train/test identity isolation,
matched controls, equal window counts and AUCs recomputed from predictions.
Five identity components remain a limitation; Step 4.2 does not complete 4.1.

Reproduce locally with `make attack DRIVE_DATA=data/step42 MAX_PAIRS=80
MAX_CLIPS=36 KEEP_SAMPLE_VIDEOS=1 PURGE_ATTACKS=True
DEFENSE_FEATURES=cache/spoof_defense/attack_features
ATTACK_CACHE=cache/step42/attack_roi_signals
ATTACK_RESULTS=cache/step42/attack_results.json`, then
`make defense DRIVE_DATA=data/step42 MAX_PAIRS=80
ATTACK_RESULTS=cache/step42/attack_results.json
SPOOF_DEFENSE_RESULTS=cache/step42/spoof_defense_results.json`.
Full FFV1 retention remains available using `KEEP_SAMPLE_VIDEOS=36
PURGE_ATTACKS=False`. Use the same optional `FFPP_DATASET` for both commands;
FF++ c23 is still absent from the supplied Drive and Step 4.1 remains pending.
