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
| 2.1 UBFC cache/lifecycle hardening | Complete; original UBFC recording rerun pending data |
| 2.2 SVM warning cleanup | Complete, including Starlette test-client warning cleanup |
| 2.3 Camera/clip pipeline extraction | Complete; standalone detection badge remains optional |
| 3.1 Multiplicative modulation | Implementation verified; real 36-clip benchmark pending data (Step 3.1.2 not complete) |
| 3.2 Multi-harmonic Variant D | Implemented; 153 total / 47 UI tests including spectral, codec, live and resume checks; DFD research run pending data |
| 3.3 Attack compression-survival sweep | Planned |
| 4.1 Expanded identity clusters | Planned; requires additional corpus data |
| 4.2 Spoof-aware defenses | Planned |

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
  and a 2,001-frame native tracker-lifecycle smoke passed. The original failing
  UBFC recording still needs a rerun when data is mounted.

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

### 3.1 Beer–Lambert contrast-normalized modulation (implemented; research run pending)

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
  the current suite passes 153 tests, including 47 UI tests, with
  `PYTHONWARNINGS=error` and zero failures, skips, or Python warnings.
  All 27 source/test Python files compile, `git diff --check`
  passes, and browser smoke checks confirm the Relative/additive control and API
  state with no console or network errors. The smoke server/log are cleaned up.
- Real clips are absent in the current workspace and the G: Drive is unmounted.
  Run `make attack-compare` when the data becomes available; never populate new
  research metrics from the synthetic or mocked tests.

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
accepted by the offline attack runner and presenter-pack manifest. No D bypass,
AUC, or PSNR research result is claimed until real clips are run.

Verification includes exact `0.25²` second-harmonic power and respiratory
sidebands without HRV, seeded HRV spectral bands, peak normalization, FFV1 pulse
recovery in both modulation modes, live harmonic recovery, and D API configuration.
The default offline runner adds D to legacy A–C
results; explicit per-variant seeds preserve waveform/dither pixels when a
resumed call processes D alone. `make test` passes 153 tests (47 UI) with
`PYTHONWARNINGS=error` and zero failures, skips, or Python warnings. Native
HTTP smoke verifies `/`, `/api/health`, D configuration in both modulation modes,
and null unmeasured D metrics; the smoke server and temporary files are removed.

### 3.3 Compression-resilient pulse sweep

- Add `evaluate_attack_under_compression(attacked_ffv1_path,
  bitrates_kbps=(2000, 1000, 500), ...)` using the real H.264 encoder and
  `_score_attacked_video_oof` with frozen clean detector folds.
- Sweep amplitudes `{0.8, 1.2, 1.6, 2.2}` and report amplitude vs. PSNR vs.
  pulse/detector survival, closing the attack ↔ compression benchmark loop.

## Phase 4: Detector and counter-defense upgrades

Goal: increase disjoint identity clusters from 5 to at least 20 and evaluate
features that expose synthetic pulses. A larger cluster count does not guarantee
that a particular confidence interval excludes zero; report actual estimates.

### 4.1 Expand identity clusters with DFD + full FF++ c23

- Add a multi-corpus loader matching every fake strictly to its same-corpus real
  source. Prefix identities (`dfd_06`, `ffpp_003`) before BFS component splitting.
- Maintain UBFC separation and `split_by_connected_identities` for all evaluations.
- Rerun 1,000-iteration component bootstrapping through
  `compute_saved_milestone_bootstraps` and update REPORT with actual CIs/counts.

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
