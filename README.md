# CardioBreak

**CardioBreak: Red-Teaming Remote Photoplethysmography in Compressed Video Forensics**

A Risk-Ordered *Build $\rightarrow$ Break $\rightarrow$ Evaluate* framework grounded in Szeliski's *Computer Vision: Algorithms and Applications (2nd Edition)*.

---

## How the Project Works

CardioBreak investigates whether biological "heartbeat" signals hidden in facial video can reliably spot deepfakes—and how easily those detectors break:

1. **Extract Heartbeat (`rppg_core.py`):** Tracks facial landmarks on the forehead and cheeks, isolates skin pixels, filters subtle color fluctuations (`0.7–3.0 Hz` / `42–180 BPM`), and recovers heart rate using **Green**, **CHROM**, and **POS** pulse extraction.
2. **Detect Deepfakes (`deepfake_detector.py`):** Checks whether a face shares a genuine, spatially consistent pulse across 3 skin regions (`forehead`, `left_cheek`, `right_cheek`) using `51` features (`Welch coherence`, `PLV / cross-correlation`, and multi-band spectral ratios, entropy, and `PAPR`), evaluated with leak-free dual-identity connected-component cross-validation.
3. **Spoof the Detector (`pulse_attacker.py`):** Takes deepfakes caught by Step 2 and injects a fake heartbeat across a feathered skin mask (excluding eyes, eyebrows, and mouth) using 8-bit TPDF dithering and lossless `FFV1` (`.mkv`) output across four tiers (`Variant A` sine, `Variant B` HRV drift, `Variant C` per-patch jitter, `Variant D` arterial harmonic notch). Published A–C measurements use `amplitude = 0.8` with `Mean PSNR = 54.35 dB`; the Step 4.2 real-data run also measures D.
4. **Stress-Test Limits (`forensics_benchmark.py`):** Evaluates a corneal specular reflection feasibility study, an H.264 compression sweep (`4000 → 250 kbps`), a `10s` vs. `30s` window sweep, `1,000`-iteration subject/component bootstrap confidence intervals, and exports publication PNG figures.
5. **Live Demo & Visual Comparison (`webcam_demo.py`):** Interactive real-time viewer (`POS` / `CHROM` / `Green` BPM, spectral `SNR`, face outline, pulse wave sparkline) supporting live webcam input, video files, and folder playlists with clickable UI controls. Note: `webcam_demo.py` extracts **heart rate (`BPM`)**, whereas real-vs-fake classification is performed by `deepfake_detector.py`.
6. **Live Forensic Lab (`ui/`):** Browser console for pulse tracking, multi-ROI proxy detection, pulse injection, and compression stress, with prepared demo clips, local video uploads, benchmark charts, and session scorecards.

---

## Project Structure

```text
CardioBreak/
├── rppg_core.py            # Step 1: Green, CHROM, POS extractors, ROI masks & UBFC clip eval
├── deepfake_detector.py    # Step 2: Identity-disjoint DFD/FF++ coherence & spectral detector
├── pulse_attacker.py       # Step 3: Lossless FFV1 + TPDF synthetic pulse injector (Variants A/B/C/D)
├── forensics_benchmark.py  # Step 4: Corneal study, H.264/window sweeps, 1,000-iter CIs & plots
├── spoof_defense.py        # Step 4.2: Separate perimeter/RGB spoof features and A-D evaluation
├── webcam_demo.py          # Interactive webcam & video-playlist rPPG viewer
├── ui/                     # Local FastAPI + WebSocket Live Forensic Lab web console
├── Makefile                # Short presentation & workflow commands (`make help`)
├── requirements.txt        # Python dependencies
├── REPORT.md               # Complete experimental report, tables & Szeliski mapping
├── docs/
│   ├── figures/             # Published PNG figures embedded in REPORT.md
│   └── UPGRADE_ROADMAP.md   # Phase 1–4 implementation status and remaining research runs
├── demo_assets/             # Generated local presenter pack (`make prepare`, ignored by Git)
├── samples/                 # Small demo clips included in the repo (4 real/fake pairs + Variants A-D previews)
├── models/
│   ├── face_landmarker.task
│   └── dfd_detector.json    # Portable trained 51-feature DFD classifier
├── data/                   # Local dataset placeholders (optional; see "Datasets & Sources")
│   ├── ubfc_rppg/
│   ├── faceforensics_c23/
│   └── injected_samples/
└── tests/
    ├── __init__.py
    ├── test_rppg_core.py            # Core rPPG signals, portable caches & tracker lifecycle (52 tests)
    ├── test_deepfake_detector.py    # Detector, SVM calibration, portable weights & splits (29 tests)
    ├── test_pulse_attacker.py       # Modulation, TPDF, Variant D, H.264 sweep & paired OOF tests (20 tests)
    ├── test_forensics_benchmark.py  # Benchmark, multi-corpus evaluation & demo viewer tests (16 tests)
    ├── test_spoof_defense.py        # Counter-features, OOF A-D, fig6, paired CIs & archive cleanup/resume (11 tests)
    └── test_ui.py                   # Live Forensic Lab API, pipelines, WebSocket & H.264 (47 tests)
```

The web console's `PreviewWorker` in `ui/capture.py` owns capture handles, source transitions, locks, uploads, and MJPEG publishing. `ui/camera_pipeline.py` handles camera frame analysis and rendering; `ui/clip_pipeline.py` handles single clips, uploaded attacks, JPEG/H.264 stress, and prepared comparison pairs. Both operate on the worker's existing state, so source-generation checks and analysis buffers remain shared. Telemetry formatting, upload storage, and H.264 encoding retain their dedicated `telemetry.py`, `uploads.py`, and `compression.py` helpers. Run `make test-ui` for the `47` UI/API/pipeline tests with every Python warning treated as an error.

---

## Quick Start (Local — No Datasets Required)

> **Python Note:** The project's `.venv` uses `Python 3.12` for MediaPipe and the FastAPI/Uvicorn console. The `175` offline tests mock MediaPipe calls and require no datasets or camera. Codec tests use the real FFmpeg executable bundled with `imageio-ffmpeg`. `make test` treats both `ResourceWarning` and `FutureWarning` as errors. Current Starlette test clients use `httpx2`; requirements also retain `httpx` for older FastAPI/Starlette versions.

### 1. Set Up Environment
```powershell
# Option A: Using uv (recommended for Python 3.12 on Windows; `.venv` has no pip by default)
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# Option B: Standard venv / pip
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Locally (Included Samples, No Dataset Needed)

The repo ships a small `samples/` folder (about 39 MB) with four matched real/fake DFD pairs from different scenes plus four attacked preview clips (Variants A–D). See [`samples/README.md`](samples/README.md) for the file list and source attribution.

```powershell
# Local real-time Live Forensic Lab web console (http://localhost:8000)
# Upload a clip from samples/, use your webcam, or drag in any local video
make ui
# Optional CLI overrides (also useful for automated HTTP smoke checks):
make ui UI_ARGS="--no-browser --port 8001"
# or Windows: .venv\Scripts\python.exe -m ui  |  Linux/macOS: .venv/bin/python -m ui

# Classic OpenCV viewer with the included samples
make demo      # play samples/attacked/variant_a..d.mp4 with Next/Prev
make compare   # original fake vs. its Variant B attacked copy

# Or launch the viewer directly on any video or folder
python webcam_demo.py --video samples/attacked --method pos
python webcam_demo.py --method pos   # live webcam

# Run all offline tests (no datasets or camera required)
make test
# or Windows: .venv\Scripts\python.exe -W error::ResourceWarning -W error::FutureWarning -m unittest discover -s tests -v
```

`make ui`, `make webcam`, `make demo`, `make compare`, and `make test` work on a fresh clone with no dataset download.

Optional: if you have downloaded the datasets and prepared a `CardioBreak_Data` folder (see [Datasets & Sources](#datasets--sources)), you can build the full `demo_assets/` presentation pack:

```powershell
make prepare DRIVE_DATA="path/to/CardioBreak_Data"
# or: .venv\Scripts\python.exe -m ui.prepare_demo --drive "path/to/CardioBreak_Data"
```

`make prepare` copies up to two matched real/fake clip pairs plus available attacked variants into `demo_assets/clips/`, copies the published PNG charts into `demo_assets/figures/`, and writes asset paths and normalized M1–M4 metrics to `demo_assets/manifest.json`. It also copies available portable detector weights into `demo_assets/models/dfd_detector.json` and downloads the Face Landmarker model if missing. The generated pack stays out of Git; the report's five published charts are kept separately in `docs/figures/`.

The direct CLI also accepts `--max-pairs 3` to include more examples and `--no-download-model` to skip model preparation. Verify a prepared pack with:

```powershell
.venv\Scripts\python.exe -m ui.prepare_demo --check-only
```

Dataset-dependent Make targets check `DRIVE_DATA` first and print a setup tip if the folder is missing.

### Combined DFD + FaceForensics++ evaluation (Upgrade Step 4.1)

`make detector` and `make benchmark` read the DFD dataset from `DRIVE_DATA` (override it to point at your downloaded dataset bundle; see [Datasets & Sources](#datasets--sources)).
To include a separately downloaded FaceForensics++ c23 dataset, pass its root:

```powershell
make detector FFPP_DATASET="D:/datasets/faceforensics_c23"
make benchmark FFPP_DATASET="D:/datasets/faceforensics_c23"
```

The combined loader matches FF++ fakes only to their target's original FF++
video and DFD fakes only to their same-corpus, same-scene DFD real. Before
connected-component splitting, IDs are namespaced as `dfd_<id>` and
`ffpp_<id>`; UBFC remains reserved for heart-rate MAE validation. The benchmark
JSON records usable video count, identity-component count, corpus counts, and
1,000-iteration component-bootstrap intervals. Combined benchmarks require at
least 20 usable components by default; the Python API accepts an explicit
`min_identity_components` override for smaller diagnostics. FF++ c40/raw copies
in a mixed download tree are excluded. ROI caches are separated by corpus and
FF++ method while retaining the existing DFD cache location and schemas. A
requested corpus must contain its own same-corpus matched real/fake pairs.
Combined detector and window-sweep runs drop both pair members if either video
fails feature extraction, keeping real controls matched to the fake cohort.

Combined runs write `cache/detector_results_dfd_ffpp.json` and
`cache/benchmark_results_dfd_ffpp.json`, with intermediate benchmark files below
`cache/benchmark_dfd_ffpp/dfd_ffpp/<baseline signature>/`. To compute paired M3
intervals, first rerun attacks with the same corpora, `MAX_PAIRS`, and frozen
folds, for example `make attack FFPP_DATASET="<c23 root>" MAX_PAIRS=80 MAX_CLIPS=36`.
This writes `cache/attack_results_dfd_ffpp_additive.json`; the combined benchmark
uses it when present. Saved attacks from another detector baseline are rejected.
An absent attack file produces clean-detector intervals with M3 pending. The
lightweight `make bootstrap FFPP_DATASET="<c23 root>" MAX_PAIRS=80` target
rebuilds the clean fold and recomputes the 1,000-draw component bootstrap without
rerunning the corneal, H.264, window, or UBFC sweeps. `make attack` and
`make attack-compare` now use the same configurable `MAX_PAIRS` as benchmark.

The loader uses FF++ sequence IDs from filenames. Establishing disjoint people
across repeated sequences would additionally require person-identity metadata.
The evaluation dataset bundle used for this project was inventoried and contains
real DFD, UBFC, caches, figures and injected samples, but no FF++ c23 corpus.
Real combined-corpus measurements and revised CIs therefore remain pending an
approved FF++ c23 download.

### Spoof-aware counter-defense (Upgrade Step 4.2)

The optional `spoof_defense.py` path compares the identity-disjoint original
51-feature detector with a separate 61-feature detector. Its ten added window
features measure skin/perimeter cardiac power contrast and coherence, RGB
residual from the injection vector per skin ROI and its mean, and second-harmonic
power relative to the cardiac fundamental per ROI and its mean. The perimeter
RGB control trace is stored in its own version-1 cache under
`cache/spoof_defense/perimeter`; the original RGB, ROI, and landmark cache
schemas and `models/dfd_detector.json` are unchanged.

The control region is a geometric ring beside the upper face, excluding the
face oval and neck; it can contain hair/background, ears, or other skin under
pose changes. It is not a semantic segmentation guarantee. Both logistic
models train on clean clips only. The comparison refits the 51-feature model on
the exact same usable windows as the 61-feature model, retains the original
attack folds, and replaces only the attacked fake scores in each full-cohort ROC.
`paired_auc_gain_bootstrap` reports 61-minus-51 AUC differences with 95% intervals
from 1,000 paired connected-identity-component draws. Models remain fixed during
resampling. Use `DEFENSE_BOOTSTRAPS=<count>` on `make defense` to change the draw
count, or `n_boot` and `ci` in the Python API.

Generate and retain the attacked clips, then evaluate against the same frozen
baseline and pair limit:

```powershell
make attack MAX_PAIRS=80 MAX_CLIPS=36 KEEP_SAMPLE_VIDEOS=36 PURGE_ATTACKS=False
make defense MAX_PAIRS=80
```

For DFD + FF++ evaluation, set the same `FFPP_DATASET` on both commands. The
runner verifies attack provenance and evaluates clean out-of-fold videos plus
retained attacked true-positive fakes from Variants A–D. It reports missing or
pruned attack files as skipped samples, and writes
`cache/spoof_defense_results.json` and `figures/fig6_defense_roc.png`.

**Step 4.2 is complete with a negative defense result.** The real run on the
staged DFD cohort generated all 144 A-D attacks. Requiring usable matched
partners leaves 116 clean clips (58 real, 58 fake; 335 windows) and 35 attacked
targets per variant on the same five identity folds. Clean AUC rises from
`0.6837` to `0.6959`, but attacked AUC changes are mixed and every paired 95%
gain interval includes zero. Targeted fake acceptance increases for all four
variants. The features do not demonstrate better spoof resistance under this
clean-only training protocol.

See [REPORT Section 6.8](REPORT.md#68-spoof-aware-counter-defense-upgrade-step-42),
the [run record](docs/STEP_4_2_RUN.md), [Figure 6](docs/figures/fig6_defense_roc.png),
and the [audited results](docs/results/step42_spoof_defense.json). The separate
[provenance record](docs/results/step42_provenance.json) includes source and
feature hashes, fold identities, package versions and original 36-target attack
metrics. Cache schemas and the exported 51-feature presentation model are preserved.

### Live Forensic Lab Web Console (`ui/`)

The local web console (`make ui`) walks through all four research stages interactively in your browser:

- **Act 1 — Pulse:** Real-time `POS` / `CHROM` / `Green` heart-rate (`BPM`), rolling waveform, `42–180 BPM` FFT spectrum, and forehead/cheek ROI tracking across `6s`, `10s`, and `15s` windows.
- **Act 2 — Detect:** Select **Proxy · webcam** (default, `0.50` decision threshold) or **Trained DFD · 51 features** (`0.65` UI threshold) using the **Scoring engine** selector. Both show the active model and gate. Supports the **Simulate deepfake** toggle and prepared DFD real/fake clip inspection; trained mode recomputes scores from the current ROI window.
- **Act 3 — Break (Attack):** Real-time synthetic pulse injection (`Variant A` sine, `Variant B` HRV drift, `Variant C` per-patch jitter, `Variant D` arterial harmonic notch; `60–140 BPM` target slider; adjustable amplitude) over a feathered skin matte (`TPDF`-dithered). Select **Additive** (default) or brightness-scaled **Relative** modulation, with **Split**, **Delta $\times$25** heatmap, and **8$\times$** display-boost views plus live PSNR. The selected scoring engine evaluates both the original and injected sides, including prepared comparison clips in trained mode.
- **Act 4 — Stress & Benchmarks:** Compression presets (`4M` clean reference $\to$ `250k`) and window (`6s` / `10s` / `15s`) stress view alongside interactive `M1–M4` benchmark charts, saved PNG figure viewer, and live session scorecard (`Export JSON`). Select **Fast JPEG Sim** for camera or uploaded video, or **Real H.264 yuv420p** for an uploaded clip.

Click **Upload video** or drag a local `.mp4`, `.avi`, `.mkv`, or `.mov` file (up to `500 MB`) onto the stage. The uploaded clip stays selected as you move through Acts 1–4 and is processed by the local Python server. The default server binds to `127.0.0.1`.

**Browser camera** is the default: click **Start camera**, grant access, then choose a device from the camera selector and use **Mirror** as needed. Frames travel through the local `/ws/camera` WebSocket, which also works when Python runs in WSL2. If browser capture fails, choose the **OpenCV** fallback to capture a camera attached to the Python host; the host must have access to that device.

### Pulse Modulation & Paired Comparison

Offline injection and `LivePulseInjector` accept optional `modulation_mode="additive" | "multiplicative"`. Additive preserves the existing pulse delta. Multiplicative (the UI's **Relative** setting) multiplies each channel's delta by `clip(source_intensity / 128.0, 0.4, 1.8)` before TPDF dithering and clipping, approximating constant relative contrast between the gain clamps. Feathered skin masks and display-only boost remain in effect. `/api/attack-config` accepts the same optional field; changing modes resets analysis buffers and the session scorecard, and restart restores additive mode. Session JSON records the selected mode. The selector applies to live and uploaded injection; prepared attacked clips keep their saved modulation.

```powershell
# Quick multiplicative attack; requires DFD clips and their clean ROI caches:
make attack MODULATION=multiplicative MAX_CLIPS=2 AMPLITUDE=0.8

# Paired comparison on up to 36 clean true-positive DFD fakes, Variants A/B/C/D:
make attack-compare COMPARE_CLIPS=36 AMPLITUDE=0.8
```

`make attack` retains `cache/attack_results.json` for additive runs and uses `cache/attack_results_multiplicative.json` for multiplicative runs, with separate output and ROI-cache directories. Resume checks mode, amplitude, and clean AUC; legacy results without a mode field are treated as additive. `benchmark_modulation_modes` fits the clean identity-disjoint detector folds once and uses identical targets and waveform/dither seeds in both modes. It compares bypass rate, full-baseline ROC-AUC/drop, and PSNR on clips successfully scored in both modes, retaining all other clean scores for AUC. Results include paired counts and per-mode failures in `cache/modulation_comparison.json`, with separate `_additive.json` and `_multiplicative.json` files. Temporary FFV1 videos are purged by default.

The real additive-vs-multiplicative 36-target comparison is complete using the
staged DFD cohort and frozen Step 4.2 folds. The auditable comparison is in
`cache/roadmap/modulation_comparison.json`; it records paired target counts,
bypass, full-baseline AUC collapse, PSNR and mode-specific failures. The runner
does not use synthetic or mocked metrics as research results. Multiplicative
bypass is `33.3%`, `38.9%`, `33.3%`, and `30.6%` for A-D, versus additive
`38.9%`, `38.9%`, `36.1%`, and `36.1%`, respectively.

### Compression-Resilient Pulse Sweep (Upgrade Step 3.3)

`evaluate_attack_under_compression` accepts an amplitude-to-FFV1 mapping, an
ordered path list, or a directory containing `amplitude_0p8.mkv`,
`amplitude_1p2.mkv`, `amplitude_1p6.mkv`, and `amplitude_2p2.mkv`. For every
amplitude it calls the real `reencode_h264_bitrate` encoder at `2000`, `1000`,
and `500 kbps`, then scores the encoded clip with the same frozen,
identity-disjoint OOF detector fold used for the clean source.

Each result records target/measured file bitrate, encoded size and duration,
FFV1-to-H.264 PSNR, attack PSNR, detector probability and bypass survival. If
the attack record includes `target_bpm` (or `bpm`), the sweep also extracts
compressed ROI traces and records recovered BPM, pulse error, and
`pulse_survives`. Temporary MP4s are removed by default; `keep_encoded=True`
requires an explicit `output_dir`.

The function requires a `fold_model` or a `detector_bundle` plus matching
`video_id`; this prevents a compression result from being treated as an
independent detector evaluation. Synthetic verification covers the full
four-amplitude × three-bitrate grid, real bundled-FFmpeg encoding, telemetry,
survival aggregation, validation, and cleanup. The real DFD runner writes
`cache/roadmap/compression_sweep.json`: it evaluates all four variants across
the four amplitudes and three bitrates, using one fixed original-model
true-positive target per variant and recording that scope explicitly.
The completed grid has 48 valid points and zero skipped points. Pulse recovery
survived 12/12 A points, 12/12 B points, 10/12 C points, and 11/12 D points;
detector bypass survived 0/12 for A, B and D, and 2/12 for C. Full per-point
telemetry and provenance are in `cache/roadmap/compression_sweep.json`, with a
compact validated export at `docs/results/roadmap_step31_step33.json`.
See [`docs/STEP_3_1_3_3_RUN.md`](docs/STEP_3_1_3_3_RUN.md) for the complete
methodology and reproduction commands.

### Variant D: Arterial Harmonic Pulse (Upgrade Step 3.2)

`generate_variant_d` reuses the seeded HRV phase generator and synthesizes
`(sin(phi) + 0.25*sin(2*phi - 0.6)) * (1 + 0.12*sin(2*pi*0.25*t + respiratory_phase))`.
The offline waveform is normalized so its largest absolute sample equals the
requested amplitude. `LivePulseInjector` shares the carrier/envelope helper but
uses a conservative amplitude bound: it cannot inspect future frames for
whole-window peak normalization. Live HRV retains its existing causal integrator,
so offline and live signals share the waveform definition, not sample-for-sample values.

Select **D** in Act 3 for live or uploaded injection, or pass
`variant="variant_d"` to `inject_pulse_into_video`. `run_pulse_attack` and
`make attack` now include A–D by default; `python -m ui.prepare_demo --variant d`
can prefer prepared D clips. Both additive and multiplicative modes are supported.
When resuming an A–C result, the runner adds D without rerunning completed tiers,
preserving its original per-variant waveform/dither seed even when D runs alone.

Tests verify the second-harmonic power ratio (`0.25²`), 0.25 Hz respiratory
sidebands, HRV reproducibility, amplitude normalization, pulse recovery after real
FFV1 encoding, live harmonic recovery, and resumed-run pixel parity. D's UI
benchmark row uses its prepared manifest. The separate Step 4.2 run measured D
on all 36 original true-positive DFD fakes: `36.1%` bypass, full-cohort AUC
`0.6062`, and mean PSNR `54.36 dB` at amplitude `0.8`. The published A–C chart
and historical metrics remain unchanged; the defense comparison refits both
models on its smaller matched cohort, as documented in the run record.

### Verify H.264 Compression in Act 4

1. Upload a local video, open **Act 4 → Live Stress**, and select **Codec → Real H.264 yuv420p**.
2. Choose **2M**, **1M**, **500k**, or **250k**. FFmpeg encodes the clip in a background thread with `libx264`, `preset="ultrafast"`, TV-range `yuv420p`, and no audio. The console displays encoding status, then starts both sides at matching frame indexes. **4M** is the unchanged clean reference and skips encoding.
3. Compare pulse, detector, and PSNR readings. Codec status shows the target rate and measured average file bitrate; the session JSON also includes `codec`, `pixel_format`, `encode_status`, `encoded_size_bytes`, and `encoded_duration_sec`. Average file bitrate includes MP4 overhead and can differ from the target, especially on short clips.

H.264 encodes the uploaded video as supplied. Upload an already attacked clip to check whether an injected pulse survives compression. The **Injected** input control is disabled while H.264 is selected. **Fast JPEG Sim** keeps spatial downscaling and JPEG quantization for live injection and the existing `24 FPS` camera path.

Changing codec or H.264 bitrate restarts aligned playback and clears current readings; switching codec also clears the session scorecard to keep codec measurements separate. Changing only the analysis window reuses the encoded file. Source changes, upload replacement or removal, restart, and shutdown cancel pending work and clean up temporary MP4s after releasing playback handles. An encode failure displays an error; select **Fast JPEG Sim** to continue.

The existing `/api/stress-config` route accepts optional `codec: "jpeg" | "h264"` alongside `preset`, `input_mode`, and `window_sec`. H.264 requires an active uploaded Act 4 source and raw input. Run `make test-h264` for the focused codec, playback, cancellation, cleanup, and telemetry checks.

### Portable DFD Model & Scoring Modes

The included `models/dfd_detector.json` stores the ordered 51 feature names, `StandardScaler` means/scales, and binary `LogisticRegression` coefficients/intercept. It was fitted from `122` usable DFD clips (`348` windows); identity-disjoint cross-validation on those v2 ROI caches reproduces the published `0.668548` ROC-AUC. The exported presentation model is fitted on all selected windows, so its scores on those same clips are training-set scores, while the report's research metrics remain out-of-fold results.

Trained mode uses `extract_video_window_features` and the exported fake probability directly. Proxy mode keeps its webcam calibration and score smoothing. Changing engines clears detector buffers and the session scorecard. The `0.65` trained UI probability threshold is a presentation setting; the offline benchmark votes at `0.50` and separately requires ROC-AUC `>= 0.65`.

The console loads the pack's `models/dfd_detector.json` first, then the project model. Override the project location with `CARDIOBREAK_DETECTOR_WEIGHTS`. A missing or invalid model disables trained selection; existing proxy and camera workflows remain available. `/api/detector-config` accepts optional `scoring_mode: "proxy" | "trained_dfd"` alongside `simulate_deepfake`.

To copy another exported model or rebuild it from cached DFD traces:

```powershell
.venv\Scripts\python.exe -m ui.prepare_demo --drive "path/to/CardioBreak_Data" --detector-weights "models/dfd_detector.json"
.venv\Scripts\python.exe -m ui.prepare_demo --drive "path/to/CardioBreak_Data" --export-detector
# Optional cache override: --roi-cache "path/to/m2_roi_signals"
```

`--export-detector` performs identity-disjoint validation before the final fit and uses only matching v2 DFD caches. It skips legacy v1 caches and UBFC traces without rewriting them. Saved M2 metrics alone do not contain trained coefficients; rebuilding requires ROI traces. `--no-copy` validates an existing model without copying it and cannot be combined with `--export-detector`.

### SVM Probability Calibration

Offline RBF and linear SVM training uses `StandardScaler` followed by `CalibratedClassifierCV(estimator=SVC(...), cv=3, method="sigmoid", ensemble=False)`. This replaces the deprecated `SVC(probability=True)` option on scikit-learn `1.9+`. The existing SVM model aliases remain supported. Older calibrator signatures select the supported `estimator`/`base_estimator` keyword; signatures without `ensemble` use their supported default.

The calibration fold count is chosen from each identity-disjoint training fold: three when each class has at least three windows, or two when the minority count is two. With only one minority-class window, the fold uses the existing balanced logistic model (`C=0.2`), because held-out SVM calibration cannot fit that sample. Results include `fold_classifiers` with the actual classifier, calibration method/fold count, and any fallback reason. Held-out evaluation identities are excluded from fitting and calibration.

Fresh SVM runs can produce different probabilities and metrics from the former libsvm calibration. The published logistic-regression results and the exported DFD JSON model retain their existing values. The test suite checks calibrated probabilities, small splits, repeatability, and the older-signature fallback with `FutureWarning` treated as an error. Use `PYTHONWARNINGS=error` with `make test` to treat every Python warning as an error.

### Interactive Viewer Controls (`webcam_demo.py`)
Inside the viewer window, you can use either mouse clicks or keyboard shortcuts:
- **`< Prev` / `Next >`** (`p` / `n`, `Backspace` / `Space`): Switch between videos in a folder or playlist.
- **`Mode: POS` / `CHROM` / `Green`** (`m`): Cycle pulse extraction algorithms live (Green is the raw green-channel baseline).
- **`Open`** (`o`): Open a file dialog to pick any local video clip.
- **Quit** (`q`, `ESC`, or window `[X]` button): Exit cleanly.

---

## Datasets & Sources

Datasets are **not** included in this repository (only the small `samples/` clips are). You do not need any dataset to run the web console, the viewer, the included samples, or the offline tests. Download the original data from their official sources only if you want to re-extract features or rerun experiments.

| Dataset | Used for | Official source |
|---|---|---|
| **Google DeepFakeDetection (DFD)**, part of FaceForensics++ | Step 2 detector training/evaluation, Step 3/4 attacks and stress tests | <https://github.com/ondyari/FaceForensics> (follow the dataset request form linked in `dataset/README.md`) |
| **FaceForensics++ c23** (optional) | Combined-corpus evaluation and CIs | <https://github.com/ondyari/FaceForensics> (same request form) |
| **UBFC-rPPG** | Step 1 heart-rate MAE validation only | <https://sites.google.com/view/ybenezeth/ubfcrppg> |

Please cite the original dataset papers and follow each dataset's terms of use.

### Expected local layout

Point `DRIVE_DATA` at a folder with this layout (the old project scripts use `data/step42` locally):

```text
<DRIVE_DATA>/
├── dfd_dataset/
│   ├── DFD_original sequences/
│   │   └── 06__kitchen_still.mp4
│   └── DFD_manipulated_sequences/
│       └── 06_15__kitchen_still__QRCD27P8.mp4
├── ubfc_rppg/
│   └── 6-gt/
│       ├── vid.avi
│       └── gtdump.xmp          # or gtdump.txt / ground_truth.txt
├── injected_samples/           # optional lossless FFV1 attack outputs (large)
└── cache/                      # optional pre-extracted RGB/ROI traces and result JSONs
```

`data/ubfc_rppg/README.md`, `data/faceforensics_c23/README.md`, and `data/injected_samples/README.md` document the supported folder layouts. The 122-clip DFD cohort in the published results comes from a quality-gated subset of the supplied DFD pairs; with only the raw official download, rerunning the full pipeline will regenerate caches and may produce a different sample count unless the same clips are filtered.

### Running pipeline commands on local data

```powershell
# Point Make targets at your downloaded / staged dataset folder
make detector DRIVE_DATA="D:/datasets/CardioBreak_Data"
make benchmark DRIVE_DATA="D:/datasets/CardioBreak_Data"

# Single UBFC clip evaluation
make rppg-clip CLIP=6-gt DRIVE_DATA="D:/datasets/CardioBreak_Data"
```

Precomputed caches and JSON result files were local working artifacts and are not tracked in Git; the audited published results and figures live in `REPORT.md`, `docs/figures/`, and `docs/results/`, and the portable 51-feature model is tracked at `models/dfd_detector.json`.

### Single-Clip UBFC Evaluation

```powershell
make rppg-clip CLIP=6-gt DRIVE_DATA="data/step42"
```

The command checks the local cache's video/model size and timestamp fingerprints first, then searches `$(DRIVE_DATA)/cache/rgb_signals` by video byte size. This reuses complete v3 RGB/motion caches created on Colab despite different paths and timestamps. A portable cache hit reads the source file's metadata and ground truth without decoding the AVI or loading/downloading the Face Landmarker model. Portable entries are read without rewriting them. Corrupt entries, incompatible versions, and ambiguous duplicate video sizes are skipped.

On a cache miss, `extract_video_rgb_signals` scans the AVI and closes/recreates its MediaPipe landmarker every `500` frames to bound the native tracker's lifetime. The EMA coordinates, motion history, and timestamps continue across resets. Cleanup closes the active tracker after initialization, refresh, or detection errors and releases the video capture even if tracker shutdown raises an error. Fresh results use the existing local `cache/rgb_signals/` v3 schema.

Both `get_video_rgb_signals` and `evaluate_ubfc_clip` accept optional `rgb_cache_dir: str | Path | None = None`:

```python
from rppg_core import evaluate_ubfc_clip

metrics = evaluate_ubfc_clip(
    "data/step42/ubfc_rppg/6-gt/vid.avi",
    "models/face_landmarker.task",
    "data/step42/ubfc_rppg/6-gt/gtdump.xmp",
    rgb_cache_dir="data/step42/cache/rgb_signals",
)
```

Direct calls to `extract_video_rgb_signals` can set keyword-only `landmarker_reset_interval` to another positive frame count, or `None` to disable resets for fresh-extraction comparisons. Cache versions stay `3` (RGB), `2` (detector ROI), and `1` (landmarks). UBFC remains a heart-rate evaluation dataset.

The original roadmap's `6-gt` recording was rerun from the staged
`data/step42` copy using the portable RGB cache. It produced 13 windows:
Green MAE `8.043 BPM`, CHROM `3.680 BPM`, and POS `3.559 BPM`. The source
fingerprints and complete result are in `cache/roadmap/ubfc_6_gt_result.json`;
UBFC is not mixed into DFD classification.

---

## Run Full Dataset Pipelines in Google Colab

For large-scale uncached runs on cloud CPUs/GPUs, upload the downloaded dataset bundle to Colab (or mount your own Drive) and point the paths at it:

```python
import sys
sys.path.insert(0, "/content/CardioBreak")

DATA_ROOT = "/content/CardioBreak_Data"  # your downloaded DFD + UBFC bundle

from deepfake_detector import run_deepfake_detector
from pulse_attacker import run_pulse_attack
from forensics_benchmark import run_forensics_benchmark

# Example: run the benchmark and write updated PNG plots
summary = run_forensics_benchmark(
    dataset_root=f"{DATA_ROOT}/dfd_dataset",
    ubfc_root=f"{DATA_ROOT}/ubfc_rppg",
    model_path="/content/CardioBreak/models/face_landmarker.task",
    ubfc_rgb_cache_dir=f"{DATA_ROOT}/cache/rgb_signals",
    roi_cache_dir=f"{DATA_ROOT}/cache/m2_roi_signals",
    detector_results_path=f"{DATA_ROOT}/cache/m2_results.json",
    attack_results_path=f"{DATA_ROOT}/cache/m3_results.json",
    benchmark_cache_dir=f"{DATA_ROOT}/cache/m4",
    results_path=f"{DATA_ROOT}/cache/m4_results.json",
    figures_dir=f"{DATA_ROOT}/figures",
)
```

---

## Makefile Command Reference

Run `make help` anytime to see every shortcut defined in [Makefile](Makefile):

| Command | Description | Default / Options |
|---|---|---|
| `make help` | Show available commands in terminal | Default goal |
| `make prepare` | Prepare clip pairs, PNG figures, metrics manifest & available DFD JSON weights | `DRIVE_DATA="path/to/CardioBreak_Data"` (optional; see Datasets & Sources) |
| `make ui` | Launch local real-time laptop-camera web UI (`http://localhost:8000`) | Browser `getUserMedia` + WebSocket; `UI_ARGS="--no-browser --port 8001"` overrides CLI options |
| `make webcam` | Live webcam BPM monitor | `METHOD=pos` (`chrom`, `green`), `WINDOW=10` |
| `make demo` | Play the included attacked sample clips (Variants A-D) | `samples/attacked`; no dataset needed |
| `make compare` | Side-by-side playlist: unmodified fake vs. its Variant B attacked copy | `samples/fake/01_kitchen_still_fake.mp4` vs. `samples/attacked/variant_b.mp4` |
| `make results` | Print saved Step 1–4 summary metrics in terminal | Reads `$(DRIVE_DATA)/cache/*.json` |
| `make figures` | Open the saved PNG charts folder | Opens `docs/figures` |
| `make ubfc` | Run 8-subject UBFC evaluation with 95% CIs | Reuses `rgb_signals` cache |
| `make rppg-clip` | Evaluate one UBFC recording using RGB caches first; refresh tracker on extraction | `CLIP=6-gt`, `$(DRIVE_DATA)/cache/rgb_signals` |
| `make stage-roadmap-data` | Legacy helper that stages the original UBFC `6-gt` recording (uses the old Drive helper `gdown`) | Writes local `data/step42` and `cache/roadmap/data_availability.json` |
| `make ubfc-original` | Rerun the original UBFC `6-gt` recording from staged data | Heart-rate MAE only; writes `cache/roadmap/ubfc_6_gt_result.json` |
| `make detector` | Run 5-fold identity-disjoint deepfake detector | `MAX_PAIRS=80`, reuses `m2_roi_signals` |
| `make attack` | Run adversarial pulse injection bypass test | `MAX_CLIPS=2`, `MODULATION=additive` or `multiplicative`, `AMPLITUDE=0.8` |
| `make attack-compare` | Compare both modulation modes with one frozen OOF baseline | `COMPARE_CLIPS=36`, `AMPLITUDE=0.8`, `MAX_PAIRS=80`; reports paired counts |
| `make roadmap-evals` | Run the staged real DFD modulation comparison and H.264 survival grid | 36 TP targets for Step 3.1; four amplitudes × three bitrates per A-D variant for Step 3.3 |
| `make benchmark` | Run corneal, bitrate, window sweeps & plot generation | Saves locally under `cache/` & `figures/` |
| `evaluate_attack_under_compression(...)` | Sweep supplied FFV1 attacks through 2M/1M/500k H.264 and report pulse/detector survival | Requires amplitude-labelled inputs and a frozen fold model |
| `make bootstrap` | Recompute 1,000 M2/M3 component CIs without full stress sweeps | Optional `FFPP_DATASET`, `MAX_PAIRS=80` |
| `make defense` | Compare M2-51 vs. spoof-aware detector on clean and A-D attacks | Retain attack videos or save features with `DEFENSE_FEATURES=cache/spoof_defense/attack_features`; same `MAX_PAIRS`/corpora |
| `make test` | Run all `175` offline tests (`ResourceWarning` / `FutureWarning` = error) | No datasets needed |
| `make test-ui` | Run all `47` UI/API/pipeline tests (all Python warnings = error) | Covers modulation, Variant D recovery, source-switch races, WebSocket/MJPEG streams, trained scoring, H.264 and cleanup |
| `make test-fast` | Run `16` benchmark & live demo UI tests | Quick check |
| `make test-h264` | Run `6` focused real H.264, playback, cleanup & cancellation checks | Uses bundled FFmpeg; no datasets needed |
| `make clean` | Clean local `__pycache__`, `cache/`, local test `.mkv`s | Never touches downloaded datasets |

Step 4.2 can save compact aligned feature archives before each temporary FFV1
attack video is removed, keeping storage bounded to one source clip's A–D
outputs plus the requested samples:

```powershell
make attack MAX_PAIRS=80 MAX_CLIPS=36 KEEP_SAMPLE_VIDEOS=3 PURGE_ATTACKS=True DEFENSE_FEATURES=cache/spoof_defense/attack_features
make defense MAX_PAIRS=80
```

Each archive binds the original video ID/variant and content hash to the frozen
baseline signature, Face Landmarker model hash, extraction settings, and ordered
51+10 feature columns. `make defense` validates those fields before scoring.
Missing archives trigger regeneration when resuming an attack with
`DEFENSE_FEATURES` enabled. Python callers can set `defense_features_dir` on
`run_pulse_attack`. To retain every lossless video instead, use
`KEEP_SAMPLE_VIDEOS=36 PURGE_ATTACKS=False`.

**Direct Python examples (without `make`):**
```powershell
python webcam_demo.py --video samples/attacked --method pos --loop
python webcam_demo.py --video "path/to/video_or_folder" --method pos --loop
python webcam_demo.py --video clip1.mp4 clip2.mkv
python -W error::ResourceWarning -W error::FutureWarning -m unittest discover -s tests -v
```

---

## Headline Experimental Results

| Step | Experiment | Key Result (95% Bootstrapped CI) | Gate / Finding |
|---|---|---|---|
| **Step 1** (`rppg_core`) | UBFC-rPPG `DATASET_1` (`n=8`, `15s`) | **POS `2.73 BPM`** `[1.65, 3.94]`, **CHROM `3.06`** `[1.90, 4.30]`, Green `5.40` `[3.19, 7.59]` | **PASS** (`MAE <= 5.0`, beats Green) |
| **Step 2** (`deepfake_detector`) | Matched DFD 5-Fold Identity-Disjoint (`n=122`) | Video ROC-AUC **`0.6685`** `[0.5671, 0.7677]`, Acc `0.6230` `[0.5556, 0.6991]` | **PASS** (`AUC >= 0.65` after PSD/entropy pivot) |
| **Step 3** (`pulse_attacker`) | Lossless `FFV1` Sub-LSB Attack (`n=36` TP fakes, `amp=0.8`) | Var A: `36.1%` (`0.6129`), **Var B: `38.9%`** (`0.5976`), **Var C: `36.1%` (`0.5871`)** @ `54.35 dB` | Detector collapses below `0.65` gate |
| **Step 4A** (`forensics_benchmark`) | Corneal Specular Study (`n=20` matched DFD clips) | Median iris `17.6 px`, `IoU AUC = 0.5078`, `NCC AUC = 0.4375` | **Negative result** (compression/resolution limits) |
| **Step 4B** (`forensics_benchmark`) | H.264 Bitrate Sweep (`n=24`, `4000 -> 250 kbps`) | `ROC-AUC = 0.5694–0.6111`, `FPR = 0.417–0.667` | Double compression + `yuv420p` degrades rPPG |
| **Step 4C** (`forensics_benchmark`) | Window Sweep (`10s` vs `30s`) | DFD (`n=25`): `10s AUC=0.6026` vs `30s AUC=0.4615`; UBFC (`n=8`): `10s->30s` improves MAE | Task-dependent resolution vs stationarity trade-off |

See [REPORT.md](REPORT.md) for per-subject UBFC metrics, ablation progression, bootstrap tables, and theoretical mapping.
