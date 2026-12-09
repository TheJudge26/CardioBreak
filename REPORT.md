# CardioBreak: Technical Report

**Red-Teaming Remote Photoplethysmography in Compressed Video Forensics**

A Risk-Ordered *Build $\rightarrow$ Break $\rightarrow$ Evaluate* Forensic Study

---

## 1. Executive Summary & Thesis

Biological deepfake detectors such as FakeCatcher rely on cross-region photoplethysmographic (rPPG) pulse coherence across facial skin patches to distinguish real camera recordings from manipulated videos. **CardioBreak** tests two structural vulnerabilities of pulse-only forensic detectors using strictly leakage-free, source-matched experimental controls:

1. **Build (M1 & M2):** Validate Green, CHROM, and POS heart-rate extraction against pulse-oximeter ground truth on UBFC-rPPG, then build a matched-source compressed video detector using dual-identity connected-component grouping.
2. **Break (M3):** Construct a lossless (`FFV1 rgb24`), 8-bit TPDF-dithered synthetic pulse injector with four escalating attacker tiers (`Variant A` rigid sine, `Variant B` HRV-modulated drift, `Variant C` per-patch phase/amplitude jitter, `Variant D` arterial harmonic notch) to measure ROC-AUC collapse without compression artifacts.
3. **Evaluate (M4):** Stress-test detector sensitivity across H.264 bitrates (`4000 → 250 kbps`) and window durations (`10s` vs. `30s`), quantify finite-sample uncertainty via `1,000`-iteration subject/component bootstrapping, and run a time-boxed corneal specular reflection feasibility study.

**Core Finding:** A coherent multi-ROI + spectral pivot detector (`ROC-AUC = 0.6685`) is simultaneously **fragile to adversarial spoofing** (sub-LSB lossless pulse injection at `amplitude = 0.8`, `Mean PSNR = 54.35 dB` drops AUC to `0.5871–0.6129` and bypasses `36.1%–38.9%` of true-positive fakes) and **degraded by H.264 recompression** (`ROC-AUC = 0.5694–0.6111`, false-positive rate `41.7%–66.7%`). Meanwhile, geometric eye cues (corneal specular reflection symmetry) fail on compressed video (`IoU AUC = 0.5078`, `NCC AUC = 0.4375`) due to `~17.6 px` iris resolution and compression smear.

---

## 2. Theoretical Grounding (Szeliski 2nd Ed. & Domain Literature)

| Source / Chapter | Concepts | Role in CardioBreak |
|---|---|---|
| **Szeliski Ch. 2 (Image Formation)** | Diffuse vs. specular reflectance, RGB color channels, temporal sampling rate | Separates subsurface diffuse blood-volume absorption (`rppg_core.py`) from surface corneal specular glints (`forensics_benchmark.py`); calibrates exact `CAP_PROP_FPS` sampling. |
| **Szeliski Ch. 3 (Image Processing)** | Linear detrending, Butterworth bandpass filtering, FFT spectral peaks, Gaussian feathering, thresholding | Temporal `detrend` + 4th-order zero-phase `butter(..., output='sos')` / `sosfiltfilt` (`0.7–3.0 Hz`), `rfft` BPM estimation, Gaussian skin matte feathering, and corneal glint segmentation. |
| **Szeliski Ch. 7 & Ch. 9 (Features & Motion)** | Region tracking across frames, crop alignment | Temporal EMA landmark smoothing (`smoothing_factor=0.7`) across forehead and cheeks; left/right corneal crop registration and horizontal reflection alignment. |
| **Szeliski Ch. 10 (Computational Photography)** | Alpha matte compositing, chrominance blending | Feathered facial skin alpha matte $\alpha(x,y,t) \in [0,1]$ excluding eyes, eyebrows, and mouth contours (`build_feathered_skin_alpha_maps`) with hemoglobin-weighted RGB modulation + TPDF dithering. |
| **Domain Papers [2]–[8]** | Green [2], CHROM [3], POS [4], cross-patch Welch coherence [5], corneal highlights [6], FF++/DFD [7], UBFC-rPPG [8] | Motion-orthogonal pulse projection, spectral coherence + PSD/entropy/PAPR forensics, and adversarial/corneal evaluation. Pre-trained MediaPipe Face Landmarker (`478` landmarks) is used strictly as an off-the-shelf preprocessing localizer. |

---

## 3. Milestone 1: rPPG Core & UBFC-rPPG Validation ([rppg_core.py](rppg_core.py))

RGB traces are extracted from forehead, left cheek, and right cheek skin ROIs after landmark EMA smoothing and short-gap interpolation (`max_gap=5`), followed by linear detrending, 4th-order zero-phase Butterworth bandpass filtering (`0.7–3.0 Hz` / `42–180 BPM`), and FFT spectral peak BPM estimation.

Single-clip UBFC evaluation (`make rppg-clip CLIP=6-gt`) now checks the local video/model fingerprint cache, then reuses complete v3 RGB/motion traces from `$(DRIVE_DATA)/cache/rgb_signals` by source byte size. `get_video_rgb_signals` and `evaluate_ubfc_clip` accept optional `rgb_cache_dir`; the size index is shared with the dataset benchmark in `forensics_benchmark.py`. Portable cache hits work across Colab/Windows paths and timestamps, require no video decoding or model initialization, and leave the source caches untouched. Corrupt, incompatible, and ambiguous entries fall back to extraction. The benchmark retains support for its older minimal RGB entries without rewriting them.

Uncached single-trace extraction refreshes the MediaPipe landmarker every `500` frames while retaining EMA coordinates, motion history, and monotonically increasing timestamps. `extract_video_rgb_signals(..., landmarker_reset_interval=<positive integer or None>)` allows a different interval or disables refreshes for fresh-extraction comparisons. Cleanup releases the capture and active native tracker on normal completion and errors. The RGB, ROI, and landmark cache versions remain `3`, `2`, and `1`; UBFC continues to validate heart-rate accuracy only. The published values below are retained from the original experiments.

### Table 1: UBFC-rPPG `DATASET_1` (`n = 8` subjects, 1,000-iteration subject bootstrap `95% CI`)

| Window ($T$) | FFT Bin ($\Delta f = 60/T$) | Green MAE (BPM) | CHROM MAE (BPM) | POS MAE (BPM) | Gate ($\le 5.0$ BPM, beats Green) |
|---|---|---|---|---|---|
| **10s** | `6.0 BPM` | `6.53` `[3.60, 9.50]` | `3.36` `[2.20, 4.56]` | **`2.97`** `[1.89, 4.16]` | **PASS** |
| **15s (M1 Gate)** | `4.0 BPM` | `5.40` `[3.19, 7.59]` | `3.06` `[1.90, 4.30]` | **`2.73`** `[1.65, 3.94]` | **PASS** |
| **30s** | `2.0 BPM` | `3.96` `[2.39, 5.71]` | **`2.42`** `[1.40, 3.57]` | `2.51` `[1.38, 3.83]` | **PASS** |

*Per-subject `15s` MAE breakdown (POS / CHROM / Green):*  
`5-gt`: `1.12 / 1.04 / 10.59` · `6-gt`: `3.56 / 3.68 / 8.04` · `7-gt`: `1.27 / 1.07 / 1.35` · `8-gt`: `6.05 / 6.11 / 6.19` · `10-gt`: `2.45 / 2.45 / 2.37` · `11-gt`: `1.14 / 1.22 / 1.09` · `12-gt`: `1.33 / 3.99 / 6.17` · `after-exercise`: `4.92 / 4.94 / 7.38`.

**Takeaway:** Motion-orthogonal chrominance projection (POS and CHROM) halves resting/talking motion artifacts relative to raw Green (`2.73 / 3.06` vs. `5.40 BPM` at `15s`), and longer analysis windows systematically tighten confidence intervals as Rayleigh frequency resolution improves from `6.0` to `2.0 BPM`.

![Figure 1: UBFC-rPPG heart-rate MAE with 95% subject bootstrap confidence intervals and the 5 BPM gate.](docs/figures/fig1_m1_hr_ci.png)

*Figure 1. Published M1 heart-rate validation results.*

---

## 4. Milestone 2: Matched-Source Baseline Deepfake Detector ([deepfake_detector.py](deepfake_detector.py))

### Anti-Leakage Experimental Controls
- **No cross-dataset confounding:** UBFC-rPPG is used solely for heart-rate MAE validation (`M1`), never as the "real" class in `M2`. Real and fake videos come exclusively from the compressed DeepFakeDetection (`dfd_dataset`) corpus matched by `(target_id, scene)`.
- **Connected-component dual-identity grouping (`split_by_connected_identities`):** Every manipulated clip connects `(source_id, target_id)`. Undirected BFS partitions entire connected components into `5` disjoint folds (`122` usable clips across `5` identity components), ensuring zero identity overlap between training and test folds.

### Feature Progression & Gate Result (`n = 122` clips, `window = 10s`, `step = 5s`)

| Stage (`logreg`, `C=0.2`) | Features (`D`) | Video ROC-AUC | Fold Mean ± Std | Video Acc | Gate ($\ge 0.65$) |
|---|---|---|---|---|---|
| `Coherence` | `18` | `0.5516` | — | — | Below gate |
| `Coherence + PLV/XCorr` | `30` | `0.6247` | — | — | Below gate |
| **`Coherence + PLV + MultiBandPivot`** | **`51`** | **`0.6685`** (`95% CI: [0.5671, 0.7677]`) | `0.6664 ± 0.0991` | `0.6230` (`95% CI: [0.5556, 0.6991]`) | **PASS** |

When pure `0.7–14.0 Hz` Welch coherence alone scored `0.5516`, executing the **Pivot Rule** (adding 12 Hilbert Phase-Locking Value & cross-correlation features + 21 multi-band `0.7–1.5`, `1.5–3.0`, `3.0–6.0`, `6.0–14.0 Hz` log-PSD ratios, spectral entropy, and cardiac PAPR) pushed 5-fold Video ROC-AUC to **`0.6685`**, yielding **`36` true-positive fake clips** for Milestone 3 red-teaming.

The portable console model ([models/dfd_detector.json](models/dfd_detector.json)) exports the ordered 51 features, scaler statistics, and logistic coefficients as JSON. Revalidation from the shared Drive's v2 ROI caches yields `122` usable clips and `348` windows across `5` connected identity components, reproducing ROC-AUC `0.6685483871`. After that validation, a final presentation model is fitted on all selected windows. Predictions from this final fit on its own DFD clips are training-set predictions; Table 2 and the published M2/M3 metrics retain their out-of-fold methodology.

**Step 4.1 implementation:** The detector, frozen attack-fold builder, corneal/window sweeps, and benchmark runner accept an optional FF++ c23 root alongside DFD. FF++ target/source sequence IDs are matched only to the target's original FF++ video; DFD remains matched by target and scene. Corpus-prefixed IDs (`dfd_<id>`, `ffpp_<id>`) precede `split_by_connected_identities`. Combined benchmarks require 20 usable components by default, report actual cohort/corpus counts, isolate cached results by detector baseline, and reject saved attacks from different folds. A requested corpus must contain its own same-corpus matched clips; combined detector and window-sweep runs drop both pair members when either member fails feature extraction. FF++ IDs identify sequences; verifying repeated people across sequences would require person-identity metadata. The shared Drive contains DFD/UBFC and injected samples, but no FF++ c23 corpus, so real combined-cohort results and revised CIs remain **pending**.

**Step 4.2 counter-defense:** `spoof_defense.py` adds a face-perimeter RGB control trace and ten features for skin/control cardiac energy and coherence, residuals from the rigid injection vector, and second-harmonic power. The comparison fits 51-feature and 61-feature logistic models on identical usable clean windows with the original connected-identity folds, then evaluates held-out clean clips and A–D attacks. Section 6.8 describes the features and evaluation. The separate perimeter cache is version 1; the portable baseline model and existing RGB/ROI/landmark schemas are preserved.

SVM reruns now use `StandardScaler` plus explicit `CalibratedClassifierCV(estimator=SVC(...), cv=3, method="sigmoid", ensemble=False)` for RBF and linear kernels, replacing the deprecated `probability=True` option. Calibration operates only on the outer connected-identity training fold. With two minority-class windows, calibration uses two folds; with one, that training fold uses the existing balanced logistic model (`C=0.2`) instead of attempting held-out calibration. An additive `fold_classifiers` result field records actual classifiers, calibration settings, and fallback reasons. Constructor inspection selects the supported `estimator`/`base_estimator` keyword and omits `ensemble` if unavailable. This changes future SVM calibration and may change its probabilities/metrics; the published logistic-regression results and portable model retain their existing values.

![Figure 2: Matched DFD detector ablation from coherence through PLV and spectral pivot features.](docs/figures/fig2_m2_ablation.png)

*Figure 2. Published M2 feature ablation and detector gate results.*

---

## 5. Milestone 3: Adversarial Sub-LSB Pulse Injection ([pulse_attacker.py](pulse_attacker.py))

### Signal-Integrity Controls
- **Lossless RGB24 export:** Injected clips are written via `FFV1 (rgb24)` inside Matroska (`.mkv`) containers—never re-encoded with lossy H.264/`yuv420p`—so observed bypass reflects true physiological spoofing rather than recompression artifacts.
- **8-bit TPDF dithering:** Triangular noise $d(x,y,t) = u_1 - u_2$ ($u_1, u_2 \sim \mathcal{U}(-0.5, 0.5)$) prevents harmonic quantization distortion of sub-LSB modulation (`amplitude = 0.8`).
- **Feathered skin alpha matte:** Smooth Gaussian-feathered facial oval mask excluding eyes, eyebrows, and mouth (`eye centers < 0.01` alpha).

### Sub-LSB Amplitude Sweep (Initial 36-Clip Cached Diagnostic, Var B & Var C)
An amplitude sweep across `{0.25, 0.40, 0.60, 0.80, 1.00, 1.50}` revealed a clear **inverted-U sweet spot at `amplitude = 0.80`**: too weak (`0.25`) leaves high-frequency deepfake spectral entropy intact, whereas too strong (`1.50`) triggers unusually high cardiac PAPR / excessive cross-cheek xcorr spikes.

### Table 2: Full Lossless FFV1 Red-Team Evaluation (`n = 36` TP fakes, `amplitude = 0.8`, `1,000`-iter component CI)

| Variant | Mechanism | Binary Bypass Rate (`95% CI`) | Attacked ROC-AUC (`95% CI`) | AUC Drop (`95% CI`) | Mean PSNR |
|---|---|---|---|---|---|
| Clean Baseline | Unmodified DFD clips (`n=122`) | — | `0.6685` `[0.5671, 0.7677]` | `0.0000` | — |
| **Variant A (Sine)** | Uniform rigid sinusoid (`62–82 BPM`) | `36.1%` `[10.5%, 71.0%]` | `0.6129` `[0.4851, 0.7632]` | `+0.0556` `[-0.0580, +0.1629]` | `54.35 dB` |
| **Variant B (HRV)** | Continuous-phase HRV drift | **`38.9%`** `[15.6%, 66.7%]` | `0.5976` `[0.4655, 0.7429]` | `+0.0710` `[-0.0414, +0.1822]` | `54.35 dB` |
| **Variant C (Jitter)** | Per-patch phase & amplitude jitter | `36.1%` `[19.4%, 61.1%]` | **`0.5871`** `[0.4556, 0.7417]` | **`+0.0815`** `[-0.0157, +0.1859]` | `54.35 dB` |

**Finding:** At `54.35 dB` PSNR (visually imperceptible), all three synthetic pulse tiers collapse the matched detector's ROC-AUC well below the `0.65` viability threshold (`0.6129 → 0.5871`). Variant C produces the largest global score ranking drop (`+0.0815`) because small regional phase/amplitude jitter matches natural pulse transit dispersion rather than over-synchronizing symmetric cross-cheek zero-lag correlation.

![Figure 3: Lossless pulse attack ROC-AUC collapse for Variants A, B, and C with 95% component bootstrap confidence intervals.](docs/figures/fig3_m3_attack_collapse.png)

*Figure 3. Published M3 attack results at amplitude `0.8`.*

---

## 6. Milestone 4: Corneal Feasibility Study & Stress Sweeps ([forensics_benchmark.py](forensics_benchmark.py))

### 6.1 Time-Boxed Corneal Specular Reflection Feasibility (`n = 20` matched DFD clips)
Using 6-point Eye Aspect Ratio (`EAR >= 0.20`) blink filtering, iris-centered crops, horizontal right-eye reflection, and adaptive specular highlight segmentation:
- **Measured Resolution Limit:** Median iris diameter was **`17.6 px`** (leaving corneal highlights at ~2–5 px).
- **Discriminative Performance:** Bilateral `IoU ROC-AUC = 0.5078`, `NCC ROC-AUC = 0.4375` (`< 0.65` gate).
- **Conclusion (Negative Result):** Corneal specular reflection matching is not viable on compressed DFD video; compression smears subtle glint geometry and real subjects routinely violate bilateral eye symmetry due to head yaw and asymmetric lighting.

### 6.2 H.264 Compression Bitrate Sweep (`n = 24` matched clips, frozen OOF M2 models)

| H.264 Target Bitrate | Video ROC-AUC | False-Positive Rate (`Real -> Fake`) | True-Positive Rate |
|---|---|---|---|
| Clean M2 Baseline (`n=122`) | `0.6685` | — | — |
| `4000 kbps` (`yuv420p`) | `0.5903` | `0.667` | `0.833` |
| `2000 kbps` (`yuv420p`) | `0.5694` | `0.500` | `0.500` |
| `1000 kbps` (`yuv420p`) | `0.6111` | `0.417` | `0.667` |
| `500 kbps` (`yuv420p`) | `0.5764` | `0.500` | `0.583` |
| `250 kbps` (`yuv420p`) | `0.5694` | `0.583` | `0.750` |

Double H.264 recompression with `4:2:0` chroma subsampling shifts chrominance/residual distributions immediately even at `4000 kbps`, collapsing ROC-AUC to `0.5694–0.6111` and elevating real-clip false positives (`41.7%–66.7%`). This quantitatively justifies Milestone 3's strict lossless `FFV1 rgb24` constraint.

![Figure 4: Detector ROC-AUC and false-positive rate across the H.264 bitrate sweep from 4000 to 250 kbps.](docs/figures/fig4_m4_bitrate_sweep.png)

*Figure 4. Published M4 H.264 compression stress results.*

### 6.3 Window Duration Sweep (`10s` vs. `30s`)
- **UBFC-rPPG (`n = 8`, stationary heart-rate estimation):** Extending `10s → 30s` improves spectral bin resolution (`6.0 → 2.0 BPM`) and lowers MAE (`POS: 2.97 → 2.51`, `CHROM: 3.36 → 2.42`, `Green: 6.53 → 3.96 BPM`) at the cost of `3x` higher startup latency.
- **DFD Deepfake Detection (`n = 25` usable clips):** Increasing window length from **`10s`** (`ROC-AUC = 0.6026`, `Acc = 0.5600`) to **`30s`** (`ROC-AUC = 0.4615`, `Acc = 0.5200`) degrades detection because `30s` reduces per-clip window counts (fewer majority-vote samples) and integrates speech/head-pose changes across long windows.

![Figure 5: Window-duration comparison and corneal reflection IoU and NCC feasibility results.](docs/figures/fig5_m4_window_corneal.png)

*Figure 5. Published M4 window sweep and corneal negative result (Sections 6.1 and 6.3).*

### 6.4 Live Real-Time Webcam Demo & Forensic Web Console ([webcam_demo.py](webcam_demo.py), [ui/](ui/app.py))

The standalone **OpenCV viewer** (`webcam_demo.py`) uses `RealtimeRPPGTracker` to buffer sliding `10s` forehead/cheek RGB traces, uniformly resample timestamps to `30.0 Hz` for webcam frame-rate jitter, and update `POS`/`CHROM` + spectral SNR every `0.5s`. Facial contours and a scrolling pulse sparkline accompany live webcam capture (`make webcam`) or file/folder playlists (`make demo`, `make compare`). Clickable `< Prev` / `Next >` / `Mode` / `Open` buttons and `q` / `ESC` / `[X]` support presentation playback and clean exit.

The **Live Forensic Lab web console** (`ui/`, `make ui`) serves a local FastAPI application with MJPEG previews and browser `getUserMedia` input over `/ws/camera`:

- **Act 1 — Pulse:** `POS`/`CHROM` BPM, cardiac FFT spectra, and tracked facial ROIs over `6s`, `10s`, or `15s` windows.
- **Act 2 — Detect:** Selectable `LiveDetectorAnalyzer` webcam proxy (`0.50` threshold) or trained 51-feature DFD classifier (`0.65` UI threshold), with model/gate telemetry, `LiveDeepfakeSimulator`, uploaded videos, and prepared DFD real/fake clips. Trained scoring reuses `extract_video_window_features` and portable fake probabilities. The offline research benchmark uses a `0.50` voting threshold and a separate `0.65` ROC-AUC success gate.
- **Act 3 — Attack:** `LivePulseInjector` Variants A/B/C/D over feathered skin alpha maps, with **Additive** (default) / **Relative** modulation, `Split`, `Delta ×25` heatmap, `8×` display boost, and PSNR telemetry. Variant D adds a second-harmonic dicrotic notch and 0.25 Hz ±12% respiratory envelope. The selected model scores both sides; trained mode also recomputes prepared comparison scores. Switching engines or modulation modes resets analysis buffers and the session scorecard.
- **Act 4 — Stress & Benchmarks:** Clean reference and compression presets labeled `4M → 250k`, `6s`/`10s`/`15s` windows, interactive M1–M4 charts, published PNG figures, and `SessionScorecard` JSON export. **Fast JPEG Sim** uses spatial downscaling plus JPEG quantization for camera or uploaded video. **Real H.264 yuv420p** asynchronously pre-encodes uploaded clips with FFmpeg `libx264`, `preset="ultrafast"`, TV-range `yuv420p`, and no audio, then compares matching original/encoded frame indexes, including after looping. Section 6.2 retains the published offline experiment results.

The capture worker delegates camera analysis/rendering to `ui/camera_pipeline.py` and clip/attack/stress/comparison processing to `ui/clip_pipeline.py`. `PreviewWorker` retains capture lifecycle, source controls, locks, MediaPipe access, and publishing. Existing public methods retain compatible call signatures, and shared source-generation guards reject stale frames after source or modulation changes. `make test-ui` verifies the `47` UI/API/pipeline tests with every Python warning treated as an error.

The console accepts local `.mp4`/`.avi`/`.mkv`/`.mov` uploads up to `500 MB`, carries the uploaded source across Acts 1–4, and offers browser device selection/mirroring with an OpenCV camera fallback on the Python host. Run `make prepare` (`python -m ui.prepare_demo --drive <CardioBreak_Data>`) before `make ui` to copy sample clips and figures into `demo_assets/` and write the metrics manifest for an offline presentation. Webcam capture and uploads also work without a prepared pack.

For real compression verification, upload a clip, open **Act 4 → Live Stress**, select **Codec → Real H.264 yuv420p**, and choose `2000`, `1000`, `500`, or `250 kbps`. The clean **4M** reference skips encoding. The codec status reports encoding progress, target bitrate, and average file bitrate including MP4 overhead; state/session JSON also records codec, pixel format, encoded size, and duration. H.264 processes the upload as supplied; an already attacked clip can be uploaded to test pulse survival. Runtime injection remains available through Fast JPEG Sim on the existing `24 FPS` camera path. `/api/stress-config` adds optional `codec: "jpeg" | "h264"` without changing existing routes.

Codec and H.264 bitrate changes restart both comparison sides and clear current readings. Switching codecs clears scorecard rows; changing only the window reuses the encoded file. Source changes, upload replacement/removal, reset, and shutdown cancel the encode and release playback handles before removing temporary files on Windows. Encoding errors are reported without recording partial scorecard measurements; selecting Fast JPEG Sim resumes processing.

Preparation also copies available `dfd_detector.json` weights into `demo_assets/models/`. Use `--detector-weights <path>` to choose a model, or `--export-detector` with optional `--roi-cache <path>` to validate and refit from v2 M2 traces. The console prefers the pack model, then `models/dfd_detector.json` (override with `CARDIOBREAK_DETECTOR_WEIGHTS`). Missing or invalid weights leave proxy mode available and produce a readable error if trained mode is requested. The Drive's older v1 caches and all cache-version constants are preserved.

### 6.5 Contrast-Normalized Pulse Modulation (Upgrade Step 3.1)

The offline injector and live `LivePulseInjector` share optional `modulation_mode="additive" | "multiplicative"`, with additive as the compatible default. Multiplicative mode scales the feathered pulse delta independently in each channel by `clip(source_intensity / 128.0, 0.4, 1.8)` before TPDF dithering and 8-bit clipping. This approximates constant delta-I/I between the clamps while bounding gains in dark and bright regions. Display boost is applied after measurement, preserving the measured frame, detector inputs, and PSNR. The UI labels this mode **Relative**; `/api/attack-config` and session JSON expose `modulation_mode`, and restart restores additive mode.

`make attack-compare COMPARE_CLIPS=36 AMPLITUDE=0.8` invokes `benchmark_modulation_modes` against matched DFD sources and one frozen set of identity-disjoint clean OOF detector folds. Both modes use the same target order, target BPMs, and waveform/dither seeds. Per variant, bypass rate and mean PSNR use only clips successfully scored in both modes. ROC-AUC uses the entire clean baseline with only those paired clip scores replaced, so AUC collapse is comparable on the same population. The comparison records actual paired counts, clip IDs, mode-specific failures, and multiplicative-minus-additive differences for bypass, AUC drop, and PSNR.

Mode-specific outputs and ROI caches are separate. `make attack MODULATION=multiplicative` writes `cache/attack_results_multiplicative.json`; additive keeps `cache/attack_results.json`. Resume checks mode, amplitude, and clean AUC, treating legacy untagged results as additive. The paired runner starts fresh and writes local `cache/modulation_comparison.json`, `cache/modulation_comparison_additive.json`, and `cache/modulation_comparison_multiplicative.json`; temporary FFV1 videos are purged by default. RGB/ROI/landmark cache versions remain `3`/`2`/`1`, with the existing Drive `.npz` schemas.

**Research status: complete.** The real additive-vs-multiplicative comparison
paired all 36 original frozen-model true-positive DFD fakes for every variant at
amplitude `0.8`, using the same frozen OOF folds and seeds. It is kept separate
from the historical additive measurements; synthetic recovery and mocked scoring
are not used as research results.

| Variant | Additive bypass | Multiplicative bypass | Additive attacked AUC | Multiplicative attacked AUC |
|---|---:|---:|---:|---:|
| A | `38.9%` | `33.3%` | `0.6140` | `0.6091` |
| B | `38.9%` | `38.9%` | `0.6094` | `0.6097` |
| C | `36.1%` | `33.3%` | `0.5901` | `0.5925` |
| D | `36.1%` | `30.6%` | `0.6062` | `0.6086` |

Mean PSNR changes only from `54.349–54.360 dB` additive to `54.354–54.363 dB`
multiplicative. Thus multiplicative modulation lowers measured bypass for A, C
and D, leaves B unchanged, and remains a five-component exploratory result.

### 6.6 Multi-Harmonic Arterial Waveform (Upgrade Step 3.2)

Variant D reuses `_hrv_instantaneous_phase` and forms the carrier
`sin(phi) + 0.25*sin(2*phi - 0.6)`, multiplied by a seeded respiratory envelope
at `0.25 Hz` with `±12%` depth. `generate_variant_d` normalizes the full requested
window to the specified peak amplitude. The offline generator and
`LivePulseInjector` share `variant_d_sample`; live injection uses a conservative
amplitude bound and the existing causal HRV integrator rather than using future
frames or claiming identical offline/live samples.

Variant D is wired through offline dispatch, the default A–D attack runner, Act 3
controls/API, presenter-pack preparation and manifests, metric loading, and
benchmark plotting when measured D bootstraps exist. Optional per-variant seeds
preserve both the waveform and TPDF stream when only D remains after resuming an
A–C run. Tests compare fresh/resumed pixels and recover D's fundamental and
second harmonic through lossless FFV1 and the live injector in both modulation modes.

**Research status:** The Step 4.2 run now measures D on all 36 original
true-positive DFD fakes: `36.1%` bypass, full 122-clip attacked AUC `0.6062`
(clean `0.6685`), and mean PSNR `54.36 dB` at amplitude `0.8`. This is a new
run with no new D-specific bootstrap claim; Table 2/Figure 3 retain historical
A–C results. The web console continues to read metrics from its prepared
manifest. The separate 51-vs-61 feature comparison uses the matched cohort
described in Section 6.8.

### 6.7 Compression-Resilient Pulse Sweep (Upgrade Step 3.3)

The implemented `evaluate_attack_under_compression` closes the attack-to-codec
loop without changing the lossless attack artifacts. It accepts one FFV1 attack
clip per amplitude (`0.8`, `1.2`, `1.6`, `2.2` by default), calls the real
`reencode_h264_bitrate` path at `2000`, `1000`, and `500 kbps`, and scores each
encoded output with a supplied frozen identity-disjoint OOF detector fold.

Per-point telemetry includes requested and measured file bitrate, encoded size
and duration, FFV1-to-H.264 PSNR, original attack PSNR, detector probability,
`bypass_survives`, and `detector_survives`. When the attack record supplies a
target BPM, the same point also records recovered BPM, BPM error, and
`pulse_survives`. An aggregated `survival_curve` groups detector/pulse survival
rates and mean PSNR/bitrate by amplitude and codec target. Temporary MP4s are
deleted by default, with explicit output retention available for inspection.

The compression API rejects an ambiguous single clip for a multi-amplitude
sweep and refuses to run without a frozen fold model or a matching detector
bundle/video ID. Synthetic tests cover real H.264 encoding, telemetry,
survival aggregation, validation, and cleanup. **Research status: complete.**
The real run evaluated all A-D variants at amplitudes `{0.8, 1.2, 1.6, 2.2}` and
bitrates `{2000, 1000, 500}` kbps: 48 valid points and zero skipped points. The
run uses one fixed original-model true-positive DFD target per variant, so this
is a per-variant curve rather than a 36-target aggregate.

| Variant | 2000 kbps detector / pulse survival | 1000 kbps detector / pulse survival | 500 kbps detector / pulse survival |
|---|---:|---:|---:|
| A | 0/4 · 4/4 | 0/4 · 4/4 | 0/4 · 4/4 |
| B | 0/4 · 4/4 | 0/4 · 4/4 | 0/4 · 4/4 |
| C | 0/4 · 4/4 | 0/4 · 3/4 | 2/4 · 3/4 |
| D | 0/4 · 4/4 | 0/4 · 4/4 | 0/4 · 3/4 |

The four amplitudes are ordered `0.8/1.2/1.6/2.2`; each cell is
`detector-surviving points / pulse-surviving points`. Compression PSNR spans
approximately `40.2 dB` at 2 Mbps, `38.2 dB` at 1 Mbps, and `35.8 dB` at 500
kbps. Full telemetry is in `cache/roadmap/compression_sweep.json` and the
validated compact audit is `docs/results/roadmap_step31_step33.json`.

The complete methodology, reproduction commands and scope limitation are in
[`docs/STEP_3_1_3_3_RUN.md`](docs/STEP_3_1_3_3_RUN.md).

### 6.8 Spoof-Aware Counter-Defense (Upgrade Step 4.2)

The augmented detector adds ten window features to M2's 51. A geometric ring
outside the upper face oval, cut above the neck, supplies a control RGB trace.
Skin/control log cardiac-power contrast and cardiac coherence measure whether
the skin pulse differs unnaturally from its surroundings or bleeds across the
matte boundary. This ring can include ears or other skin under head rotation;
it is a geometric control, not a semantic non-skin guarantee.

For each skin ROI, the hemoglobin-vector feature projects detrended cardiac-band
RGB variation onto `(0.3, 1.0, 0.3)` and measures residual energy divided by total
energy. A small residual indicates close alignment with the rigid additive
injection vector, but physiological variation can also align with this vector.
The second-harmonic feature is `log10((P(2*f0)+eps)/(P(f0)+eps))`, where `f0` is
the cardiac-band spectral maximum. Its common RGB filter extends to `6.5 Hz`
(or `0.45*fps`) so that `2*f0` survives above `90 BPM`. Residual and harmonic
features each contribute three ROI values plus their mean, for ten additions.

Both balanced logistic models (`C=0.2`) train on clean windows only. The
same-cohort 51-feature refit uses the exact windows accepted for the 61-feature
model; both retain the original frozen attack folds. Unusable skin/control
windows and missing matched partners are excluded before either model fits.
Each A–D ROC replaces only its usable attacked fake predictions and keeps
the other clean predictions, including all real controls. AUC uses mean video
probabilities; binary fake acceptance uses the existing window-majority vote
at `0.50`, with mean-probability tie breaking.

Paired 61-minus-51 AUC confidence intervals resample whole connected identity
components with replacement (`1,000` draws, seed `42`, percentile `95%`). Every
draw uses identical video indices for both models. The OOF models remain fixed
during resampling, so these intervals describe cohort uncertainty rather than
training variability. The five-component DFD sample remains a limitation.
The [run record](docs/STEP_4_2_RUN.md) documents extraction settings, artifact
provenance and reproduction commands.

For the real run, all 160 selected Drive videos pass their recorded size and
SHA-256 checks. The original 122-clip baseline reproduces AUC `0.6685483871`.
Clean perimeter extraction yields 348 windows, and all 36 original attack
targets complete A-D injection and feature archiving without failures. Requiring
usable matched partners leaves 116 clean clips (58 real, 58 fake; 335 windows)
and 35 attacked targets per variant. Both models use those identical inputs.
The six clean exclusions and the corresponding single attack-target exclusion
are recorded explicitly, so the refitted comparator's AUC should be compared
with the 61-feature model on this cohort rather than directly with the original
122-clip published value.

### Table 3: Real Step 4.2 Defense Comparison (`n=116`, five identity components)

| Input scenario | 51-feature AUC | 61-feature AUC | Paired AUC gain (95% CI) | Targeted fake acceptance, 51 → 61 |
|---|---:|---:|---|---|
| Clean | `0.6837` | `0.6959` | `+0.0122 [-0.0017, +0.0421]` | — |
| Variant A | `0.6186` | `0.6213` | `+0.0027 [-0.0277, +0.0723]` | `37.1% → 40.0%` |
| Variant B | `0.6085` | `0.6034` | `-0.0051 [-0.0292, +0.0384]` | `31.4% → 42.9%` |
| Variant C | `0.6034` | `0.5910` | `-0.0125 [-0.0342, +0.0382]` | `40.0% → 45.7%` |
| Variant D | `0.6115` | `0.6133` | `+0.0018 [-0.0169, +0.0542]` | `28.6% → 34.3%` |

Fake acceptance is measured on the same 35 original-model TP targets in each
scenario. It is not conditioned on being a clean TP of each refitted model.
All 1,000 bootstrap replicates are valid for each scenario.

**Finding: no demonstrated counter-defense gain.** Clean AUC rises by `0.0122`
and accuracy rises from `62.9%` to `65.5%`, while clean false positives rise from
`32.8%` to `37.9%`. Attack AUC changes are small and mixed; every paired 95% gain
interval includes zero, and targeted fake acceptance rises for A-D. The new
features are implemented and evaluated, but this clean-only training protocol
does not establish improved spoof resistance. The five-component sample, the
geometric perimeter control and evaluation at one additive amplitude limit
generalization. No model was tuned using these held-out attack results.

![Figure 6: Clean and A-D ROC comparison of 51-feature and 61-feature models on identical identity-disjoint DFD cohorts.](docs/figures/fig6_defense_roc.png)

*Figure 6. Each attack scenario replaces 35 fake scores in the 116-clip matched
cohort; other fake scores and all real controls remain clean. Dashed lines show
the 51-feature refit; solid lines show the augmented model.*

The [saved results](docs/results/step42_spoof_defense.json) include all clean and
attacked predictions, ROC curves, intervals and exclusions. The
[audit record](docs/results/step42_provenance.json) records the original frozen
baseline, source fingerprints, feature-archive hashes, code/package versions,
matched counts and train/test identity separation. Source SHA-256 checks and
recomputed per-video AUCs all pass. Figure 6 is generated through
`forensics_benchmark.generate_benchmark_plots`.

---

## 7. Limitations, Verification & Artifacts

- **Finite connected-component sample size (`n = 5` components across `122` clips):** Because DFD clips form dense actor-swap graphs grouped into `5` identity-disjoint folds, `1,000`-iteration component-level bootstrap `95%` confidence intervals are wide (e.g. M3 AUC-drop CIs span zero despite consistent point drops across all three variants).
- **Sub-sweep sample caps:** M4 bitrate (`n = 24`) and DFD window (`n = 25`) sweeps were sized to remain CPU/Colab-feasible.
- **Automated Verification (`tests/`):** The current suite passes `175` offline unit and integration tests covering signal processing, DFD/FF++ parsing and corpus-isolated identity splits, SVM calibration, portable cache/model behavior, additive/multiplicative modulation, Variant D, compression-survival H.264 telemetry and cleanup, spoof-defense feature/evaluation logic, paired component bootstrapping, figure generation, the OpenCV viewer, and the Live Forensic Lab (`make test`). The verified run sets `PYTHONWARNINGS=error` and completes in `784.451 s` with zero failures, skips or Python warnings. `make test-ui` runs all `47` UI checks; `make test-h264` runs the `6` focused compression checks with bundled FFmpeg.
- **Step 1.2 Verification:** All `118` tests pass on the project's Python `3.12` environment with no failures or skips under `-W error::ResourceWarning`. Portable probabilities match scikit-learn to `1e-10`; uploaded/prepared clips and both attack sides exercise trained scoring. Syntax compilation, `git diff --check`, model-pack preparation, and HTTP checks for `/` and `/api/health` pass. Browser checks confirm model selection and gate labels in Acts 2–3 with no console errors. The test run still emits the scikit-learn `SVC(probability=True)` FutureWarning and a Starlette/httpx deprecation warning; warning cleanup remains pending in Phase 2.
- **Step 1.3 Verification:** `make test` passes all `123` tests with zero failures or skips under Python `3.12` and `-W error::ResourceWarning`; `make test-h264` passes all `6` focused checks. Tests probe an actual MP4 stream for H.264/TV-range `yuv420p`, verify matching frame positions through playback and looping, validate file-bitrate telemetry, and cover active-process cancellation, partial-output failure, cleanup, and JPEG recovery. All `25` source/test Python files compile and `git diff --check` passes. HTTP `/` and `/api/health` return `200`. Browser checks verify the codec selector, disabled runtime injection in H.264 mode, visible encoding/bitrate telemetry in the compact layout, `500`/`250 kbps` re-encoding, clean-reference behavior, JPEG fallback, and no console errors. The synthetic browser clip verifies playback and compression telemetry; pulse recovery is covered by mocked-landmarker tests. The existing SVC FutureWarning and Starlette/httpx deprecation warning remain, so the roadmap's zero-warning goal is still pending Phase 2.
- **Step 2.1 Verification:** The hardened cache/lifecycle implementation and native `2,001`-frame tracker smoke remain covered as described above. The original supplied-Drive `6-gt` UBFC recording was then rerun using the staged `2.196 GB` AVI, ground truth, and portable v3 RGB traces. It produced `13` valid windows: Green MAE `8.043 BPM`, CHROM `3.680 BPM`, and POS `3.559 BPM`; source and ground-truth SHA-256 values are recorded in `cache/roadmap/ubfc_6_gt_result.json`. This is a heart-rate MAE result only; UBFC is not mixed into DFD/FF++ classification. The warning-enforced suite passes `175` tests with zero failures, skips or Python warnings; all current Python files compile and `git diff --check` passes.
- **Step 2.2 Verification:** `make test` passes all `137` tests on Windows/Python `3.12` with scikit-learn `1.9.1`; the final run also sets `PYTHONWARNINGS=error` and completes with zero failures, skips, or warnings. Six new calibration tests cover RBF/linear aliases, three/two-fold calibration, the single-minority logistic fallback, training-only fold counts, identity isolation, repeatability/cloning, older constructor signatures, and JSON-safe classifier telemetry. Adding `httpx2` resolves the Starlette TestClient deprecation; `httpx` remains available for older FastAPI/Starlette versions. Dependency compatibility and a requirements-install dry run pass. All `25` source/test Python files compile and `git diff --check` passes. An actual `make ui UI_ARGS="--no-browser --port <port>"` smoke run returns `200` for `/` and `/api/health`, switches trained DFD/proxy scoring with the expected `0.65`/`0.50` gates, emits no Python warnings, and leaves no running smoke server. Cache versions (`3`/`2`/`1`), published logistic metrics, and portable DFD weights are preserved; fresh SVM probabilities may differ from the former calibration.
- **Step 2.3 Verification:** The full `make test` run passes all `139` tests with `PYTHONWARNINGS=error`; `make test-ui` passes all `43` UI tests under `-W error`. Both complete with zero failures, skips, or Python warnings on Windows/Python `3.12`. Two new regression tests cover detection finishing after camera stop across three camera modes and after source switching across four clip modes, verifying that stale frames cannot publish or refill buffers. All `27` source/test Python files compile and `git diff --check` passes. A native `make ui` smoke run under `PYTHONWARNINGS=error` verifies HTTP `/` and `/api/health`, camera frames over a real WebSocket with MediaPipe, trained/proxy engine selection, uploaded playback and attack processing, H.264 `yuv420p` encoding/playback with positive file-bitrate telemetry, MJPEG output, and upload/codec/camera cleanup. The configured camera target remains `24 FPS`; the smoke server and temporary artifacts are removed. The six-second uniform synthetic clip exercises no-face handling and transport/codec behavior; pulse recovery and trained probabilities are covered by the mocked-landmarker tests. Cache versions, dataset isolation, public API routes, `DemoManifest`, and worker method signatures are preserved.
- **Step 3.1 Verification:** All 36 original-model true-positive DFD targets paired successfully for A-D in additive and multiplicative modes, with the frozen Step 4.2 baseline signature unchanged. The measured bypass/AUC/PSNR comparison is exported to `docs/results/roadmap_step31_step33.json`; the original cache schemas, API routes, `DemoManifest`, and worker compatibility remain preserved.
- **Step 3.2 Verification:** `make test` passes all `175` tests with `PYTHONWARNINGS=error` and zero failures, skips, or Python warnings. New coverage checks Variant D's second harmonic, 0.25 Hz respiratory sidebands, seeded HRV, amplitude normalization, offline dispatch, FFV1/live pulse recovery in both modulation modes, API configuration, and pixel-identical fresh/resumed D output. Syntax compilation and `git diff --check` pass. The real DFD run measured Variant D at amplitude `0.8` and included it in the completed four-amplitude compression grid.
- **Step 3.3 Verification:** The real H.264 run contains 48 valid A-D/amplitude/bitrate points and zero skipped points. It uses real `libx264` `yuv420p`, reports measured bitrate, PSNR, recovered BPM, pulse survival and frozen-fold detector survival, and removes temporary MP4s. The compact audit records the exact target scope and source hashes.
- **Step 4.1 Verification:** Tests cover FF++ parsing, same-corpus matching, corpus namespaces, raw/c40 and UBFC exclusion, separate caches, invalid roots, requested-c23 validation, extraction-failure pair removal, synthetic 20-component fold fitting and 1,000-draw M2/M3 bootstraps, the minimum-component requirement, and rejection of mismatched saved attack baselines. Its verification passed 164 tests before Step 4.2; see the current suite count above. `make attack` and `make bootstrap` share `MAX_PAIRS` for reproducible provenance. The shared folder and workspace do not contain FF++ c23 clips, so real expanded-cohort measurements remain pending.
- **Step 4.2 Verification (complete):** Eleven focused tests cover defense features, aligned windows, identity-disjoint A–D scoring, paired component AUC intervals, `fig6` export, and compact feature archives surviving FFV1 cleanup. All 175 tests pass with `PYTHONWARNINGS=error` in 784.451 seconds, with zero failures, skips or Python warnings; all 30 Python files compile and `git diff --check` passes. All 160 selected Drive sources (1.255 GiB) match their SHA-256 and byte sizes. The original 122-clip baseline reproduces `0.6685483871` AUC; clean extraction yields 348 windows and all 144 A-D attacks complete without failures. The matched comparison scores 116 clips/335 windows and 35 targets per variant with five identity components. Figure 6, per-video results, paired intervals and provenance are exported under `docs/`; AUC recomputation, source/feature hashes, original fold membership, equal model windows, identity isolation and matched controls pass the final audit. The clean-only augmented model does not demonstrate improved attack resistance. The perimeter cache remains version 1, RGB/ROI/landmark versions remain 3/2/1, and `models/dfd_detector.json` is unchanged. [The run record](docs/STEP_4_2_RUN.md) documents reproduction and artifacts.
- **Published Visualizations:** [docs/figures/](docs/figures/) contains the five historical [CardioBreak_Data/figures/](https://drive.google.com/drive/folders/1bWOQFzumUKcmqrybDJehmW4Yptrcj8C2) PNGs plus the new real Step 4.2 Figure 6, all embedded in Sections 3–6. `make figures` opens the Drive originals; generated local `figures/` and presenter `demo_assets/` remain ignored by Git.
  - `fig1_m1_hr_ci.png` — UBFC-rPPG MAE with 95% subject CI vs. `5.0 BPM` gate
  - `fig2_m2_ablation.png` — M2 feature ablation progression (`0.5516 → 0.6247 → 0.6685`)
  - `fig3_m3_attack_collapse.png` — Historical M3 ROC-AUC collapse across Variants A/B/C (`95%` CI); D's new measurements are reported separately
  - `fig4_m4_bitrate_sweep.png` — H.264 bitrate degradation & FPR curve (`4000 → 250 kbps`)
  - `fig5_m4_window_corneal.png` — `10s` vs. `30s` window comparison & corneal IoU/NCC negative result
  - `fig6_defense_roc.png` — Matched clean/A-D 51-vs-61 feature comparison; no demonstrated counter-defense gain

---

## References
1. R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Springer, 2022.
2. W. Verkruysse, L. O. Svaasand, and J. S. Nelson, "Remote plethysmographic imaging using ambient light," *Optics Express*, 2008.
3. G. de Haan and V. Jeanne, "Robust pulse rate from chrominance-based rPPG," *IEEE Trans. Biomedical Engineering*, 2013.
4. W. Wang et al., "Algorithmic principles of remote PPG," *IEEE Trans. Biomedical Engineering*, 2017.
5. U. A. Ciftci, I. Demir, and L. Yin, "FakeCatcher: Detection of Synthetic Portrait Videos using Biological Signals," *IEEE TPAMI*, 2020.
6. S. Hu, Y. Li, and S. Lyu, "Exposing GAN-Generated Faces Using Inconsistent Corneal Specular Highlights," *ICASSP*, 2021.
7. A. Rössler et al., "FaceForensics++: Learning to Detect Manipulated Facial Images," *ICCV*, 2019.
8. S. Bobbia et al., "Unsupervised skin tissue segmentation for remote photoplethysmography," *Pattern Recognition Letters*, 2019.
