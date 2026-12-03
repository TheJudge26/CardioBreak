# Project TODO

## Milestone 1: rPPG Pulse Extraction & Validation
- [x] Configure UBFC-rPPG `DATASET_1` evaluation (`ubfc_rppg/` on Google Drive)
- [x] Track facial landmarks and extract skin ROIs (forehead, left cheek, right cheek)
- [x] Implement and verify rPPG algorithms:
  - [x] Raw Green channel
  - [x] CHROM
  - [x] POS
- [x] Apply 4th-order zero-phase Butterworth bandpass filter (0.7–3.0 Hz / 42–180 BPM)
- [x] Compute Heart Rate via FFT peak ($BPM = f_{peak} \times 60$)
- [x] Compute MAE against ground truth pulse-oximeter data
- [x] Pass quantitative gate: MAE $\le 5.0$ BPM on UBFC-rPPG (POS `2.73 BPM [1.65, 3.94]`, CHROM `3.06 BPM [1.90, 4.30]` vs Green `5.40 BPM [3.19, 7.59]`)

## Milestone 2: Baseline Deepfake Detector
- [x] Configure matched-source real vs manipulated clips (`dfd_dataset/` matched `(target_id, scene)` pairs)
- [x] Implement dual-identity connected-component cross-validation split (`split_by_connected_identities`, zero identity leakage)
- [x] Compute pairwise Welch Magnitude-Squared Coherence across ROIs:
  - [x] Cardiac band (0.7–3.0 Hz)
  - [x] Residual band (3.0–14.0 Hz)
- [x] Train classifier (Logistic Regression / SVM) on coherence features
- [x] Implement video-level majority voting aggregation
- [x] Pass Go/No-Go gate: Video ROC-AUC $\ge 0.65$ (`0.6685 [0.5671, 0.7677]`, Acc `0.6230`)
- [x] Execute PSD/entropy pivot features (51 total features: 18 coherence + 12 PLV/xcorr + 21 multi-band PSD/entropy/PAPR across `0.7–14.0 Hz`)

## Milestone 3: Adversarial Pulse Injection (Red-Team)
- [x] Select true-positive fake videos from Milestone 2 (`36` TP fakes)
- [x] Implement synthetic pulse generators (`amplitude = 0.8`):
  - [x] Variant A: Rigid Sine (constant BPM) -> `36.1%` bypass, AUC `0.6685 -> 0.6129`
  - [x] Variant B: HRV-Modulated drift -> `38.9%` bypass, AUC `0.6685 -> 0.5976`
  - [x] Variant C: Per-patch phase and amplitude jitter -> `36.1%` bypass, AUC `0.6685 -> 0.5871`
- [x] Implement feathered skin alpha matte (exclude eyes, eyebrows, mouth)
- [x] Implement 8-bit TPDF dithering to preserve sub-LSB signals (`Mean PSNR = 54.35 dB`)
- [x] Export attacked videos losslessly (`FFV1 rgb24` / PNG sequence)
- [x] Re-test attacked videos on Milestone 2 detector and calculate attack success rate

## Milestone 4: Corneal Reflection Study & Stress Sweeps
- [x] Run corneal specular reflection feasibility study on 20 matched clips:
  - [x] Filter open eyes via Eye Aspect Ratio (EAR)
  - [x] Segment specular highlights
  - [x] Compute bilateral IoU and Normalized Cross-Correlation (NCC)
  - [x] Document negative feasibility findings on compressed video (`median iris = 17.6 px`, `IoU AUC = 0.5078`, `NCC AUC = 0.4375`)
- [x] Run H.264 compression bitrate sweep (`4000 -> 250 kbps`, `n = 24`) and plot ROC-AUC degradation & FPR
- [x] Run window duration comparison (`10s` vs `30s`) on both DFD and UBFC
- [x] Run 1,000-iteration subject/component bootstrapping for 95% confidence intervals
- [x] Implement and offline-test live webcam heart rate demo (`demo.py` + `m4_tests.py`; live camera capture requires Python `<= 3.12` with `mediapipe` installed)
