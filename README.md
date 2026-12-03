# CardioBreak

**CardioBreak: Red-Teaming Remote Photoplethysmography in Compressed Video Forensics**

A Risk-Ordered Build -> Break -> Evaluate framework grounded in Szeliski's *Computer Vision: Algorithms and Applications (2nd Edition)*.

---

## Project Structure

```text
CardioBreak/
├── rppg_core.py            # Core rPPG (Green, CHROM, POS), facial ROI masking & UBFC clip eval
├── deepfake_detector.py    # Identity-disjoint DFD/FF++ coherence & multi-band spectral detector
├── pulse_attacker.py       # Lossless FFV1 + TPDF sub-LSB adversarial pulse injector (Variants A/B/C)
├── forensics_benchmark.py  # Corneal study, H.264/window sweeps, 1,000-iter CIs & publication plots
├── webcam_demo.py          # Live webcam / video rPPG BPM extractor (RealtimeRPPGTracker)
├── tests/
│   ├── __init__.py
│   ├── test_rppg_core.py            # Core rPPG validation & signal-processing tests (43 tests)
│   ├── test_deepfake_detector.py    # Deepfake detector unit & integration tests (15 tests)
│   ├── test_pulse_attacker.py       # Adversarial TPDF, FFV1 & OOF attack tests (7 tests)
│   └── test_forensics_benchmark.py  # Benchmark, corneal, bitrate & demo tests (10 tests)
├── requirements.txt      # Python dependencies
└── REPORT.md             # Complete experimental report & Szeliski mapping
```

---

## Headline Experimental Results

| Milestone | Experiment | Key Result (95% Bootstrapped CI) | Gate / Finding |
|---|---|---|---|
| **M1** | UBFC-rPPG `DATASET_1` (`n=8`, `15s`) | **POS `2.73 BPM`** `[1.65, 3.94]`, **CHROM `3.06`** `[1.90, 4.30]`, Green `5.40` `[3.19, 7.59]` | **PASS** (`MAE <= 5.0`, beats Green) |
| **M2** | Matched DFD 5-Fold Identity-Disjoint (`n=122`) | Video ROC-AUC **`0.6685`** `[0.5671, 0.7677]`, Acc `0.6230` `[0.5556, 0.6991]` | **PASS** (`AUC >= 0.65` after PSD/entropy pivot) |
| **M3** | Lossless `FFV1` Sub-LSB Attack (`n=36` TP fakes, `amp=0.8`) | Var A: `36.1%` (`0.6129`), **Var B: `38.9%`** (`0.5976`), **Var C: `36.1%` (`0.5871`)** @ `54.35 dB` | Detector collapses below `0.65` gate |
| **M4A** | Corneal Specular Study (`n=20` matched DFD clips) | Median iris `17.6 px`, `IoU AUC = 0.5078`, `NCC AUC = 0.4375` | **Negative result** (compression/resolution limits) |
| **M4B** | H.264 Bitrate Sweep (`n=24`, `4000 -> 250 kbps`) | `ROC-AUC = 0.5694–0.6111`, `FPR = 0.417–0.667` | Double compression + `yuv420p` degrades rPPG |
| **M4C** | Window Sweep (`10s` vs `30s`) | DFD (`n=25`): `10s AUC=0.6026` vs `30s AUC=0.4615`; UBFC (`n=8`): `10s->30s` improves MAE | Task-dependent resolution vs stationarity trade-off |

See [REPORT.md](REPORT.md) for per-subject UBFC metrics, ablation progression, bootstrap tables, and full methodology.

---

## Setup & Usage

> **Python Note:** `mediapipe>=0.10.30` wheels target Python `3.9–3.12` (tested on Google Colab and Linux/Windows environments). Offline unit tests mock MediaPipe landmarker calls so the full 75-test verification suite runs even on Python `3.14` without MediaPipe installed.

```bash
# Install dependencies
pip install -r requirements.txt

# Run all offline test suites (75 tests total)
python -W error::ResourceWarning -m unittest discover -s tests -v

# Run pipeline modules (requires datasets & models/face_landmarker.task)
python rppg_core.py
python deepfake_detector.py
python pulse_attacker.py
python forensics_benchmark.py

# Live webcam heart-rate demo (or pass --video path/to/clip.mp4)
python webcam_demo.py --method pos
```
