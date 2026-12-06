# CardioBreak

**CardioBreak: Red-Teaming Remote Photoplethysmography in Compressed Video Forensics**

A Risk-Ordered *Build $\rightarrow$ Break $\rightarrow$ Evaluate* framework grounded in Szeliski's *Computer Vision: Algorithms and Applications (2nd Edition)*.

---

## How the Project Works

CardioBreak investigates whether biological "heartbeat" signals hidden in facial video can reliably spot deepfakes—and how easily those detectors break:

1. **Extract Heartbeat (`rppg_core.py`):** Tracks facial landmarks on the forehead and cheeks, isolates skin pixels, filters subtle color fluctuations (`0.7–3.0 Hz` / `42–180 BPM`), and recovers heart rate using **Green**, **CHROM**, and **POS** pulse extraction.
2. **Detect Deepfakes (`deepfake_detector.py`):** Checks whether a face shares a genuine, spatially consistent pulse across 3 skin regions (`forehead`, `left_cheek`, `right_cheek`) using `51` features (`Welch coherence`, `PLV / cross-correlation`, and multi-band spectral ratios, entropy, and `PAPR`), evaluated with leak-free dual-identity connected-component cross-validation.
3. **Spoof the Detector (`pulse_attacker.py`):** Takes deepfakes caught by Step 2 and injects an imperceptible fake heartbeat (`amplitude = 0.8`, `Mean PSNR = 54.35 dB`) across a feathered skin mask (excluding eyes, eyebrows, and mouth) using 8-bit TPDF dithering and lossless `FFV1` (`.mkv`) output across three tiers (`Variant A` sine, `Variant B` HRV drift, `Variant C` per-patch jitter).
4. **Stress-Test Limits (`forensics_benchmark.py`):** Evaluates a corneal specular reflection feasibility study, an H.264 compression sweep (`4000 → 250 kbps`), a `10s` vs. `30s` window sweep, `1,000`-iteration subject/component bootstrap confidence intervals, and exports publication PNG figures.
5. **Live Demo & Visual Comparison (`webcam_demo.py`):** Interactive real-time viewer (`POS` / `CHROM` BPM, spectral `SNR`, face outline, pulse wave sparkline) supporting live webcam input, video files, and folder playlists with clickable UI controls. Note: `webcam_demo.py` extracts **heart rate (`BPM`)**, whereas real-vs-fake classification is performed by `deepfake_detector.py`.

---

## Project Structure

```text
CardioBreak/
├── rppg_core.py            # Step 1: Green, CHROM, POS extractors, ROI masks & UBFC clip eval
├── deepfake_detector.py    # Step 2: Identity-disjoint DFD/FF++ coherence & spectral detector
├── pulse_attacker.py       # Step 3: Lossless FFV1 + TPDF synthetic pulse injector (Variants A/B/C)
├── forensics_benchmark.py  # Step 4: Corneal study, H.264/window sweeps, 1,000-iter CIs & plots
├── webcam_demo.py          # Interactive webcam & video-playlist rPPG viewer
├── ui/                     # Local FastAPI + WebSocket Live Forensic Lab web console
├── Makefile                # Short presentation & workflow commands (`make help`)
├── requirements.txt        # Python dependencies
├── REPORT.md               # Complete experimental report, tables & Szeliski mapping
├── models/
│   └── face_landmarker.task
├── data/                   # Local placeholder folders (optional; Drive streaming supported)
│   ├── ubfc_rppg/
│   ├── faceforensics_c23/
│   └── injected_samples/
└── tests/
    ├── __init__.py
    ├── test_rppg_core.py            # Core rPPG validation & signal tests (44 tests)
    ├── test_deepfake_detector.py    # Detector & identity-splitting tests (15 tests)
    ├── test_pulse_attacker.py       # Adversarial TPDF, FFV1 & OOF attack tests (7 tests)
    ├── test_forensics_benchmark.py  # Benchmark, corneal, bitrate & demo UI tests (13 tests)
    └── test_ui.py                   # Live Forensic Lab API, WebSocket & DSP tests (29 tests)
```

---

## Quick Start (Local — No Datasets Required)

> **Python Note:** `Python 3.12` is recommended for live webcam/video tracking (`mediapipe`); all `108` offline tests mock MediaPipe calls and also run cleanly on `Python 3.14`.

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

### 2. Run Live Camera Web UI, OpenCV Monitor, or Offline Tests
```powershell
# Local real-time laptop-camera web UI (http://localhost:8000)
# Uses browser getUserMedia over local WebSocket — works on Windows, WSL2, macOS & Linux
make ui
# or Windows: .venv\Scripts\python.exe -m ui  |  Linux/macOS: .venv/bin/python -m ui

# Classic OpenCV webcam heart-rate monitor (uses .venv automatically if present)
make webcam
# or: python webcam_demo.py --method pos

# Run all offline tests (no datasets or camera required)
make test
# or: python -W error::ResourceWarning -m unittest discover -s tests -v
```

### Interactive Viewer Controls (`webcam_demo.py`)
Inside the viewer window, you can use either mouse clicks or keyboard shortcuts:
- **`< Prev` / `Next >`** (`p` / `n`, `Backspace` / `Space`): Switch between videos in a folder or playlist.
- **`Mode: POS` / `CHROM`** (`m`): Toggle pulse extraction algorithms live.
- **`Open`** (`o`): Open a file dialog to pick any local or Google Drive video clip.
- **Quit** (`q`, `ESC`, or window `[X]` button): Exit cleanly.

---

## Option A: Stream Datasets & Results from Google Drive (Recommended for PC)

Instead of downloading gigabytes of video files permanently to your hard drive, you can mount the shared **CardioBreak Google Drive** folder virtually on Windows and stream individual clips or precomputed caches on demand:

**Shared Dataset & Cache Folder:** https://drive.google.com/drive/folders/1FOFKjwQAWsqsZ958UAOtzy1g_iSNugil

### How Streaming Works
1. **Add to Your Drive:** Open the Google Drive link above, right-click **`CardioBreak_Data`** $\to$ **Organize** $\to$ **Add shortcut to Drive** $\to$ **My Drive**.
2. **Install & Configure Streaming:**
   - Install **Google Drive for desktop** and sign in.
   - Click the Google Drive tray icon $\to$ **Settings** ⚙️ $\to$ **Preferences** $\to$ **Google Drive** $\to$ choose **Stream files** (not *Mirror files*) $\to$ **Save**.
   - Google Drive mounts as a virtual drive letter (usually `G:\My Drive\CardioBreak_Data`). Files take almost zero permanent disk space and download on demand only when opened.
3. **Run Immediately Using `make` Shortcuts:**
   ```powershell
   # View all 9 attacked deepfake samples (variants A, B, C) with Next/Prev buttons
   make demo

   # Compare an unmodified deepfake clip vs. its pulse-injected Variant B copy
   make compare

   # Print all saved experiment numbers (M1-M4) directly in the terminal
   make results

   # Open the 5 pre-generated PNG figures in File Explorer
   make figures
   ```
   *(If Windows mounted Google Drive on a different drive letter, override `DRIVE_DATA`, e.g. `make demo DRIVE_DATA="H:/My Drive/CardioBreak_Data"`.)*

### Why Cached Commands Run Fast Over Streaming
- The Drive folder already stores pre-extracted `.npz` skin RGB traces (`cache/rgb_signals`, `cache/m2_roi_signals`, `cache/m3_roi_signals_a08`) and JSON outputs (`cache/m2_results.json`, `cache/m3_results.json`, `cache/m4_results.json`).
- Commands like **`make ubfc`**, **`make detector`**, **`make attack`**, **`make results`**, and **`make figures`** reuse those lightweight caches without downloading gigabytes of raw video.
- **Tip:** Heavy multi-clip raw video re-extraction (such as uncached full `.avi` sweeps in `make rppg-clip`) streams large raw files frame-by-frame through MediaPipe and is faster inside Google Colab (`Option B`), whereas `make ubfc`, `make demo`, `make compare`, `make detector`, and `make results` work smoothly on Windows.

---

## Option B: Run Full Dataset Pipelines in Google Colab

For large-scale uncached runs on cloud CPUs/GPUs, mount Google Drive directly in Colab:

```python
from google.colab import drive
drive.mount("/content/drive")

import sys
sys.path.insert(0, "/content/CardioBreak")

DRIVE_DATA = "/content/drive/MyDrive/CardioBreak_Data"

from deepfake_detector import run_deepfake_detector
from pulse_attacker import run_pulse_attack
from forensics_benchmark import run_forensics_benchmark

# Example: run benchmark & write updated PNG plots back to Drive
summary = run_forensics_benchmark(
    dataset_root=f"{DRIVE_DATA}/dfd_dataset",
    ubfc_root=f"{DRIVE_DATA}/ubfc_rppg",
    model_path="/content/CardioBreak/models/face_landmarker.task",
    ubfc_rgb_cache_dir=f"{DRIVE_DATA}/cache/rgb_signals",
    roi_cache_dir=f"{DRIVE_DATA}/cache/m2_roi_signals",
    detector_results_path=f"{DRIVE_DATA}/cache/m2_results.json",
    attack_results_path=f"{DRIVE_DATA}/cache/m3_results.json",
    benchmark_cache_dir=f"{DRIVE_DATA}/cache/m4",
    results_path=f"{DRIVE_DATA}/cache/m4_results.json",
    figures_dir=f"{DRIVE_DATA}/figures",
)
```

---

## Makefile Command Reference

Run `make help` anytime to see every shortcut defined in [Makefile](Makefile):

| Command | Description | Default / Options |
|---|---|---|
| `make help` | Show available commands in terminal | Default goal |
| `make ui` | Launch local real-time laptop-camera web UI (`http://localhost:8000`) | Uses browser `getUserMedia` + WebSocket |
| `make webcam` | Live webcam BPM monitor | `METHOD=pos` (`chrom`), `WINDOW=10` |
| `make demo` | Stream all 9 attacked deepfake samples | `DRIVE_DATA="G:/My Drive/CardioBreak_Data"` |
| `make compare` | Side-by-side playlist: original fake vs. injected fake | Toggle via `Next >` (`n`) |
| `make results` | Print saved Step 1–4 summary metrics in terminal | Reads `$(DRIVE_DATA)/cache/*.json` |
| `make figures` | Open saved PNG charts folder | Opens `$(DRIVE_DATA)/figures` |
| `make ubfc` | Run 8-subject UBFC evaluation with 95% CIs | Reuses `rgb_signals` cache |
| `make rppg-clip` | Evaluate one raw UBFC `.avi` recording | `CLIP=6-gt` |
| `make detector` | Run 5-fold identity-disjoint deepfake detector | `MAX_PAIRS=80`, reuses `m2_roi_signals` |
| `make attack` | Run adversarial pulse injection bypass test | `MAX_CLIPS=2` (`MAX_CLIPS=36` for all) |
| `make benchmark` | Run corneal, bitrate, window sweeps & plot generation | Saves locally under `cache/` & `figures/` |
| `make test` | Run all `108` offline tests (`ResourceWarning` = error) | No datasets needed |
| `make test-fast` | Run `13` benchmark & live demo UI tests (`~20s`) | Quick check |
| `make clean` | Clean local `__pycache__`, `cache/`, local test `.mkv`s | Never touches `G:` |

**Direct Python examples (without `make`):**
```powershell
python webcam_demo.py --video "path/to/video_or_folder" --method pos --loop
python webcam_demo.py --video clip1.mp4 clip2.mkv
python -W error::ResourceWarning -m unittest discover -s tests -v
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
