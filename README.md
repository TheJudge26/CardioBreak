# CardioBreak

**Red-Teaming Remote Photoplethysmography in Compressed Video Forensics**

CardioBreak tests whether the tiny "heartbeat" signal hidden in facial video can expose deepfakes — and how easily that clue can be broken.

- **Full technical details:** [REPORT.md](REPORT.md) — methods, formulas, full tables and confidence intervals, implementation notes, and the step-by-step reproduction guide (Section 8).
- **Walkthrough deck:** [presentation/CardioBreak_Walkthrough.pptx](presentation/CardioBreak_Walkthrough.pptx) · [PDF](presentation/CardioBreak_Walkthrough.pdf)
- **Sample clips:** [`samples/`](samples/README.md) — included in the repo, no dataset download needed.

## What the project does

| Step | Code | Summary |
|---|---|---|
| 1. Extract heartbeat | `rppg_core.py` | Tracks face regions and recovers heart rate with **Green**, **CHROM** and **POS** pulse extraction (validated on UBFC-rPPG). |
| 2. Detect deepfakes | `deepfake_detector.py` | Checks whether the forehead and both cheeks share one consistent pulse, using 51 features per 10 s window. |
| 3. Break the detector | `pulse_attacker.py` | Injects an invisible synthetic heartbeat (Variants A–D) into deepfakes with lossless FFV1 output and TPDF dithering. |
| 4. Stress & defend | `forensics_benchmark.py`, `spoof_defense.py` | H.264 compression, window-length and corneal-glint stress tests, bootstrap confidence intervals, and a 51-vs-61-feature counter-defense test. |
| 5. Try it live | `webcam_demo.py`, `ui/` | Real-time webcam heart-rate viewer and a browser-based Live Forensic Lab (pulse, detect, attack, stress). |

## Quick Start (no dataset needed)

Requirements: **Python 3.12** recommended (for MediaPipe). FFmpeg is provided by `imageio-ffmpeg`. `make` is convenient but optional.

```powershell
# 1. Set up the environment (Windows; for Linux/macOS use .venv/bin/python)
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# Or with standard pip:
# python -m venv .venv
# .venv\Scripts\activate
# pip install -r requirements.txt
```

```powershell
# 2. Run
make ui        # Live Forensic Lab -> http://localhost:8000 (upload any clip from samples/ or use webcam)
make demo      # OpenCV viewer: play the four attacked sample clips (Variants A-D)
make compare   # OpenCV viewer: original fake vs. its Variant B attacked copy
make webcam    # Live webcam heart-rate monitor
make test      # All 176 offline tests (no dataset or camera needed)
```

Without `make`:

```powershell
.venv\Scripts\python.exe -m ui
.venv\Scripts\python.exe webcam_demo.py --video samples/attacked --method pos
.venv\Scripts\python.exe -W error::ResourceWarning -W error::FutureWarning -m unittest discover -s tests -v
```

Other handy commands:

```powershell
make results   # Print a summary of the tracked results in docs/results/
make figures   # Open the published charts in docs/figures/
make test-ui   # 47 UI/API/pipeline tests
make test-fast # 17 benchmark and viewer tests
make help      # List all commands
```

The web console and viewer work on a fresh clone: the trained 51-feature model (`models/dfd_detector.json`), the MediaPipe Face Landmarker (`models/face_landmarker.task`), the sample clips, and the figures/results are all included in the repository. A dataset is only needed to re-extract features or rerun the full experiments.

## Included sample clips

`samples/` contains **24 small clips (~126 MB)**:

| Folder | Contents |
|---|---|
| `samples/real/` | 10 real DFD clips across different scenes |
| `samples/fake/` | Their 10 matching deepfakes (same filename prefix, e.g. `01_kitchen_still_real.mp4` ↔ `01_kitchen_still_fake.mp4`) |
| `samples/attacked/` | 4 attacked preview clips (`variant_a` … `variant_d`) of the `01` fake |

See [`samples/README.md`](samples/README.md) for the full table, usage examples and source attribution. These previews are for demos; the full attack experiments use lossless FFV1 clips, which are too large for Git.

## Datasets

The datasets themselves are **not** included. Download them from the official sources only if you want to rerun the pipelines or experiments:

| Dataset | Used for | Official source |
|---|---|---|
| **Google DeepFakeDetection (DFD)** / FaceForensics++ | Detector, attacks and stress tests | <https://github.com/ondyari/FaceForensics> (fill in the dataset request form linked in `dataset/README.md`) |
| **FaceForensics++ c23** (optional) | Combined-corpus evaluation | <https://github.com/ondyari/FaceForensics> |
| **UBFC-rPPG** | Heart-rate accuracy validation | <https://sites.google.com/view/ybenezeth/ubfcrppg> |

Place a downloaded bundle under `data/step42` (or pass `DRIVE_DATA="path/to/folder"`). The expected folder layout, single-clip UBFC commands, Colab instructions and full Make targets are documented in **[REPORT.md, Section 8](REPORT.md#8-setup-data--reproducibility-guide)** and in the `README.md` files under `data/`.

Please cite the original dataset papers and follow each dataset's terms of use.

## Results at a glance

| Step | Experiment | Key result |
|---|---|---|
| 1 | UBFC-rPPG heart rate (15 s window, n=8) | POS **2.73 BPM** error, CHROM **3.06**, Green 5.40 (gate ≤ 5.0) |
| 2 | DFD deepfake detector (122 clips, 5 identity folds) | ROC-AUC **0.6685** `[0.5671, 0.7677]` (gate ≥ 0.65) |
| 3 | Invisible pulse attack (36 caught fakes, amplitude 0.8, 54.35 dB) | AUC drops to **0.5871–0.6129**; **36.1–38.9%** of caught fakes bypass the detector |
| 4A | Corneal eye-glint test (n=20) | Negative result: IoU AUC 0.5078, NCC AUC 0.4375 |
| 4B | H.264 compression sweep (4000 → 250 kbps, n=24) | ROC-AUC 0.5694–0.6111; false-positive rate 41.7–66.7% |
| 4C | Window length (10 s vs 30 s) | Detector AUC drops from 0.6026 to 0.4615; heart-rate accuracy improves |
| 4.2 | 51 vs 61 spoof-aware features (n=116) | No proven defense: all paired 95% intervals include zero |

Full tables, variants A–D, intervals and limitations: [REPORT.md](REPORT.md).

## Repository map

```text
CardioBreak/
├── rppg_core.py, deepfake_detector.py, pulse_attacker.py,
│   forensics_benchmark.py, spoof_defense.py, webcam_demo.py   # core code
├── ui/                     # Live Forensic Lab web console (FastAPI + browser UI)
├── scripts/                # result printer and experiment-run helpers
├── models/                 # dfd_detector.json + face_landmarker.task (both included)
├── samples/                # 24 demo clips included in Git (see samples/README.md)
├── presentation/           # Walkthrough deck (PPTX + PDF)
├── docs/
│   ├── figures/            # 6 published PNG figures
│   ├── results/            # Audited result JSON files
│   └── STEP_*.md           # Detailed run records
├── data/                   # Empty placeholder folders + dataset layout notes
├── tests/                  # 176 offline tests
├── REPORT.md               # Full technical report (start here for details)
├── Makefile                # Convenience commands (`make help`)
└── requirements.txt
```

## Technical documentation

Everything technical lives in **[REPORT.md](REPORT.md)**:

- Steps 1–4: rPPG, detector features and anti-leakage controls, pulse attack Variants A–D, H.264/window/corneal stress tests, and the counter-defense.
- Section 8: environment setup, dataset sources and layout, command reference, cache semantics, Colab instructions and reproducibility notes.
- Additional run records: [`docs/STEP_4_2_RUN.md`](docs/STEP_4_2_RUN.md), [`docs/STEP_3_1_3_3_RUN.md`](docs/STEP_3_1_3_3_RUN.md), [`docs/UPGRADE_ROADMAP.md`](docs/UPGRADE_ROADMAP.md).
- Audited data: [`docs/results/`](docs/results/) and [`docs/figures/`](docs/figures/).
- Presentation: [`presentation/`](presentation/) (the title slide has no team names or supervisors).
