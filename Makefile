# ============================================================================
# CardioBreak Makefile
# Short presentation and workflow shortcuts for running CardioBreak locally,
# streaming datasets from Google Drive (G:), viewing results, and testing.
#
# Quick start:
#   make help       -> Show this menu of commands
#   make prepare    -> Copy Drive clips & figures into demo_assets/ for `make ui`
#   make ui         -> Launch the Live Forensic Lab web UI (http://localhost:8000)
#   make ui UI_ARGS="--no-browser --port 8001" -> Override console CLI options
#   make webcam     -> Open live webcam heart-rate monitor
#   make demo       -> Stream attacked deepfake playlist with < Prev / Next >
#   make results    -> Print saved Colab metrics cleanly in the terminal
#   make figures    -> Open the 5 saved PNG charts in File Explorer
#   make test       -> Run all 175 offline tests (ResourceWarning/FutureWarning = error)
#   make test-ui    -> Verify all 47 UI/API/pipeline tests (all Python warnings = error)
#   make test-h264  -> Verify real H.264 playback, telemetry & temporary-file cleanup
#
# Overriding settings from the terminal:
#   make demo METHOD=chrom
#   make attack MAX_CLIPS=10
#   make ubfc DRIVE_DATA="H:/My Drive/CardioBreak_Data"
#   make detector FFPP_DATASET="D:/datasets/faceforensics_c23" -> Combine both corpora
#   make bootstrap FFPP_DATASET="D:/datasets/faceforensics_c23" -> Recompute CIs only
#   make defense MAX_PAIRS=80 -> Compare M2 vs. spoof-aware ROCs from saved A-D attacks
#   make roadmap-evals -> Run the remaining real DFD modulation/compression evaluations
# ============================================================================

# --- Environment & Path Configuration ---------------------------------------
# Auto-pick the project's .venv Python (which has MediaPipe installed for the
# live demo), or fall back to the active python on PATH.
ifeq ($(OS),Windows_NT)
  PYTHON := $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,python)
  DRIVE_DATA ?= G:/My Drive/CardioBreak_Data
else
  PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
  DRIVE_DATA ?= data
endif

# Shared model weights and default options used by the commands below.
MODEL      ?= models/face_landmarker.task
METHOD     ?= pos
WINDOW     ?= 10
CLIP       ?= 6-gt
MAX_PAIRS  ?= 80
MAX_CLIPS  ?= 2
KEEP_SAMPLE_VIDEOS ?= 3
PURGE_ATTACKS ?= True
ATTACK_RESUME ?= True
FFPP_DATASET ?=
UI_ARGS    ?=
MODULATION ?= additive
AMPLITUDE  ?= 0.8
COMPARE_CLIPS ?= 36
FFPP_ARG = ffpp_dataset_root=$(if $(strip $(FFPP_DATASET)),r'$(FFPP_DATASET)',None)
DETECTOR_RESULTS ?= $(if $(strip $(FFPP_DATASET)),cache/detector_results_dfd_ffpp.json,cache/detector_results.json)
ATTACK_RESULTS ?= $(if $(strip $(FFPP_DATASET)),cache/attack_results_dfd_ffpp_$(MODULATION).json,$(if $(filter additive,$(MODULATION)),cache/attack_results.json,cache/attack_results_$(MODULATION).json))
ATTACK_CACHE ?= $(if $(strip $(FFPP_DATASET)),cache/attack_roi_signals_dfd_ffpp,$(if $(filter additive,$(MODULATION)),$(DRIVE_DATA)/cache/m3_roi_signals_a08,cache/attack_roi_signals))
BENCHMARK_CACHE ?= $(if $(strip $(FFPP_DATASET)),cache/benchmark_dfd_ffpp,cache/benchmark)
BENCHMARK_RESULTS ?= $(if $(strip $(FFPP_DATASET)),cache/benchmark_results_dfd_ffpp.json,cache/benchmark_results.json)
BENCHMARK_ATTACK_RESULTS ?= $(if $(strip $(FFPP_DATASET)),$(ATTACK_RESULTS),$(DRIVE_DATA)/cache/m3_results.json)
BOOTSTRAP_RESULTS ?= $(if $(strip $(FFPP_DATASET)),cache/bootstrap_results_dfd_ffpp.json,cache/bootstrap_results.json)
SPOOF_DEFENSE_RESULTS ?= $(if $(strip $(FFPP_DATASET)),cache/spoof_defense_results_dfd_ffpp.json,cache/spoof_defense_results.json)
# Optional aligned feature archives let defense run after temporary FFV1 cleanup.
DEFENSE_FEATURES ?=
DEFENSE_BOOTSTRAPS ?= 1000

# Set `make` with no arguments to show the help menu instead of running heavy code.
.DEFAULT_GOAL := help

.PHONY: help check-drive prepare ui webcam demo compare ubfc rppg-clip ubfc-original stage-roadmap-data detector attack attack-compare roadmap-evals benchmark bootstrap defense \
        results figures test test-ui test-fast test-h264 clean

# ----------------------------------------------------------------------------
# 1. HELP MENU
# ----------------------------------------------------------------------------
# Prints a simple summary of every command you can run during a presentation.
help:
	@echo ""
	@echo "CardioBreak - Available Commands:"
	@echo "  make prepare     Prepare clips, figures, metrics manifest & available DFD weights"
	@echo "  make ui          Launch local live-camera web UI (http://localhost:8000)"
	@echo "                   Optional: UI_ARGS='--no-browser --port 8001'"
	@echo "                   Act 4 Codec: Fast JPEG Sim or Real H.264 yuv420p (uploads)"
	@echo "                   Act 3 Variants A/B/C/D; Additive (default) or Relative modulation"
	@echo "  make webcam      Start live webcam heart-rate monitor (POS/CHROM/Green + Open button)"
	@echo "  make demo        Stream available attacked deepfake samples with Prev/Next buttons"
	@echo "  make compare     Switch between 1 original deepfake and its fake-pulse copy"
	@echo "  make results     Print saved M1-M4 experiment metrics from Google Drive JSONs"
	@echo "  make figures     Open the 5 saved PNG result charts from Google Drive"
	@echo "  make ubfc        Run 8-subject UBFC heart-rate check using cached RGB signals"
	@echo "  make rppg-clip   Run single-clip UBFC check on CLIP=$(CLIP) (RGB cache first)"
	@echo "  make stage-roadmap-data  Stage original UBFC 6-gt and inspect supplied Drive"
	@echo "  make ubfc-original      Rerun the original UBFC 6-gt recording"
	@echo "  make detector    Run deepfake detector using cached Drive ROI signals"
	@echo "                   Optional: FFPP_DATASET=<c23 root> for DFD + FF++ evaluation"
	@echo "  make attack      Run quick adversarial pulse attack on MAX_CLIPS=$(MAX_CLIPS) clips"
	@echo "                   MODULATION=additive or multiplicative; AMPLITUDE=$(AMPLITUDE)"
	@echo "                   DEFENSE_FEATURES=<dir> saves defense windows before FFV1 cleanup"
	@echo "  make attack-compare  Compare modulation modes on COMPARE_CLIPS=$(COMPARE_CLIPS) TP fakes"
	@echo "  make roadmap-evals    Run real 3.1 comparison and 3.3 compression sweep"
	@echo "  make benchmark   Run full stress-test benchmark pipeline (corneal/bitrate/window)"
	@echo "  make bootstrap   Recompute 1,000 component-bootstrap CIs without stress sweeps"
	@echo "  make defense     Compare 51 vs. 61 features on identical clean/A-D cohorts"
	@echo "                   Paired identity-component CIs: DEFENSE_BOOTSTRAPS=$(DEFENSE_BOOTSTRAPS)"
	@echo "  make test        Run all 175 offline tests (ResourceWarning/FutureWarning = error)"
	@echo "  make test-ui     Run all 47 UI, API and frame pipeline tests (warnings = error)"
	@echo "  make test-fast   Run the 16 benchmark + demo viewer tests"
	@echo "  make test-h264   Run 6 focused H.264 playback, telemetry and cleanup checks"
	@echo "  make clean       Remove local __pycache__ and temporary local cache files"
	@echo ""

# Verifies $(DRIVE_DATA) exists before running Drive-dependent targets so a
# missing Google Drive mount prints one readable setup tip instead of a traceback.
check-drive:
	@"$(PYTHON)" -c "import pathlib, sys; p = pathlib.Path(sys.argv[1]); p.is_dir() or sys.exit('\n[CardioBreak] Data folder not found: ' + str(p) + '\n  Tip: Mount Google Drive (Stream files) so CardioBreak_Data appears at G:/My Drive/CardioBreak_Data (README Option A),\n       or override DRIVE_DATA=<path> (e.g. make prepare DRIVE_DATA=H:/CardioBreak_Data).\n')" "$(DRIVE_DATA)"

# ----------------------------------------------------------------------------
# 2. LIVE VISUAL DEMOS (Best for Live Presentation)
# ----------------------------------------------------------------------------

# Copies up to 2 real/fake clip pairs and available attacked variants into
# demo_assets/clips/ and the published PNG charts into demo_assets/figures/.
# Writes normalized M1-M4 metrics and asset paths to demo_assets/manifest.json
# for Acts 1-4; also ensures the Face Landmarker model is available locally.
# Copies available DFD JSON weights into demo_assets/models/; optional refitting
# is available via python -m ui.prepare_demo --export-detector --drive <path>.
prepare: check-drive
	"$(PYTHON)" -m ui.prepare_demo --drive "$(DRIVE_DATA)"

# Launches the local FastAPI + browser getUserMedia real-time camera web console.
# Works across Windows, WSL2, macOS, and Linux at http://localhost:8000.
# PreviewWorker owns source/capture lifecycle; camera_pipeline and clip_pipeline
# handle per-frame analysis and rendering using the worker's existing locks.
# Act 4 offers Fast JPEG Sim for camera/uploads and async Real H.264 yuv420p
# pre-encoding for uploaded clips; the live camera path remains at 24 FPS.
ui:
	"$(PYTHON)" -m ui --model "$(MODEL)" $(UI_ARGS)

# Starts your computer webcam and extracts your live heart rate in BPM.
# Window controls: 'Mode' (or 'm') switches POS/CHROM, 'Open' (or 'o') picks a
# video file, and 'q' / ESC / [X] closes cleanly.
webcam:
	"$(PYTHON)" webcam_demo.py --model "$(MODEL)" --method "$(METHOD)" --window "$(WINDOW)"

# Plays available pre-generated lossless attacked deepfakes stored on Google Drive
# (variant_a, variant_b, variant_c, variant_d) as an interactive playlist.
# Lets you show the audience how attacked fakes display a clear ~60-80 BPM pulse.
# Window controls: '< Prev' / 'Next >' (or 'p' / 'n') switch clips live.
demo: check-drive
	"$(PYTHON)" webcam_demo.py --video "$(DRIVE_DATA)/injected_samples" --model "$(MODEL)" --method "$(METHOD)" --window "$(WINDOW)"

# Opens a 2-video comparison playlist in the live viewer:
#   [1/2] The original unmodified deepfake from dfd_dataset
#   [2/2] Its pulse-injected Variant B copy from injected_samples
# Click 'Next >' (or press 'n') during playback to compare their SNR & waveform.
compare: check-drive
	"$(PYTHON)" -c "from pathlib import Path; from webcam_demo import run_webcam_demo; d = Path(r'$(DRIVE_DATA)'); orig = next((d / 'dfd_dataset').rglob('*16_28__kitchen_still__U757192N*')); atk = d / 'injected_samples/variant_b/DFD_manipulated_sequences__DFD_manipulated_sequences__16_28__kitchen_still__U757192N_variant_b.mkv'; run_webcam_demo(video_path=[str(orig), str(atk)], model_path=r'$(MODEL)', method=r'$(METHOD)', window_sec=float('$(WINDOW)'))"

# ----------------------------------------------------------------------------
# 3. VIEWING SAVED RESULTS & PLOTS (Instant, No Re-computation)
# ----------------------------------------------------------------------------

# Reads your saved Drive experiment files (m2_results.json, m3_results.json,
# m4_results.json) and prints clean headline numbers to the terminal.
results: check-drive
	"$(PYTHON)" -c "import json; from pathlib import Path; c = Path(r'$(DRIVE_DATA)/cache'); m2 = json.loads((c / 'm2_results.json').read_text()) if (c / 'm2_results.json').is_file() else {}; m3 = json.loads((c / 'm3_results.json').read_text()) if (c / 'm3_results.json').is_file() else {}; m4 = json.loads((c / 'm4_results.json').read_text()) if (c / 'm4_results.json').is_file() else {}; print('=== DETECTOR (Step 2) ==='); [print(f'  {k}: ROC-AUC={v[\"video_roc_auc\"]:.4f} | Acc={v[\"video_accuracy\"]:.4f}') for k, v in m2.get('models', {}).items()]; print('=== ATTACK BYPASS (Step 3) ==='); [print(f'  {v}: Bypass={d[\"bypass_rate\"]*100:.1f}% | AUC {d[\"clean_video_roc_auc\"]:.4f} -> {d[\"attacked_video_roc_auc\"]:.4f} | PSNR={d[\"mean_psnr_db\"]:.2f} dB') for v, d in m3.get('variants', {}).items()]; print('=== CORNEAL STUDY (Step 4A) ==='); cs = m4.get('corneal_study', {}); cs and print(f'  Median iris={cs.get(\"median_iris_width_px\",0):.1f} px | IoU AUC={cs.get(\"iou_roc_auc\",0):.4f} | NCC AUC={cs.get(\"ncc_roc_auc\",0):.4f}'); print('=== UBFC 15s MAE (Step 1) ==='); um = m4.get('ubfc', {}).get('windows', {}).get('15s', {}).get('methods', {}); [print(f'  {alg}: {stat[\"point_estimate\"]:.2f} BPM [{stat[\"ci_low\"]:.2f}, {stat[\"ci_high\"]:.2f}]') for alg, stat in um.items()]"

# Opens the Google Drive figures folder containing the 5 saved PNG charts:
#   fig1_m1_hr_ci.png, fig2_m2_ablation.png, fig3_m3_attack_collapse.png,
#   fig4_m4_bitrate_sweep.png, fig5_m4_window_corneal.png
figures: check-drive
	"$(PYTHON)" -c "import os, subprocess, sys; p = r'$(DRIVE_DATA)/figures'; os.startfile(os.path.normpath(p)) if sys.platform.startswith('win') else subprocess.run(['xdg-open', p])"

# ----------------------------------------------------------------------------
# 4. RUNNING THE PIPELINE STEPS ON STREAMED DATA
# ----------------------------------------------------------------------------

# Step 1 (Multi-Subject): Validates Green, CHROM, and POS across all 8 UBFC
# subjects over 10s, 15s, and 30s windows with 95% confidence intervals.
# Reuses pre-extracted traces in $(DRIVE_DATA)/cache/rgb_signals (fast!).
ubfc: check-drive
	"$(PYTHON)" -c "import json; from forensics_benchmark import evaluate_ubfc_dataset; res = evaluate_ubfc_dataset(r'$(DRIVE_DATA)/ubfc_rppg', model_path=r'$(MODEL)', cache_dir='cache/ubfc_signals', rgb_cache_dir=r'$(DRIVE_DATA)/cache/rgb_signals', results_path='cache/ubfc_results.json'); print(json.dumps(res['windows'], indent=2))"

# Step 1 (Single Clip): Reuses portable v3 RGB traces from Drive for one UBFC
# recording (default CLIP=6-gt), then checks FFT heart rate against ground truth.
# On a cache miss, extracts raw AVI locally with MediaPipe refreshed every 500
# frames and writes only to the local cache/rgb_signals/ directory.
rppg-clip: check-drive
	"$(PYTHON)" -c "import json; from rppg_core import evaluate_ubfc_clip; print(json.dumps(evaluate_ubfc_clip(r'$(DRIVE_DATA)/ubfc_rppg/$(CLIP)/vid.avi', r'$(MODEL)', r'$(DRIVE_DATA)/ubfc_rppg/$(CLIP)/gtdump.xmp', rgb_cache_dir=r'$(DRIVE_DATA)/cache/rgb_signals'), indent=2))"

# Reproduce the original failing UBFC recording from the staged supplied Drive
# copy. This target reports only heart-rate MAE and writes cache/roadmap output.
stage-roadmap-data:
	"$(PYTHON)" -W error scripts/stage_roadmap_data.py

ubfc-original:
	"$(PYTHON)" -W error scripts/run_ubfc_original.py

# Step 2: Evaluates the 5-fold identity-disjoint deepfake detector across
# Coherence, Coherence+PLV, and Coherence+PLV+MultiBandPivot features.
# SVM probabilities use explicit sigmoid calibration; fold_classifiers records
# reduced calibration folds or the logistic fallback on tiny training splits.
# Reuses cached ROI signals from Drive and writes output to cache/detector_results.json.
detector: check-drive
	"$(PYTHON)" -c "from deepfake_detector import run_deepfake_detector; run_deepfake_detector(dataset_root=r'$(DRIVE_DATA)/dfd_dataset', model_path=r'$(MODEL)', cache_dir=r'$(DRIVE_DATA)/cache/m2_roi_signals', results_path=r'$(DETECTOR_RESULTS)', max_pairs=$(MAX_PAIRS), $(FFPP_ARG))"

# Step 3: Injects synthetic pulses (Variants A, B, C, D) into true-positive
# deepfake clips and measures how well they bypass the Step 2 detector.
# Defaults to MAX_CLIPS=2 for quick testing; run `make attack MAX_CLIPS=36` for full run.
# Multiplicative runs use separate outputs/ROI caches and a separate result JSON.
# Set DEFENSE_FEATURES=cache/spoof_defense/attack_features to save aligned
# counter-defense windows before purging each non-sample FFV1 video.
attack: check-drive
	"$(PYTHON)" -c "from pulse_attacker import run_pulse_attack; run_pulse_attack(dataset_root=r'$(DRIVE_DATA)/dfd_dataset', model_path=r'$(MODEL)', detector_cache_dir=r'$(DRIVE_DATA)/cache/m2_roi_signals', injected_output_dir='data/injected_samples', attack_cache_dir=r'$(ATTACK_CACHE)', results_path=r'$(ATTACK_RESULTS)', detector_max_pairs=$(MAX_PAIRS), max_clips=$(MAX_CLIPS), keep_sample_videos=$(KEEP_SAMPLE_VIDEOS), purge_after_eval=$(PURGE_ATTACKS), resume=$(ATTACK_RESUME), amplitude=$(AMPLITUDE), modulation_mode='$(MODULATION)', defense_features_dir=$(if $(strip $(DEFENSE_FEATURES)),r'$(DEFENSE_FEATURES)',None), $(FFPP_ARG))"

# Uses one frozen identity-disjoint detector baseline and identical random seeds.
# Reports bypass/AUC/PSNR on the common successful clips, with actual sample counts.
# Writes new local per-mode/comparison JSONs; temporary FFV1 videos are purged.
attack-compare: check-drive
	"$(PYTHON)" -c "import json; from pulse_attacker import benchmark_modulation_modes; result = benchmark_modulation_modes(dataset_root=r'$(DRIVE_DATA)/dfd_dataset', model_path=r'$(MODEL)', detector_cache_dir=r'$(DRIVE_DATA)/cache/m2_roi_signals', max_clips=$(COMPARE_CLIPS), amplitude=$(AMPLITUDE), detector_max_pairs=$(MAX_PAIRS), $(FFPP_ARG)); print(json.dumps(result['comparison'], indent=2))"

# Runs the saved-frozen-cohort real evaluations that were added after Step 4.2:
# all 36 TP fakes for additive-vs-multiplicative comparison, then the real DFD
# amplitude/bitrate compression curves. Requires data/step42 from stage-roadmap-data
# and the completed Step 4.2 DFD artifacts; FF++ is not involved.
roadmap-evals:
	"$(PYTHON)" -W error scripts/run_missing_roadmap_evals.py

# Step 4: Runs the full forensics benchmark locally (corneal study, H.264
# compression sweep, 10s vs 30s window sweep, UBFC CIs, and PNG plots).
# Reads cached Drive results/signals where available and writes locally to cache/ and figures/.
benchmark: check-drive
	"$(PYTHON)" -c "from forensics_benchmark import run_forensics_benchmark; run_forensics_benchmark(dataset_root=r'$(DRIVE_DATA)/dfd_dataset', ubfc_root=r'$(DRIVE_DATA)/ubfc_rppg', model_path=r'$(MODEL)', ubfc_rgb_cache_dir=r'$(DRIVE_DATA)/cache/rgb_signals', roi_cache_dir=r'$(DRIVE_DATA)/cache/m2_roi_signals', detector_results_path=r'$(DRIVE_DATA)/cache/m2_results.json', attack_results_path=r'$(BENCHMARK_ATTACK_RESULTS)', benchmark_cache_dir=r'$(BENCHMARK_CACHE)', results_path=r'$(BENCHMARK_RESULTS)', detector_max_pairs=$(MAX_PAIRS), figures_dir='figures', $(FFPP_ARG))"

# Step 4.1: Rebuild the same clean OOF baseline and paired 95% CIs only.
# Combined runs require >=20 usable matched components. Results are separate
# from the full benchmark; this does not rerun UBFC, corneal or codec sweeps.
bootstrap: check-drive
	"$(PYTHON)" -c "import json; from forensics_benchmark import run_forensics_benchmark; res = run_forensics_benchmark(dataset_root=r'$(DRIVE_DATA)/dfd_dataset', model_path=r'$(MODEL)', roi_cache_dir=r'$(DRIVE_DATA)/cache/m2_roi_signals', attack_results_path=r'$(BENCHMARK_ATTACK_RESULTS)', benchmark_cache_dir=r'$(BENCHMARK_CACHE)', results_path=r'$(BOOTSTRAP_RESULTS)', detector_max_pairs=$(MAX_PAIRS), figures_dir='figures', run_corneal=False, run_bitrate=False, run_window=False, run_ubfc=False, n_boot=1000, $(FFPP_ARG)); print(json.dumps(res['bootstraps'], indent=2))"

# Step 4.2: Compare 51-feature baseline and spoof-aware detector on clean and
# retained attacked Variants A-D. Run `make attack MAX_CLIPS=36 KEEP_SAMPLE_VIDEOS=36
# PURGE_ATTACKS=False ATTACK_RESUME=False` first (same MAX_PAIRS/FFPP_DATASET);
# rerun with ATTACK_RESUME=False if older result JSONs have no retained paths.
# Alternatively set DEFENSE_FEATURES=cache/spoof_defense/attack_features on attack
# to archive aligned windows and keep only the default sample videos.
# Paired AUC gains resample whole identity components with fixed OOF predictions.
defense: check-drive
	"$(PYTHON)" -c "import json; from spoof_defense import run_spoof_aware_benchmark; result = run_spoof_aware_benchmark(dataset_root=r'$(DRIVE_DATA)/dfd_dataset', model_path=r'$(MODEL)', roi_cache_dir=r'$(DRIVE_DATA)/cache/m2_roi_signals', attack_results_path=r'$(ATTACK_RESULTS)', results_path=r'$(SPOOF_DEFENSE_RESULTS)', figures_dir='figures', max_pairs=$(MAX_PAIRS), n_boot=$(DEFENSE_BOOTSTRAPS), ffpp_dataset_root=$(if $(strip $(FFPP_DATASET)),r'$(FFPP_DATASET)',None)); print(json.dumps({'clean': result['clean'], 'attacked': result['attacked'], 'paired_auc_gain_bootstrap': result['paired_auc_gain_bootstrap'], 'figure': result['figure']}, indent=2))"

# ----------------------------------------------------------------------------
# 5. TESTING & MAINTENANCE
# ----------------------------------------------------------------------------

# Runs all 175 offline unit and integration tests (no datasets or camera needed).
# Treats ResourceWarning and FutureWarning as errors to catch unclosed resources
# and deprecated APIs such as SVC(probability=True).
test:
	"$(PYTHON)" -W error::ResourceWarning -W error::FutureWarning -m unittest discover -s tests -v

# Exercises the worker API, camera/clip pipelines, stale-frame protection,
# WebSocket/MJPEG streams, pulse modulation, trained scoring, and real H.264 cleanup.
test-ui:
	"$(PYTHON)" -W error -m unittest tests.test_ui -v

# Focused suite: runs the 16 benchmark, corpus evaluation and demo viewer tests.
test-fast:
	"$(PYTHON)" -W error::ResourceWarning -m unittest tests/test_forensics_benchmark.py -v

# Verifies actual MP4 codec/range, aligned playback, bitrate telemetry, and
# cancellation/cleanup on Windows using imageio-ffmpeg's bundled executable.
test-h264:
	"$(PYTHON)" -W error::ResourceWarning -m unittest tests.test_ui.TestH264Stress tests.test_forensics_benchmark.TestBitrateWindowAndPlots.test_reencode_h264_landmark_cache_and_plots -v

# Cleans local temporary caches and Python bytecode inside D:\CardioBreak.
# Safe to run anytime: never modifies source files, models/, or Google Drive (G:).
clean:
	"$(PYTHON)" -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in [*pathlib.Path('.').rglob('__pycache__'), pathlib.Path('cache')]]; [p.unlink() for p in pathlib.Path('data/injected_samples').rglob('*.mkv')]"
