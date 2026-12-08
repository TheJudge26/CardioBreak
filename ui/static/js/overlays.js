/** Stage overlays, control chrome synchronization, fallback cards, and preflight/figures dialogs. */

import { bpmToX, drawSpectrum, drawWave } from "./charts.js";
import { $, $$, escapeHtml, formatSignedDb } from "./dom.js";
import {
  STORY,
  activeCameraModeForAct,
  compareAvailable,
  currentClip,
  currentPair,
  els,
  isLiveCameraActive,
  state,
} from "./state.js";

let fallbackActions = {};

export function registerOverlayActions(actions) {
  fallbackActions = actions || {};
}

export function ensureStreamAlive(force = false) {
  if (!els.stream) return;
  const now = Date.now();
  if (!force && els.stream.complete && els.stream.naturalWidth > 0) return;
  if (now - state.streamRetryAt < 1200) return;
  state.streamRetryAt = now;
  els.stream.src = `/stream.mjpg?t=${now}`;
}

export function updatePairSelects() {
  const pairs = state.manifest?.pairs || [];
  const hasClips = pairs.length > 0;
  els.useDemoClip.hidden = !hasClips;
  els.pairSelect2Wrap.hidden = !hasClips;
  els.clipKindGroup.hidden = !hasClips;
  els.pairSelect3Wrap.hidden = !compareAvailable();

  for (const select of [els.pairSelect2, els.pairSelect3]) {
    if (!select) continue;
    select.innerHTML = "";
    if (!pairs.length) {
      select.add(new Option("No demo clips", ""));
      select.disabled = true;
    } else {
      select.disabled = false;
      for (const pair of pairs) {
        select.add(new Option(pair.label, pair.id));
      }
      select.value = state.pairId || pairs[0].id;
    }
  }
}

export function syncPairSelects() {
  for (const select of [els.pairSelect2, els.pairSelect3]) {
    if (select && state.pairId) select.value = state.pairId;
  }
}

export function updateVariantButtons() {
  const pair = currentPair();
  const clipCompare = state.server?.mode === "compare";
  for (const button of $$(".segment[data-variant]")) {
    const variant = button.dataset.variant;
    const available = clipCompare ? Boolean(pair?.attacked?.[variant]?.exists) : true;
    button.disabled = !available;
    button.classList.toggle("is-active", variant === state.variant);
  }
}

export function updateClipKindButtons() {
  const pair = currentPair();
  for (const button of $$(".segment[data-clip-kind]")) {
    const kind = button.dataset.clipKind;
    const available = Boolean(pair?.[kind]?.exists);
    button.disabled = !available;
    button.classList.toggle("is-active", kind === state.clipKind);
  }
}

export function updateMethodButtons() {
  for (const button of $$(".segment[data-method]")) {
    button.classList.toggle("is-active", button.dataset.method === state.method);
  }
  for (const button of $$(".segment[data-pulse-window]")) {
    button.classList.toggle("is-active", Number(button.dataset.pulseWindow) === state.pulseWindowSec);
  }
  els.methodValue.textContent = state.method.toUpperCase();
  els.methodPill.textContent = `${state.method.toUpperCase()} · ${state.pulseWindowSec} s window`;
}

export function updateControlButtons() {
  const running = isLiveCameraActive();
  const uploaded = state.server?.uploaded_clip;
  const mode = state.server?.mode || "idle";
  const detectorConfig = state.server?.detector_config || {};
  els.detectorEngineWrap.hidden = ![2, 3].includes(state.act);
  els.detectorEngine.value = detectorConfig.scoring_mode || "proxy";
  els.trainedDfdOption.disabled = detectorConfig.trained_dfd_available === false;
  els.detectorEngine.title = detectorConfig.detail || "Choose webcam proxy or the trained 51-feature DFD classifier";
  const detectorGate = Number(detectorConfig.gate ?? 0.50);
  els.liveDetectModel.textContent = detectorConfig.model || "Live physiology proxy";
  els.liveDetectGate.style.left = `${detectorGate * 100}%`;
  els.liveDetectGateLabel.textContent = `${detectorGate.toFixed(2)} ${detectorConfig.scoring_mode === "trained_dfd" ? "DFD" : "proxy"} gate`;
  els.attackModelLabel.textContent = mode === "compare" && detectorConfig.scoring_mode !== "trained_dfd"
    ? "Cached DFD scores · gate 0.65"
    : `${detectorConfig.model || "Live physiology proxy"} · gate ${detectorGate.toFixed(2)}`;

  els.uploadChip.hidden = !uploaded;
  if (uploaded) {
    els.uploadChipName.textContent = uploaded.name;
  }

  els.startCamera.classList.toggle("is-stop", running);
  els.startCameraLabel.textContent = running ? "Stop camera" : "Start camera";
  els.mirrorToggle.classList.toggle("is-on", state.mirror);

  els.simulateFakeToggle.classList.toggle("is-danger", state.simulateDeepfake);
  els.simulateFakeToggle.hidden = mode !== "camera";
  els.simFakePill.hidden = !(mode === "camera" && state.simulateDeepfake);
  els.act2CameraBtn.querySelector("span:last-child").textContent =
    running && mode === "camera" ? "Live active" : "Use live camera";

  const inClipCompare = mode === "compare";
  const inUploadedAttack = mode === "uploaded_attack";
  els.leftModeGroup.hidden = inClipCompare || inUploadedAttack;
  els.ampModeGroup.hidden = inClipCompare;
  els.modulationModeGroup.hidden = inClipCompare;
  els.liveBpmWrap.hidden = inClipCompare;
  els.viewModeGroup.hidden = inClipCompare;
  els.replayAttack.hidden = !inClipCompare || detectorConfig.scoring_mode === "trained_dfd";
  els.pairSelect3Wrap.hidden = !inClipCompare || !compareAvailable();

  $$(".segment[data-left-mode]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.leftMode === state.leftMode);
  });
  $$(".segment[data-amplitude]").forEach((btn) => {
    btn.classList.toggle("is-active", Math.abs(Number(btn.dataset.amplitude) - state.amplitude) < 0.05);
  });
  $$(".segment[data-modulation-mode]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.modulationMode === state.modulationMode);
  });
  $$(".segment[data-view-mode]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.viewMode === state.viewMode);
  });
  updateTargetMarker(state.targetBpm);

  const inStress = state.act4View === "stress";
  els.stage.dataset.act4View = state.act4View;
  $$(".segment[data-act4-view]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.act4View === state.act4View);
  });
  $$(".segment[data-stress-input]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.stressInput === state.stressInput);
  });
  $$(".segment[data-stress-preset]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.stressPreset === state.stressPreset);
  });
  $$(".segment[data-stress-window]").forEach((btn) => {
    btn.classList.toggle("is-active", Number(btn.dataset.stressWindow) === state.stressWindowSec);
  });
  $$(".segment[data-pulse-window]").forEach((btn) => {
    btn.classList.toggle("is-active", Number(btn.dataset.pulseWindow) === state.pulseWindowSec);
  });
  els.stressInputGroup.hidden = !inStress;
  els.stressPresetGroup.hidden = !inStress;
  els.stressWindowGroup.hidden = !inStress;
  els.stressCodecWrap.hidden = !inStress;
  els.stressCodecStatus.hidden = !inStress;
  els.stressCodec.value = state.stressCodec;
  els.stressH264Option.disabled = !uploaded;
  els.stressCodec.title = uploaded ? "Choose compression for this uploaded clip" : "Upload a video to enable Real H.264";
  $$(".segment[data-stress-input]").forEach((btn) => {
    btn.disabled = state.stressCodec === "h264" && btn.dataset.stressInput === "injected";
  });
  const compression = state.server?.stress_config || {};
  const codecLabel = compression.codec_label || "Fast JPEG Sim";
  els.stressCodecStatus.textContent = compression.encode_status === "encoding"
    ? `Encoding H.264 · target ${compression.target_bitrate_kbps} kbps…`
    : compression.encode_status === "error"
      ? "H.264 failed · select Fast JPEG Sim to continue"
      : compression.file_bitrate_kbps != null
        ? `${codecLabel} · target ${compression.target_bitrate_kbps} kbps · file avg ${Number(compression.file_bitrate_kbps).toFixed(0)} kbps`
        : codecLabel;
  els.pause4.hidden = !inStress;
  els.backToAttack.hidden = inStress;
  els.exportSession.hidden = inStress;
  els.openFigures.hidden = inStress;
  els.restartDemo.hidden = inStress;
  els.act4Note.hidden = inStress;
  if (els.stressLeftTag) {
    els.stressLeftTag.textContent = state.stressInput === "injected" ? "CLEAN · INJECTED" : "CLEAN INPUT · 4M";
  }
  if (els.stressRightTag) {
    els.stressRightTag.textContent = state.stressPreset === "clean"
      ? "UNCOMPRESSED · 4M"
      : `COMPRESSED · ${state.stressPreset.toUpperCase()}`;
  }
  if (els.stressRightSub) {
    els.stressRightSub.textContent = `${state.stressPreset} · ${state.stressWindowSec} s window`;
  }
}

export function updatePauseLabels(paused) {
  els.pause2Label.textContent = paused ? "Resume" : "Pause";
  els.pause3Label.textContent = paused ? "Resume" : "Pause";
  if (els.pause4Label) els.pause4Label.textContent = paused ? "Resume" : "Pause";
  $(".pause-icon", els.pause2).textContent = paused ? "▶" : "❚❚";
  $(".pause-icon", els.pause3).textContent = paused ? "▶" : "❚❚";
  if (els.pause4) $(".pause-icon", els.pause4).textContent = paused ? "▶" : "❚❚";
}

export function updateActChrome() {
  const act = state.act;
  const story = STORY[act];
  els.stage.dataset.act = String(act);
  els.stepNumber.textContent = String(act);
  els.storyEyebrow.textContent = story.eyebrow;
  els.storyTitle.textContent = story.title;
  els.storyCopy.textContent = story.copy;
  els.presenterCue.textContent = story.cue;
  els.steps.forEach((item) => {
    const step = Number(item.dataset.step);
    item.classList.toggle("is-active", step === act);
    item.classList.toggle("is-done", step < act);
  });
  els.controlSets.forEach((set) => {
    set.classList.toggle("is-active", Number(set.dataset.controls) === act);
  });
  document.body.dataset.act = String(act);
  updateVariantButtons();
  updateControlButtons();
}

export function setRunStatus(label, tone) {
  els.runStatusLabel.textContent = label;
  els.runStatus.className = `run-status ${tone === "live" ? "is-live" : tone === "warn" ? "is-warn" : tone === "error" ? "is-error" : "is-idle"}`;
}

export function updateRunStatus(server) {
  if (server.status === "error") return setRunStatus("Needs attention", "error");
  if (server.status === "opening") return setRunStatus("Opening source", "warn");
  if (server.status === "encoding") return setRunStatus("Encoding H.264", "warn");
  if (server.paused) return setRunStatus("Paused", "warn");
  if (server.mode === "camera" || server.mode === "live_attack" || server.mode === "live_stress") {
    if (server.status === "ready") {
      setRunStatus(
        server.mode === "live_stress"
          ? "M4 Stress lab"
          : (server.mode === "live_attack" ? "Live attack" : "Live"),
        "live",
      );
    } else if (server.status === "buffering") {
      setRunStatus("Measuring", "warn");
    } else if (server.status === "no_face") {
      setRunStatus("No face", "warn");
    } else {
      setRunStatus("Live", "live");
    }
    return;
  }
  if (server.mode === "uploaded_clip" || server.mode === "clip") {
    setRunStatus(server.status === "ready" ? "Video · live pulse" : "Video playback", "live");
    return;
  }
  if (server.mode === "uploaded_attack" || server.mode === "compare") {
    setRunStatus("Attack comparison", "live");
    return;
  }
  if (server.mode === "uploaded_stress") {
    setRunStatus("Compression stress", "live");
    return;
  }
  setRunStatus("Ready", "idle");
}

export function updateSignalReadout(server) {
  const bpm = server.bpm == null ? null : Number(server.bpm);
  const bpmText = bpm == null ? "--" : String(Math.round(bpm));
  els.bpmValue.textContent = bpmText;
  els.bpmFloatValue.textContent = bpmText;
  const snrText = formatSignedDb(server.snr_db);
  els.snrValue.textContent = snrText;
  els.podSnrMeta.textContent = `SNR ${snrText}`;
  els.methodValue.textContent = (server.method || state.method).toUpperCase();
  els.signalFps.textContent = server.fps ? `${Number(server.fps).toFixed(1)} fps` : "-- fps";

  const minBuf = Number(server.min_buffer_sec || 6.0);
  if (server.buffer_sec != null) {
    els.bufferValue.textContent = server.status === "buffering"
      ? `${Number(server.buffer_sec).toFixed(1)} / ${minBuf.toFixed(1)} s`
      : `${Number(server.buffer_sec).toFixed(1)} s`;
  } else {
    els.bufferValue.textContent = "0.0 s";
  }

  const pill = els.signalPill;
  pill.className = "signal-pill";
  if (server.status === "error") {
    pill.classList.add("is-error");
    pill.textContent = "error";
  } else if (server.paused) {
    pill.classList.add("is-warn");
    pill.textContent = "paused";
  } else if (server.status === "ready") {
    pill.classList.add("is-live");
    pill.textContent = "live";
  } else if (server.status === "buffering") {
    pill.classList.add("is-warn");
    pill.textContent = "measuring";
  } else if (server.status === "no_face") {
    pill.classList.add("is-warn");
    pill.textContent = "no face";
  } else {
    pill.textContent = server.mode === "idle" ? "idle" : "holding";
  }

  els.signalSource.textContent = server.source_title || "No source";
  drawWave(els.waveSidebar, server.pulse_tail, 320, 64);
  drawWave(els.waveFloat, server.pulse_tail, 320, 42);
  drawSpectrum(els.act1SpecLine, els.act1SpecArea, els.act1SpecPeak, server.spectrum, 320, 46);
  els.podPeakMeta.textContent = server.spectrum?.peak_bpm != null
    ? `Peak ${Math.round(server.spectrum.peak_bpm)} BPM`
    : "Peak --";
}

export function updateSourceChrome(server) {
  const label = server.mode === "camera"
    ? (server.camera_source === "browser" ? "LAPTOP CAMERA" : "LIVE CAMERA")
    : server.mode === "live_attack"
      ? "LIVE ATTACK"
      : server.mode === "live_stress"
        ? "M4 STRESS LAB"
        : server.mode === "uploaded_clip" || server.mode === "uploaded_attack" || server.mode === "uploaded_stress"
          ? "UPLOADED VIDEO"
          : server.mode === "clip"
            ? "DEMO CLIP"
            : server.mode === "compare"
              ? "COMPARISON"
              : "READY";
  els.sourcePillLabel.textContent = label;
  els.sourcePill.classList.toggle("is-neutral", !["camera", "live_attack", "live_stress"].includes(server.mode));
  const pulseWin = Math.round(Number(server.pulse_window_sec || state.pulseWindowSec));
  els.methodPill.textContent = `${(server.method || state.method).toUpperCase()} · ${pulseWin} s window`;
  if (state.act === 1) {
    els.act1Note.textContent = server.source_title && server.mode !== "idle"
      ? `${server.source_title}${server.source_detail ? ` · ${server.source_detail}` : ""}`
      : "Browser webcam ready · or drop a video";
  }
}

export function updateActOneOverlay(server) {
  const q = server.signal_quality || { level: "low", rois: {} };
  els.qualityPill.className = `quality-pill is-${q.level || "low"}`;
  els.qualityLabel.textContent = q.level === "good"
    ? "Signal good"
    : q.level === "fair"
      ? "Hold steady"
      : q.reason || "Low signal";
  els.roiDotFh.classList.toggle("is-ok", Boolean(q.rois?.forehead));
  els.roiDotLc.classList.toggle("is-ok", Boolean(q.rois?.left_cheek));
  els.roiDotRc.classList.toggle("is-ok", Boolean(q.rois?.right_cheek));

  const showWarning = server.status === "no_face" && ["camera", "clip", "uploaded_clip"].includes(server.mode);
  els.faceWarning.hidden = !showWarning;
  if (showWarning) {
    els.faceWarningTitle.textContent = "No face detected";
    els.faceWarningSub.textContent = "Center your face in frame and face even lighting";
  }

  const minBuf = Number(server.min_buffer_sec || 6.0);
  let message = `measuring 0.0 / ${minBuf.toFixed(1)} s`;
  if (server.status === "ready") {
    message = `live · ${(server.method || state.method).toUpperCase()} · ${server.fps ? `${Number(server.fps).toFixed(0)} fps` : "tracking"}`;
  } else if (server.status === "buffering") {
    message = `measuring ${Number(server.buffer_sec || 0).toFixed(1)} / ${minBuf.toFixed(1)} s`;
  } else if (server.status === "no_face") {
    message = "waiting for a face";
  } else if (server.status === "stale_face") {
    message = "holding last pulse";
  } else if (server.paused) {
    message = "paused";
  }
  els.bpmFloatState.textContent = message;
}

export function updateTargetMarker(bpm) {
  if (!els.act3SpecTarget) return;
  const x = bpmToX(bpm, 260).toFixed(1);
  els.act3SpecTarget.setAttribute("x1", x);
  els.act3SpecTarget.setAttribute("x2", x);
  if (els.dualTargetTag) els.dualTargetTag.textContent = `Target ${Math.round(bpm)} BPM`;
}

export function updateDetectLabel() {
  const pair = currentPair();
  const clip = currentClip();
  if (!pair || !clip) {
    els.detectClipLabel.textContent = "no clip loaded";
    return;
  }
  const kind = state.clipKind === "fake" ? "fake" : "real";
  els.detectClipLabel.textContent = `${pair.label} · ${kind}`;
  els.clipCaption.textContent = `${clip.label || (kind === "fake" ? "Deepfake clip" : "Real clip")} · ${pair.label}`;
}

export function updateRunAvailability() {
  const clip = currentClip();
  const hasScore = clip?.exists && clip?.score != null;
  const isLive = ["camera", "uploaded_clip"].includes(state.server?.mode) ||
    (state.server?.mode === "clip" && state.server?.detector_config?.scoring_mode === "trained_dfd");
  const hasLiveDetector = state.server?.detector_features?.status === "ready";

  if (isLive) {
    els.runDetection.disabled = !hasLiveDetector;
    els.runDetection.textContent = "Scan pulse";
    els.runDetection.title = hasLiveDetector
      ? "Highlight current live M2 reading"
      : "Collecting multi-ROI frames";
  } else if (hasScore) {
    els.runDetection.disabled = false;
    els.runDetection.textContent = "Run detection";
    els.runDetection.title = "";
  } else {
    els.runDetection.disabled = true;
    els.runDetection.textContent = "Run detection";
    els.runDetection.title = "Start the laptop camera or upload a video";
  }
}

export function resetDetection() {
  if (state.detection.animation) cancelAnimationFrame(state.detection.animation);
  state.detection.animation = null;
  state.detection.revealed = false;
  els.detectCard.classList.remove("is-fake", "is-real");
  els.detectScore.textContent = "0.00";
  els.detectVerdict.textContent = "READY";
  els.detectFill.style.width = "0%";
  els.featureChips.forEach((chip) => chip.classList.remove("on"));
  els.stage.classList.remove("is-scanning");
  updateDetectLabel();
  updateRunAvailability();
}

export function updateDetectionCard(server) {
  if (!state.detection.revealed) {
    els.detectVerdict.textContent = server.status === "opening" ? "LOADING" : "READY";
  }
}

export function updateLiveDetectionCard(server) {
  if (!server) return;
  const trained = server.detector_config?.scoring_mode === "trained_dfd";
  const isLiveSource = ["camera", "uploaded_clip"].includes(server.mode) || (server.mode === "clip" && trained);
  const det = server.detector_features;

  els.liveDetectCard.hidden = !isLiveSource;
  els.detectCard.hidden = isLiveSource;
  els.detectLivePill.hidden = !isLiveSource;
  els.detectCachedPill.hidden = isLiveSource;
  els.detectLivePill.textContent = trained ? "Trained DFD · 51 features" : "Live physiology proxy";

  if (!isLiveSource) {
    updateRunAvailability();
    return;
  }

  if (det && det.status === "low_signal") {
    els.liveDetectCard.classList.remove("is-fake", "is-real");
    els.liveDetectCard.classList.add("is-low");
    els.liveDetectVerdict.textContent = det.verdict ? `HOLD (${det.verdict})` : "LOW SIGNAL";
    els.liveDetectScore.textContent = det.score != null ? Number(det.score).toFixed(2) : "--";
    els.liveDetectFill.style.width = det.score != null ? `${Math.min(100, Math.max(0, Number(det.score) * 100))}%` : "0%";
    els.liveDetectStatus.textContent = server.signal_quality?.reason || "hold steady · improve lighting";
    els.clipCaption.textContent =
      "Low capture quality (motion, dark lighting, or partial face) — holding verdict instead of guessing FAKE.";
  } else if (det && det.status === "ready") {
    const scoreVal = Number(det.score ?? 0);
    const gate = Number(det.gate ?? 0.5);
    const isFake = scoreVal >= gate;
    const verdictVal = det.verdict || (isFake ? "FAKE" : "REAL");

    els.liveDetectCard.classList.remove("is-low");
    els.liveDetectCard.classList.toggle("is-fake", isFake);
    els.liveDetectCard.classList.toggle("is-real", !isFake);
    els.liveDetectScore.textContent = scoreVal.toFixed(2);
    els.liveDetectVerdict.textContent = verdictVal;
    els.liveDetectFill.style.width = `${Math.min(100, Math.max(0, scoreVal * 100))}%`;
    els.liveDetectStatus.textContent = `${det.num_rois || 3} ROIs · 1 s live update`;
    els.liveFeatureChips.forEach((chip) => chip.classList.add("on"));

    els.liveCohValue.textContent = det.coherence != null ? Number(det.coherence).toFixed(3) : "--";
    els.livePlvValue.textContent = det.plv != null ? Number(det.plv).toFixed(3) : "--";
    els.liveSpreadValue.textContent = det.bpm_spread != null ? `${Number(det.bpm_spread).toFixed(1)} BPM` : "--";
    els.liveSnrValue.textContent = formatSignedDb(det.snr_db);

    const bpms = det.roi_bpms || {};
    els.roiForeheadBpm.textContent = bpms.forehead != null ? `${Math.round(bpms.forehead)}` : "--";
    els.roiLeftBpm.textContent = bpms.left_cheek != null ? `${Math.round(bpms.left_cheek)}` : "--";
    els.roiRightBpm.textContent = bpms.right_cheek != null ? `${Math.round(bpms.right_cheek)}` : "--";

    els.clipCaption.textContent = server.simulate_deepfake
      ? "Simulated deepfake active: cardiac skin pulse stripped + decorrelated patch jitter injected."
      : trained
        ? "Trained DFD classifier · 51 CHROM features · fake probability with 0.65 UI threshold."
        : "Webcam-calibrated physiology proxy · coherence, narrowband PLV, BPM sync & SNR · 0.50 gate.";
  } else {
    const pct = Math.round(((det?.progress ?? 0) || 0) * 100);
    els.liveDetectCard.classList.remove("is-fake", "is-real", "is-low");
    els.liveDetectScore.textContent = "--";
    els.liveDetectVerdict.textContent = "BUFFERING";
    els.liveDetectFill.style.width = `${pct}%`;
    els.liveDetectStatus.textContent = `collecting 3-ROI trace… ${pct}%`;
    els.liveFeatureChips.forEach((chip) => chip.classList.remove("on"));
    els.liveCohValue.textContent = "--";
    els.livePlvValue.textContent = "--";
    els.liveSpreadValue.textContent = "--";
    els.liveSnrValue.textContent = "--";
    els.roiForeheadBpm.textContent = "--";
    els.roiLeftBpm.textContent = "--";
    els.roiRightBpm.textContent = "--";
    els.clipCaption.textContent = `Collecting forehead & cheek RGB traces (${pct}%). Hold steady ~6 seconds.`;
  }
  updateRunAvailability();
}

function animateEased(slot, duration, onProgress) {
  return new Promise((resolve) => {
    const start = performance.now();
    const tick = (now) => {
      const progress = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      onProgress(eased);
      if (progress < 1) {
        slot.animation = requestAnimationFrame(tick);
      } else {
        slot.animation = null;
        resolve();
      }
    };
    slot.animation = requestAnimationFrame(tick);
  });
}

export function animateNumber(from, to, duration, onUpdate) {
  return animateEased(state.detection, duration, (eased) => {
    onUpdate(from + (to - from) * eased);
  });
}

export function animateAttackScore(element, target, duration) {
  return animateEased(state.attack, duration, (eased) => {
    element.textContent = (target * eased).toFixed(2);
  });
}

export function resetAttack() {
  if (state.attack.animation) cancelAnimationFrame(state.attack.animation);
  state.attack.animation = null;
  state.attack.revealed = false;
  els.attackResult.classList.remove("is-bypassed", "is-not-bypassed");
  els.attackScoreLeft.textContent = "--";
  els.attackScoreRight.textContent = "--";
  els.attackVerdictLeft.textContent = "WAITING";
  els.attackVerdictRight.textContent = "WAITING";
  els.attackVerdictLeft.classList.remove("is-real");
  els.attackVerdictRight.classList.remove("is-real");
  els.bypassStamp.textContent = "MEASURING";
}

function applyAttackSideVerdict(scoreEl, verdictEl, det, bpm) {
  if (det?.status === "ready") {
    scoreEl.textContent = Number(det.score).toFixed(2);
    const bpmTag = bpm != null ? ` · ${Math.round(bpm)} BPM` : "";
    verdictEl.textContent = `${det.verdict}${bpmTag}`;
    verdictEl.classList.toggle("is-real", det.verdict === "REAL");
  } else {
    scoreEl.textContent = bpm != null ? `${Math.round(bpm)}` : "--";
    verdictEl.textContent = det?.status === "low_signal" ? "HOLD STEADY" : "MEASURING";
    verdictEl.classList.remove("is-real");
  }
}

export function updateLiveAttackOverlay(server) {
  if (!server) return;
  if (server.mode === "compare") {
    const pair = currentPair();
    els.compareLeftTag.textContent = "ORIGINAL FAKE";
    els.compareRightTag.textContent = "PULSE-INJECTED";
    els.compareLeftSub.textContent = pair?.fake?.label || "clean detector input";
    const attacked = pair?.attacked?.[state.variant];
    els.compareRightSub.textContent = `Variant ${state.variant.toUpperCase()}`;
    els.psnrPill.textContent = attacked?.psnr != null
      ? `${Number(attacked.psnr).toFixed(2)} dB · imperceptible`
      : "lossless pulse injection";
    if (els.act3SpecTarget) {
      els.act3SpecTarget.setAttribute("x1", "-10");
      els.act3SpecTarget.setAttribute("x2", "-10");
    }
    if (els.dualTargetTag) els.dualTargetTag.textContent = "Cached pair";
    els.attackFootnote.textContent = "Comparing cached original fake against pre-injected demo clip.";
    drawSpectrum(els.act3SpecLeft, null, null, server.left_spectrum, 260, 54);
    drawSpectrum(els.act3SpecRight, els.act3SpecRightArea, null, server.right_spectrum, 260, 54);
    if (server.detector_config?.scoring_mode === "trained_dfd") {
      const atk = server.live_attack || {};
      els.attackLabelLeft.textContent = "original fake";
      els.attackLabelRight.textContent = "pre-injected clip";
      applyAttackSideVerdict(els.attackScoreLeft, els.attackVerdictLeft, atk.clean_detector, server.left_bpm);
      applyAttackSideVerdict(els.attackScoreRight, els.attackVerdictRight, atk.attacked_detector, server.right_bpm);
      const ready = atk.clean_detector?.status === "ready" && atk.attacked_detector?.status === "ready";
      els.attackResult.classList.toggle("is-bypassed", ready && Boolean(atk.bypassed));
      els.attackResult.classList.toggle("is-not-bypassed", ready && !atk.bypassed);
      els.bypassStamp.textContent = ready ? (atk.bypassed ? "DETECTOR BYPASSED" : "STILL CAUGHT") : "MEASURING";
      els.attackFootnote.textContent = "Trained DFD probabilities recomputed from both clips · 0.65 UI threshold.";
    }
    return;
  }
  if (!["live_attack", "uploaded_attack"].includes(server.mode)) return;

  const atk = server.live_attack || {};
  const cfg = server.attack_config || atk;
  const variant = String(cfg.variant || state.variant).toUpperCase();
  const targetBpm = Math.round(Number(cfg.target_bpm || state.targetBpm));
  const leftMode = cfg.left_mode || state.leftMode;
  const viewMode = cfg.view_mode || state.viewMode;
  const isUploaded = server.mode === "uploaded_attack";

  if (isUploaded) {
    els.compareLeftTag.textContent = "UPLOADED VIDEO";
    els.compareLeftSub.textContent = server.uploaded_clip?.name || "unmodified input";
  } else if (leftMode === "simulated_fake") {
    els.compareLeftTag.textContent = "SIMULATED DEEPFAKE";
    els.compareLeftSub.textContent = "pulse-stripped live webcam";
  } else {
    els.compareLeftTag.textContent = "LIVE CAMERA";
    els.compareLeftSub.textContent = "unmodified webcam feed";
  }

  if (viewMode === "delta") {
    els.compareRightTag.textContent = `DELTA ×25 HEATMAP · VAR ${variant}`;
    els.compareRightSub.textContent = "|Right − Left| × 25 · eyes & mouth dark";
  } else if (viewMode === "boost") {
    els.compareRightTag.textContent = `VISUAL 8× · VAR ${variant}`;
    els.compareRightSub.textContent = `display boosted · measured amp ${cfg.amplitude ?? state.amplitude}`;
  } else {
    els.compareRightTag.textContent = `PULSE-INJECTED · VAR ${variant}`;
    els.compareRightSub.textContent = `feathered skin matte · +${targetBpm} BPM`;
  }

  if (atk.psnr_db != null) {
    const tag = viewMode === "boost"
      ? "measured PSNR (display 8×)"
      : viewMode === "delta"
        ? "measured PSNR (Δ×25 map)"
        : "imperceptible to eye";
    els.psnrPill.textContent = `${Number(atk.psnr_db).toFixed(2)} dB · ${tag}`;
  } else {
    els.psnrPill.textContent = "waiting for face landmarks…";
  }

  drawSpectrum(els.act3SpecLeft, null, null, server.left_spectrum, 260, 54);
  drawSpectrum(els.act3SpecRight, els.act3SpecRightArea, null, server.right_spectrum, 260, 54);
  updateTargetMarker(state.draggingBpm ? state.targetBpm : targetBpm);

  const cleanDet = atk.clean_detector;
  const atkDet = atk.attacked_detector;
  const leftBpm = atk.clean_bpm;
  const rightBpm = atk.attacked_bpm;

  els.attackLabelLeft.textContent = isUploaded
    ? "original"
    : leftMode === "simulated_fake"
      ? "left · sim fake"
      : "left · raw cam";
  els.attackLabelRight.textContent = `right · +${targetBpm} bpm`;

  applyAttackSideVerdict(els.attackScoreLeft, els.attackVerdictLeft, cleanDet, leftBpm);
  applyAttackSideVerdict(els.attackScoreRight, els.attackVerdictRight, atkDet, rightBpm);

  const lowSignal = cleanDet?.status === "low_signal" || atkDet?.status === "low_signal";
  const locked = !lowSignal && rightBpm != null && Math.abs(rightBpm - targetBpm) <= 8;
  const bypassed = !lowSignal && Boolean(atk.bypassed);
  els.attackResult.classList.toggle("is-bypassed", bypassed);
  els.attackResult.classList.toggle("is-not-bypassed", !bypassed && locked);

  if (lowSignal) {
    els.bypassStamp.textContent = "HOLD STEADY";
    els.attackFootnote.textContent =
      server.signal_quality?.reason || "Low capture quality — sit still and face even lighting.";
  } else if (bypassed) {
    els.bypassStamp.textContent = "DETECTOR BYPASSED";
    els.attackFootnote.textContent = `Left scored FAKE (${Number(cleanDet.score).toFixed(2)}); pulse injection locked at ${Math.round(rightBpm || targetBpm)} BPM and flipped verdict to REAL (${Number(atkDet.score).toFixed(2)}).`;
  } else if (locked) {
    els.bypassStamp.textContent = "PULSE LOCKED";
    els.attackFootnote.textContent = `Injected stream locked onto ${Math.round(rightBpm)} BPM (target ${targetBpm} BPM). Try Delta ×25 to see the feathered skin mask.`;
  } else {
    els.bypassStamp.textContent = "MEASURING";
    els.attackFootnote.textContent = "Hold steady ~6 seconds while Left and Right buffers fill. Drag Target BPM to move the spectral spike live.";
  }
}

function applyStressMeta(metaEl, det, snr, emptyText, fallbackIsReal) {
  if (det?.status === "ready") {
    const snrTag = snr != null ? `${formatSignedDb(snr)} · ` : "";
    metaEl.textContent = `${snrTag}${det.verdict} (${Number(det.score).toFixed(2)})`;
    metaEl.classList.toggle("is-real", det.verdict === "REAL");
  } else if (snr != null) {
    metaEl.textContent = `SNR ${formatSignedDb(snr)}`;
    metaEl.classList.toggle("is-real", fallbackIsReal);
  } else {
    metaEl.textContent = emptyText;
  }
}

export function updateLiveStressOverlay(server) {
  if (!server || !["live_stress", "uploaded_stress"].includes(server.mode)) return;
  const ls = server.live_stress || {};
  const scfg = server.stress_config || ls;
  const preset = scfg.preset || state.stressPreset;
  const label = scfg.label || preset;
  const inputMode = scfg.input_mode || state.stressInput;
  const winSec = Math.round(Number(scfg.window_sec || state.stressWindowSec));
  const isUploaded = server.mode === "uploaded_stress";

  els.stressLeftTag.textContent = inputMode === "injected" ? "CLEAN · INJECTED" : "CLEAN INPUT · 4M";
  els.stressLeftSub.textContent = isUploaded
    ? (server.uploaded_clip?.name || "uncompressed upload")
    : (inputMode === "injected" ? `synthetic +${state.targetBpm} BPM` : "raw live webcam");

  els.stressRightTag.textContent = preset === "clean"
    ? "UNCOMPRESSED · 4M"
    : `COMPRESSED · ${preset.toUpperCase()}`;
  els.stressRightSub.textContent = `${scfg.codec_label || "Fast JPEG Sim"} · ${label} · ${winSec} s window`;

  if (ls.psnr_db != null) {
    const qual = ls.psnr_db < 30 ? "heavy artifacts" : (ls.psnr_db < 36 ? "visible loss" : "moderate loss");
    els.stressPsnrPill.textContent = `${Number(ls.psnr_db).toFixed(1)} dB · ${qual}`;
  } else if (preset === "clean") {
    els.stressPsnrPill.textContent = "∞ dB · uncompressed reference";
  } else {
    els.stressPsnrPill.textContent = "measuring PSNR…";
  }

  drawSpectrum(els.act4SpecClean, els.act4SpecCleanArea, null, server.left_spectrum, 260, 54);
  drawSpectrum(els.act4SpecStress, null, null, server.right_spectrum, 260, 54);

  els.stressLabelLeft.textContent = inputMode === "injected" ? "clean · inj" : "clean · 4m";
  els.stressLabelRight.textContent = label.toLowerCase();

  const cleanBpm = ls.clean_bpm;
  const stressBpm = ls.stressed_bpm;
  const cleanDet = ls.clean_detector;
  const stressDet = ls.stressed_detector;

  els.stressBpmLeft.textContent = cleanBpm != null ? String(Math.round(cleanBpm)) : "--";
  applyStressMeta(els.stressMetaLeft, cleanDet, ls.clean_snr_db, "buffering…", true);

  els.stressBpmRight.textContent = stressBpm != null ? String(Math.round(stressBpm)) : "--";
  applyStressMeta(els.stressMetaRight, stressDet, ls.stressed_snr_db, "compressing…", false);

  const drop = ls.snr_drop_db;
  els.stressSnrDrop.textContent = drop != null
    ? `Δ SNR ${drop > 0 ? "-" : "+"}${Math.abs(Number(drop)).toFixed(1)} dB`
    : "Δ SNR --";

  const bpmDrift = (cleanBpm != null && stressBpm != null) ? Math.abs(cleanBpm - stressBpm) : null;
  const verdictFlipped = Boolean(
    cleanDet?.status === "ready" && stressDet?.status === "ready" && cleanDet.verdict !== stressDet.verdict,
  );
  const lost = verdictFlipped || (bpmDrift != null && bpmDrift > 12) || (drop != null && drop >= 4.5);
  const degraded = !lost && ((drop != null && drop >= 1.5) || (bpmDrift != null && bpmDrift > 5));
  const ready = cleanBpm != null && stressBpm != null;

  els.stressDock.classList.toggle("is-lost", ready && lost);
  els.stressDock.classList.toggle("is-degraded", ready && degraded);
  els.stressDock.classList.toggle("is-intact", ready && !lost && !degraded);

  if (scfg.encode_status === "encoding" || scfg.encode_status === "error") {
    els.stressStamp.textContent = scfg.encode_status === "error" ? "ENCODE FAILED" : "ENCODING";
    els.stressFootnote.textContent = scfg.encode_error ||
      "Preparing the H.264 clip in the background. Playback starts with matching frames when encoding finishes.";
    els.stressPsnrPill.textContent = "Waiting for H.264 verification…";
  } else if (!ready) {
    els.stressStamp.textContent = "MEASURING";
    els.stressFootnote.textContent =
      `Buffering clean vs ${label} (${winSec}s window). Switch presets 4M → 250k to sweep live compression collapse.`;
  } else if (lost) {
    els.stressStamp.textContent = verdictFlipped ? "VERDICT FLIPPED" : "PULSE LOST";
    els.stressFootnote.textContent =
      `${label} dropped pulse SNR by ${drop != null ? `${Number(drop).toFixed(1)} dB` : "a wide margin"} (PSNR ${ls.psnr_db ?? "--"} dB) — rPPG fidelity broke down.`;
  } else if (degraded) {
    els.stressStamp.textContent = "SIGNAL DEGRADED";
    els.stressFootnote.textContent =
      `${label} attenuated the cardiac peak (${drop != null ? `-${Number(drop).toFixed(1)} dB` : "measurable loss"}). Try 250k to push past the collapse point.`;
  } else {
    els.stressStamp.textContent = "SIGNAL INTACT";
    els.stressFootnote.textContent =
      `Cardiac peak survived ${label} cleanly (${Math.round(cleanBpm)} vs ${Math.round(stressBpm)} BPM). Step down to 500k or 250k to stress harder.`;
  }
}

export function setFallback({
  eyebrow,
  title,
  copy,
  actionLabel,
  action,
  secondaryLabel = "",
  secondaryAction = null,
  hint = "",
  hideAction = false,
}) {
  if (!els.fallback) return;
  els.fallbackEyebrow.textContent = eyebrow;
  els.fallbackTitle.textContent = title;
  els.fallbackCopy.textContent = copy;
  els.fallbackHint.textContent = hint || "";
  els.fallbackAction.hidden = hideAction || !actionLabel;
  els.fallbackAction.textContent = actionLabel || "";
  state.fallbackAction = action;
  els.fallbackSecondary.hidden = hideAction || !secondaryLabel;
  els.fallbackSecondary.textContent = secondaryLabel || "";
  state.fallbackSecondaryAction = secondaryAction;
  els.stage.dataset.mode = "idle";
}

export function showConnecting(title, copy) {
  setFallback({
    eyebrow: "Opening",
    title,
    copy,
    actionLabel: "",
    action: null,
    hint: "The preview appears as soon as the first frame is processed.",
    hideAction: true,
  });
}

export function showCameraErrorFallback(message) {
  setFallback({
    eyebrow: "Camera unavailable",
    title: "Could not access browser webcam",
    copy: message,
    actionLabel: "Retry laptop camera",
    action: () => fallbackActions.startBrowserCamera?.(activeCameraModeForAct()),
    secondaryLabel: "Try server OpenCV camera",
    secondaryAction: () => fallbackActions.startOpenCVCamera?.(activeCameraModeForAct()),
    hint: "Open http://localhost:8000 (not an untrusted LAN IP) and allow camera access, or upload any local video.",
  });
}

export function showErrorFallback(server) {
  if (state.act === 4 && state.act4View === "benchmarks") return;
  setFallback({
    eyebrow: "Preview unavailable",
    title: "Could not start preview source",
    copy: server.error || "The local preview could not start.",
    actionLabel: "Use browser laptop camera",
    action: () => fallbackActions.startBrowserCamera?.(activeCameraModeForAct()),
    secondaryLabel: "Upload local video",
    secondaryAction: () => els.videoUploadInput.click(),
    hint: "Browser webcam mode works on Windows, WSL2, macOS, and Linux without OpenCV device setup.",
  });
}

export function showUploadErrorFallback(message) {
  setFallback({
    eyebrow: "Upload failed",
    title: "Could not load video",
    copy: message || "The selected video could not be uploaded or decoded.",
    actionLabel: "Choose another video",
    action: () => els.videoUploadInput.click(),
    secondaryLabel: "Use laptop camera",
    secondaryAction: () => fallbackActions.startBrowserCamera?.(activeCameraModeForAct()),
    hint: "Supports .mp4, .mkv, .avi, and .mov up to 500 MB (e.g. dfd_dataset .mp4 or injected_samples .mkv).",
  });
}

export function showFallbackForAct() {
  if (state.uploading) return;
  if (state.act === 4 && state.act4View === "benchmarks") return;
  if (state.act === 4 && state.act4View === "stress") {
    setFallback({
      eyebrow: "Act 4 · Live Compression Stress",
      title: "Stress-test your pulse live",
      copy: "Compare your uncompressed webcam (or an injected synthetic pulse) side-by-side against 2M → 250k compression and 6–15 s windows in real time.",
      actionLabel: "Start live stress camera",
      action: () => fallbackActions.startBrowserCamera?.("live_stress"),
      secondaryLabel: "Upload video to stress-test",
      secondaryAction: () => els.videoUploadInput.click(),
      hint: "Or switch to the Benchmarks tab below to explore M1–M4 charts and your session scorecard.",
    });
    return;
  }
  if (!state.manifest?.checks) {
    setFallback({
      eyebrow: "Connecting",
      title: "Waiting for the local server",
      copy: "The console could not read its manifest yet.",
      actionLabel: "Retry",
      action: () => window.location.reload(),
      hint: "",
    });
    return;
  }
  const actSpecs = {
    1: {
      eyebrow: "Act 1 · Build",
      title: "Start with a live pulse",
      copy: "Allow your laptop webcam or drop any local video clip. BPM and live FFT spectrum lock in after six seconds.",
      actionLabel: "Start laptop camera",
      mode: "camera",
      secondaryLabel: "Upload local video",
      hint: "Tip: sit still, face even lighting, and keep forehead and cheeks unobstructed.",
    },
    2: {
      eyebrow: "Act 2 · Detect",
      title: "Live 3-ROI M2 physiology detector",
      copy: "Start your laptop camera (or upload a clip) to measure forehead & cheek coherence, narrowband PLV, and BPM sync — then toggle Simulate Deepfake to watch REAL flip to FAKE.",
      actionLabel: "Start laptop camera",
      mode: "camera",
      secondaryLabel: "Upload local video",
      hint: "Calibrated for indoor webcams with a low-signal guard against motion and dark lighting.",
    },
    3: {
      eyebrow: "Act 3 · Break",
      title: "Live Fake → Injected bypass",
      copy: "Left strips your biological pulse so the live detector flags FAKE. Right injects a feathered skin pulse (TPDF) so the spectral peak locks on and flips the verdict back to REAL.",
      actionLabel: "Start live camera attack",
      mode: "live_attack",
      secondaryLabel: "Upload video to attack",
      hint: "Switch to Delta ×25 at any time to reveal the hidden feathered skin mask.",
    },
  };
  const spec = actSpecs[state.act];
  if (!spec) return;
  setFallback({
    eyebrow: spec.eyebrow,
    title: spec.title,
    copy: spec.copy,
    actionLabel: spec.actionLabel,
    action: () => fallbackActions.startBrowserCamera?.(spec.mode),
    secondaryLabel: spec.secondaryLabel,
    secondaryAction: () => els.videoUploadInput.click(),
    hint: spec.hint,
  });
}

export function updatePreflightDot() {
  const checks = state.manifest?.checks || {};
  const values = Object.values(checks);
  const missing = values.some((item) => item.status === "missing");
  const warn = values.some((item) => item.status === "warn");
  els.preflightDot.className = `preflight-dot${missing ? " is-missing" : warn ? " is-warn" : ""}`;
}

export function renderPreflight() {
  const checks = state.manifest?.checks || {};
  const order = ["camera", "model", "metrics", "figures", "clips", "attack"];
  els.checkList.innerHTML = "";
  for (const key of order) {
    const check = checks[key];
    if (!check) continue;
    const row = document.createElement("div");
    row.className = `check-row is-${check.status}`;
    row.innerHTML = `
      <span class="check-dot"></span>
      <span class="check-copy"><strong>${escapeHtml(check.label)}</strong><span>${escapeHtml(check.detail)}</span></span>
      <span class="check-state">${escapeHtml(check.status)}</span>`;
    els.checkList.appendChild(row);
  }
  const camSupported = Boolean(state.browserCamera?.isSupported());
  const wsCheck = document.createElement("div");
  wsCheck.className = `check-row is-${camSupported ? "ready" : "warn"}`;
  wsCheck.innerHTML = `
    <span class="check-dot"></span>
    <span class="check-copy"><strong>Browser getUserMedia API</strong><span>${
      camSupported
        ? "Available in this browser tab — ready for real-time laptop webcam capture"
        : "Unavailable on this origin (open via http://localhost:8000)"
    }</span></span>
    <span class="check-state">${camSupported ? "ready" : "warn"}</span>`;
  els.checkList.appendChild(wsCheck);
}

export function openPreflight() {
  renderPreflight();
  if (typeof els.preflightDialog.showModal === "function") els.preflightDialog.showModal();
  else els.preflightDialog.setAttribute("open", "");
}

export function updateFigureButton() {
  const figures = state.manifest?.figures || [];
  const available = figures.some((figure) => figure.exists);
  els.openFigures.disabled = !available;
  els.openFigures.title = available ? "" : "No PNGs were copied; Act 4 charts render directly from metrics";
}

export function openFigures() {
  const figures = state.manifest?.figures || [];
  els.figuresGrid.innerHTML = "";
  const available = figures.filter((figure) => figure.exists);
  if (!available.length) {
    const empty = document.createElement("div");
    empty.className = "figures-empty";
    empty.textContent = "No result PNGs were copied into demo_assets/figures. Act 4 charts render directly from metrics.";
    els.figuresGrid.appendChild(empty);
  } else {
    for (const figure of available) {
      const card = document.createElement("figure");
      card.className = "figure-card";
      const img = document.createElement("img");
      img.src = `/api/figures/${encodeURIComponent(figure.id)}`;
      img.alt = figure.title;
      img.loading = "lazy";
      img.addEventListener("error", () => card.remove());
      const caption = document.createElement("figcaption");
      caption.textContent = figure.title;
      card.append(img, caption);
      els.figuresGrid.appendChild(card);
    }
  }
  if (typeof els.figuresDialog.showModal === "function") els.figuresDialog.showModal();
  else els.figuresDialog.setAttribute("open", "");
}
