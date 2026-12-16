/** CardioBreak Live Forensic Lab entrypoint: lifecycle wiring, API actions, and state loop. */

import { BrowserCamera } from "./camera.js";
import { $, $$, cacheElements, delay, postJson, toast } from "./dom.js";
import {
  ensureStreamAlive,
  openFigures,
  openPreflight,
  registerOverlayActions,
  renderPreflight,
  resetAttack,
  resetDetection,
  setRunStatus,
  showCameraErrorFallback,
  showConnecting,
  showErrorFallback,
  showFallbackForAct,
  showUploadErrorFallback,
  syncPairSelects,
  updateActChrome,
  updateActOneOverlay,
  updateClipKindButtons,
  updateControlButtons,
  updateDetectLabel,
  updateDetectionCard,
  updateFigureButton,
  updateLiveAttackOverlay,
  updateLiveDetectionCard,
  updateLiveStressOverlay,
  updateMethodButtons,
  updatePairSelects,
  updatePauseLabels,
  updatePreflightDot,
  updateRunStatus,
  updateSignalReadout,
  updateSourceChrome,
  updateTargetMarker,
  updateVariantButtons,
  animateAttackScore,
  animateNumber,
} from "./overlays.js";
import { renderResults } from "./results.js";
import {
  activeCameraModeForAct,
  currentAttacked,
  currentClip,
  currentPair,
  els,
  firstPairWith,
  hasUploadedClip,
  isLiveCameraActive,
  resetClientStateDefaults,
  state,
} from "./state.js";

function releaseCameraOnUnload() {
  const hadBrowserCam = Boolean(state.browserCamera?.running);
  state.browserCamera?.stop();
  if (hadBrowserCam && navigator.sendBeacon) {
    try {
      navigator.sendBeacon("/api/camera/stop");
    } catch {
      /* ignore */
    }
  }
}

document.addEventListener("DOMContentLoaded", init);
window.addEventListener("beforeunload", releaseCameraOnUnload);
window.addEventListener("pagehide", releaseCameraOnUnload);

async function init() {
  cacheElements();
  state.browserCamera = new BrowserCamera(
    els.cameraVideo,
    els.cameraCanvas,
    (payload) => renderServerState(payload),
    () => updateControlButtons(),
  );
  registerOverlayActions({ startBrowserCamera, startOpenCVCamera });
  bindEvents();
  els.stream.addEventListener("error", () => ensureStreamAlive(true));

  try {
    await loadManifest();
  } catch (error) {
    toast("Could not load the demo manifest. Is the local server running?", "error");
    console.error(error);
  }

  updateActChrome();
  updatePairSelects();
  updateVariantButtons();
  updateClipKindButtons();
  updateMethodButtons();
  updateControlButtons();
  updateFigureButton();
  renderResults();
  showFallbackForAct();
  await pollState();

  // Reconcile stale browser-camera state left over from a reloaded/closed tab.
  if (
    state.server?.camera_started &&
    state.server?.camera_source === "browser" &&
    !state.browserCamera.running
  ) {
    try {
      const cleaned = await postJson("/api/camera/stop", {});
      renderServerState(cleaned);
    } catch {
      /* ignore */
    }
  }

  window.setInterval(() => {
    if (state.connectingCamera || state.uploading) return;
    if (
      state.browserCamera?.running &&
      !state.browserCamera.paused &&
      state.browserCamera.ws?.readyState === WebSocket.OPEN &&
      ["camera", "live_attack", "live_stress"].includes(state.server?.mode)
    ) {
      return;
    }
    pollState();
  }, 420);
}

function bindEvents() {
  const bindSegment = (attr, dataKey, handler) => {
    $$(`.segment[${attr}]`).forEach((btn) => {
      btn.addEventListener("click", () => handler(btn.dataset[dataKey]));
    });
  };

  bindSegment("data-method", "method", setMethod);
  bindSegment("data-clip-kind", "clipKind", (kind) => loadClipSource(kind));
  bindSegment("data-variant", "variant", setVariant);
  bindSegment("data-left-mode", "leftMode", setLeftMode);
  bindSegment("data-view-mode", "viewMode", setViewMode);
  bindSegment("data-amplitude", "amplitude", (val) => setAmplitude(Number(val)));
  bindSegment("data-modulation-mode", "modulationMode", setModulationMode);
  bindSegment("data-act4-view", "act4View", setAct4View);
  bindSegment("data-stress-input", "stressInput", setStressInput);
  bindSegment("data-stress-preset", "stressPreset", setStressPreset);
  bindSegment("data-stress-window", "stressWindow", (val) => setStressWindow(Number(val)));
  bindSegment("data-pulse-window", "pulseWindow", (val) => setPulseWindow(Number(val)));

  els.steps.forEach((item) => {
    item.querySelector("button").addEventListener("click", () => setAct(Number(item.dataset.step)));
  });

  els.startCamera.addEventListener("click", toggleCamera);
  els.act2CameraBtn.addEventListener("click", () => ensureLiveCameraForAct(2));
  els.simulateFakeToggle.addEventListener("click", toggleSimulateDeepfake);
  els.detectorEngine.addEventListener("change", async () => {
    try {
      renderServerState(await postJson("/api/detector-config", {
        scoring_mode: els.detectorEngine.value,
      }));
      resetDetection();
      resetAttack();
      toast("Scoring engine changed. Collecting a new ROI window.", "info");
    } catch (error) {
      els.detectorEngine.value = state.server?.detector_config?.scoring_mode || "proxy";
      toast(error.message || "Could not select scoring engine.", "error");
    }
  });
  els.stressCodec.addEventListener("change", async () => {
    state.stressCodec = els.stressCodec.value;
    if (state.stressCodec === "h264") state.stressInput = "raw";
    await pushStressConfig();
  });
  els.cameraSelect.addEventListener("change", onCameraDeviceChange);
  els.mirrorToggle.addEventListener("click", toggleMirror);
  els.useDemoClip.addEventListener("click", useDemoClip);
  els.uploadButton.addEventListener("click", () => els.videoUploadInput.click());
  els.videoUploadInput.addEventListener("change", onUploadFilePicked);
  els.uploadClearBtn.addEventListener("click", clearUploadedClip);

  // Drag-and-drop video upload onto the stage.
  let dragDepth = 0;
  els.stage.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragDepth += 1;
    els.dropOverlay.hidden = false;
  });
  els.stage.addEventListener("dragover", (e) => {
    e.preventDefault();
  });
  els.stage.addEventListener("dragleave", (e) => {
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) els.dropOverlay.hidden = true;
  });
  els.stage.addEventListener("drop", async (e) => {
    e.preventDefault();
    dragDepth = 0;
    els.dropOverlay.hidden = true;
    const file = e.dataTransfer?.files?.[0];
    if (file) await uploadVideoFile(file);
  });

  els.fallbackAction.addEventListener("click", () => {
    if (typeof state.fallbackAction === "function") state.fallbackAction();
  });
  els.fallbackSecondary.addEventListener("click", () => {
    if (typeof state.fallbackSecondaryAction === "function") state.fallbackSecondaryAction();
  });
  els.runDetection.addEventListener("click", runDetection);
  els.replayAttack.addEventListener("click", replayAttack);
  els.pause2.addEventListener("click", togglePause);
  els.pause3.addEventListener("click", togglePause);
  els.pause4.addEventListener("click", togglePause);
  els.exportSession.addEventListener("click", exportSessionReport);
  els.resultsFocusReset.addEventListener("click", () => {
    state.focusedMetric = null;
    renderResults();
  });
  els.pairSelect2.addEventListener("change", onPairChange);
  els.pairSelect3.addEventListener("change", onPairChange);

  const startBpmDrag = () => { state.draggingBpm = true; };
  const endBpmDrag = () => {
    state.draggingBpm = false;
    if (state.bpmThrottleTimer !== null) {
      window.clearTimeout(state.bpmThrottleTimer);
      state.bpmThrottleTimer = null;
    }
    pushAttackConfig();
  };
  els.targetBpmSlider.addEventListener("pointerdown", startBpmDrag);
  els.targetBpmSlider.addEventListener("mousedown", startBpmDrag);
  els.targetBpmSlider.addEventListener("touchstart", startBpmDrag, { passive: true });
  els.targetBpmSlider.addEventListener("input", () => {
    state.draggingBpm = true;
    state.targetBpm = Number(els.targetBpmSlider.value);
    els.targetBpmValue.textContent = String(state.targetBpm);
    updateTargetMarker(state.targetBpm);
    if (state.bpmThrottleTimer === null) {
      state.bpmThrottleTimer = window.setTimeout(() => {
        state.bpmThrottleTimer = null;
        pushAttackConfig(true);
      }, 120);
    }
  });
  els.targetBpmSlider.addEventListener("change", endBpmDrag);
  els.targetBpmSlider.addEventListener("pointerup", () => { state.draggingBpm = false; });
  els.targetBpmSlider.addEventListener("blur", () => { state.draggingBpm = false; });

  $("#act1-next").addEventListener("click", () => setAct(2));
  $("#act2-next").addEventListener("click", () => setAct(3));
  $("#act3-next").addEventListener("click", () => setAct(4));
  $("#back-to-attack").addEventListener("click", () => setAct(3));
  $("#restart-demo").addEventListener("click", restartDemo);
  els.openFigures.addEventListener("click", openFigures);

  $("#preflight-button").addEventListener("click", openPreflight);
  $("#preflight-close").addEventListener("click", () => els.preflightDialog.close());
  $("#preflight-done").addEventListener("click", () => els.preflightDialog.close());
  $("#figures-close").addEventListener("click", () => els.figuresDialog.close());
  $("#fullscreen-button").addEventListener("click", toggleFullscreen);

  document.addEventListener("keydown", onKeyDown);
}

async function loadManifest() {
  const response = await fetch("/api/manifest", { cache: "no-store" });
  if (!response.ok) throw new Error(`manifest ${response.status}`);
  const payload = await response.json();
  state.manifest = payload.manifest;
  state.app = payload.app;
  state.pairId = payload.manifest.default_pair || payload.manifest.pairs[0]?.id || null;
  state.variant = payload.manifest.default_variant || "b";
  updatePreflightDot();
  renderPreflight();
}

async function refreshCameraDeviceList() {
  try {
    const cams = await state.browserCamera.listCameras();
    if (cams.length <= 1) {
      els.cameraSelectWrap.hidden = true;
      return;
    }
    els.cameraSelect.innerHTML = "";
    cams.forEach((cam, idx) => {
      els.cameraSelect.add(new Option(cam.label || `Camera ${idx + 1}`, cam.deviceId));
    });
    if (state.browserCamera.deviceId) els.cameraSelect.value = state.browserCamera.deviceId;
    els.cameraSelectWrap.hidden = false;
  } catch {
    els.cameraSelectWrap.hidden = true;
  }
}

async function setAct(act) {
  if (!Number.isFinite(act) || act < 1 || act > 4) return;
  state.act = act;
  if (act === 4) {
    const liveReady = isLiveCameraActive() || hasUploadedClip();
    state.act4View = liveReady ? "stress" : "benchmarks";
  }
  updateActChrome();

  try {
    const res = await postJson("/api/act", { act });
    if (state.browserCamera?.running) {
      const nextMode = res?.state?.mode;
      state.browserCamera.setPaused(!["camera", "live_attack", "live_stress"].includes(nextMode));
    }
    if (res?.state) renderServerState(res.state);
    if (act === 4) {
      renderResults();
      if (state.act4View === "stress" && (!res?.state || res.state.mode === "idle")) {
        showFallbackForAct();
      }
    } else if (!res?.available) {
      showFallbackForAct();
    }
  } catch {
    if (act === 4) renderResults();
    else showFallbackForAct();
  }
}

async function setAct4View(view) {
  if (view !== "stress" && view !== "benchmarks") return;
  state.act4View = view;
  updateControlButtons();
  if (view === "benchmarks") {
    if (state.browserCamera?.running) {
      state.browserCamera.setPaused(true);
    } else if (isLiveCameraActive()) {
      try {
        await postJson("/api/pause", { paused: true });
      } catch {
        /* ignore */
      }
    }
    renderResults();
    return;
  }
  if (hasUploadedClip()) {
    await requestSource({ mode: "uploaded_stress" });
  } else if (isLiveCameraActive()) {
    const camSource = state.server?.camera_source || state.cameraBackend || "browser";
    if (camSource === "browser" && state.browserCamera?.running) {
      state.browserCamera.setPaused(false);
    }
    await requestSource({ mode: "live_stress", camera_source: camSource });
  } else {
    showFallbackForAct();
  }
}

async function setStressInput(inputMode) {
  if (inputMode === state.stressInput) return;
  state.stressInput = inputMode;
  updateControlButtons();
  await pushStressConfig();
}

async function setStressPreset(preset) {
  if (preset === state.stressPreset) return;
  state.stressPreset = preset;
  updateControlButtons();
  await pushStressConfig();
}

async function setStressWindow(windowSec) {
  if (windowSec === state.stressWindowSec) return;
  state.stressWindowSec = windowSec;
  updateControlButtons();
  await pushStressConfig();
}

async function pushStressConfig(quiet = false) {
  try {
    const server = await postJson("/api/stress-config", {
      preset: state.stressPreset,
      input_mode: state.stressInput,
      window_sec: state.stressWindowSec,
      codec: state.stressCodec,
    });
    renderServerState(server);
    if (!quiet) {
      toast(
        `M4 Stress · ${server.stress_config?.label || state.stressPreset} · ${state.stressWindowSec}s window`,
        "info",
      );
    }
  } catch (error) {
    state.stressCodec = state.server?.stress_config?.codec || "jpeg";
    state.stressInput = state.server?.stress_config?.input_mode || "raw";
    updateControlButtons();
    if (!quiet) toast(error.message, "error");
  }
}

async function exportSessionReport() {
  try {
    const response = await fetch("/api/session-report", { cache: "no-store" });
    if (!response.ok) throw new Error(`Export failed (${response.status})`);
    const payload = await response.json();
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "cardiobreak-session-report.json";
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    toast("Exported cardiobreak-session-report.json locally.", "info");
  } catch (error) {
    toast(error.message || "Could not export session JSON.", "error");
  }
}

async function ensureLiveCameraForAct(targetAct) {
  state.act = targetAct;
  if (targetAct === 4) state.act4View = "stress";
  updateActChrome();
  if (hasUploadedClip()) {
    await clearUploadedClip(true);
  }
  const mode = activeCameraModeForAct(targetAct);
  if (state.browserCamera?.running) {
    state.browserCamera.setPaused(false);
    await requestSource({ mode, variant: state.variant, camera_source: "browser" });
    return;
  }
  if (state.server?.camera_started && state.server?.camera_source === "opencv") {
    await requestSource({ mode, variant: state.variant, camera_source: "opencv" });
    return;
  }
  await startBrowserCamera(mode);
}

async function toggleCamera() {
  const serverMode = state.server?.mode || "idle";
  const onLiveCamMode = ["camera", "live_attack", "live_stress"].includes(serverMode);
  if (isLiveCameraActive() && onLiveCamMode) {
    await stopCamera();
  } else if (state.browserCamera?.running && !onLiveCamMode) {
    await ensureLiveCameraForAct(state.act);
  } else {
    if (hasUploadedClip()) await clearUploadedClip(true);
    await startBrowserCamera(activeCameraModeForAct());
  }
}

async function startBrowserCamera(mode = "camera") {
  if (state.connectingCamera) return;
  state.connectingCamera = true;
  els.startCamera.disabled = true;
  state.cameraBackend = "browser";
  showConnecting(
    "Requesting laptop camera",
    "Allow camera access in your browser prompt. Frames stay strictly on localhost.",
  );
  try {
    // Acquire webcam immediately inside the click gesture before any network round-trip.
    await state.browserCamera.acquireStream(state.cameraDeviceId);
    await postJson("/api/source", {
      mode,
      variant: state.variant,
      camera_source: "browser",
    });
    if (mode === "live_attack") {
      await pushAttackConfig(true);
    } else if (mode === "live_stress") {
      state.act4View = "stress";
      await pushStressConfig(true);
    }
    await state.browserCamera.startStreaming();
    await refreshCameraDeviceList();
    ensureStreamAlive();
    els.stage.dataset.mode = mode;
    toast("Laptop camera live. Hold steady ~6 seconds for BPM & M2 lock.", "info");
  } catch (error) {
    state.browserCamera.stop();
    const name = error?.name || "";
    const detail = error?.message ? ` (${error.message})` : "";
    const msg = name === "NotAllowedError"
      ? `Camera permission was denied in the browser${detail}. Allow camera access for ${window.location.origin} and retry.`
      : name === "NotReadableError" || name === "TrackStartError"
        ? `Your webcam is currently in use by another app or browser tab${detail}. Close the other tab/app and click Retry.`
        : name === "NotFoundError"
          ? `No webcam was detected by the browser${detail}.`
          : error?.message
            ? `${name ? `${name}: ` : ""}${error.message}`
            : "Could not start browser webcam.";
    toast(msg, "error");
    showCameraErrorFallback(msg);
  } finally {
    state.connectingCamera = false;
    updateControlButtons();
    window.setTimeout(() => { els.startCamera.disabled = false; }, 500);
  }
}

async function startOpenCVCamera(mode = "camera") {
  state.browserCamera.stop();
  state.cameraBackend = "opencv";
  showConnecting("Opening server OpenCV camera", "Connecting to local camera device on the Python host.");
  await requestSource({ mode, variant: state.variant, camera_source: "opencv" });
  updateControlButtons();
}

async function stopCamera() {
  state.browserCamera.stop();
  try {
    const server = await postJson("/api/camera/stop", {});
    renderServerState(server);
  } catch {
    /* ignore */
  }
  updateControlButtons();
  showFallbackForAct();
  toast("Camera stopped.", "info");
}

async function onCameraDeviceChange() {
  state.cameraDeviceId = els.cameraSelect.value;
  if (state.browserCamera?.running) {
    try {
      await state.browserCamera.start(state.cameraDeviceId);
      toast("Switched camera device.", "info");
    } catch (error) {
      toast(error.message || "Could not switch camera.", "error");
      await stopCamera();
    }
  }
}

function toggleMirror() {
  state.mirror = !state.mirror;
  if (state.browserCamera) state.browserCamera.mirror = state.mirror;
  updateControlButtons();
}

async function toggleSimulateDeepfake() {
  state.simulateDeepfake = !state.simulateDeepfake;
  updateControlButtons();
  try {
    const server = await postJson("/api/detector-config", {
      simulate_deepfake: state.simulateDeepfake,
    });
    renderServerState(server);
    toast(
      state.simulateDeepfake
        ? "Simulating deepfake on live feed — biological pulse stripped (~6s to re-score)."
        : "Returned to real live face — re-buffering biological pulse.",
      state.simulateDeepfake ? "warn" : "info",
    );
  } catch (error) {
    toast(error.message, "error");
  }
}

async function setLeftMode(leftMode) {
  if (leftMode === state.leftMode) return;
  state.leftMode = leftMode;
  updateControlButtons();
  await pushAttackConfig();
}

async function setAmplitude(amplitude) {
  if (!Number.isFinite(amplitude) || Math.abs(amplitude - state.amplitude) < 0.01) return;
  state.amplitude = amplitude;
  updateControlButtons();
  await pushAttackConfig();
}

async function setModulationMode(mode) {
  if (mode === state.modulationMode) return;
  state.modulationMode = mode;
  updateControlButtons();
  await pushAttackConfig();
}

async function setViewMode(viewMode) {
  if (viewMode === state.viewMode) return;
  state.viewMode = viewMode;
  updateControlButtons();
  await pushAttackConfig(true);
  const labels = {
    split: "Split view",
    delta: "Delta ×25 heatmap — green shows exact feathered skin mask (eyes/mouth untouched)",
    boost: "Visual 8× display preview (PSNR & detector still measure true amplitude)",
  };
  toast(labels[viewMode] || viewMode, "info");
}

async function pushAttackConfig(quiet = false) {
  try {
    const server = await postJson("/api/attack-config", {
      variant: state.variant,
      target_bpm: state.targetBpm,
      amplitude: state.amplitude,
      modulation_mode: state.modulationMode,
      left_mode: state.leftMode,
      view_mode: state.viewMode,
    });
    renderServerState(server);
    if (!quiet) {
      toast(
        `Variant ${state.variant.toUpperCase()} · ${state.modulationMode === "multiplicative" ? "Relative" : "Additive"} · amp ${state.amplitude} · ${state.targetBpm} BPM`,
        "info",
      );
    }
  } catch (error) {
    if (!quiet) toast(error.message, "error");
  }
}

async function onUploadFilePicked(event) {
  const file = event.target.files?.[0];
  try {
    if (file) await uploadVideoFile(file);
  } finally {
    event.target.value = "";
  }
}

async function uploadVideoFile(file) {
  if (!file || state.uploading) return;
  const maxBytes = Number(state.app?.max_upload_bytes || 500 * 1024 * 1024);
  const maxMb = Math.round(maxBytes / (1024 * 1024));
  const act = state.act;
  if (act === 4) {
    state.act4View = "stress";
    updateControlButtons();
  }
  state.uploading = true;
  if (state.browserCamera?.running) state.browserCamera.setPaused(true);
  showConnecting("Loading uploaded video", `Reading and uploading ${file.name} locally…`);
  try {
    if (file.size === 0) {
      throw new Error(`Selected file (${file.name}) is empty.`);
    }
    if (file.size > maxBytes) {
      const sizeMb = (file.size / (1024 * 1024)).toFixed(0);
      throw new Error(
        `${file.name} is ${sizeMb} MB, exceeding the ${maxMb} MB browser upload limit. Try a smaller .mp4/.mkv or use python -m ui.prepare_demo.`,
      );
    }
    const url = `/api/upload?filename=${encodeURIComponent(file.name)}&act=${act}`;
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
      cache: "no-store",
    });
    if (!response.ok) {
      let detail = `Upload failed (${response.status})`;
      try {
        const payload = await response.json();
        if (payload?.detail) detail = payload.detail;
      } catch {
        /* keep status text */
      }
      throw new Error(detail);
    }
    const server = await response.json();
    state.uploading = false;
    ensureStreamAlive();
    renderServerState(server);
    const warn = server.uploaded_clip?.short_warning;
    toast(warn || `Loaded ${file.name} locally across Acts 1–4.`, warn ? "warn" : "info");
  } catch (error) {
    state.uploading = false;
    const msg = error?.message || "Could not load video file.";
    toast(msg, "error");
    if (state.browserCamera?.running && !hasUploadedClip()) {
      state.browserCamera.setPaused(false);
      els.stage.dataset.mode = state.server?.mode || activeCameraModeForAct();
    } else {
      showUploadErrorFallback(msg);
    }
  } finally {
    state.uploading = false;
  }
}

async function clearUploadedClip(quiet = false) {
  try {
    const server = await postJson("/api/upload/clear", {});
    if (state.browserCamera?.running) {
      state.browserCamera.setPaused(!["camera", "live_attack", "live_stress"].includes(server.mode));
    }
    renderServerState(server);
    if (server.mode === "idle") showFallbackForAct();
    if (!quiet) toast("Cleared uploaded clip.", "info");
  } catch (error) {
    if (!quiet) toast(error.message, "error");
  }
}

async function requestSource(payload, options = {}) {
  if (state.browserCamera?.running) {
    state.browserCamera.setPaused(!["camera", "live_attack", "live_stress"].includes(payload?.mode));
  }
  try {
    const server = await postJson("/api/source", payload);
    renderServerState(server);
    return true;
  } catch (error) {
    if (!options.quiet) toast(error.message, "error");
    showFallbackForAct();
    return false;
  }
}

async function useDemoClip() {
  const pair =
    state.manifest?.pairs.find((item) => item.real?.exists) ||
    state.manifest?.pairs.find((item) => item.fake?.exists);
  if (!pair) {
    toast("No prepared demo clips — use your laptop camera or Upload video.", "warn");
    return;
  }
  state.pairId = pair.id;
  const kind = pair.real?.exists ? "real" : "fake";
  state.clipKind = kind;
  syncPairSelects();
  updateClipKindButtons();
  await loadClipSource(kind);
}

async function loadClipSource(kind, options = {}) {
  let pair = currentPair();
  if (!pair || !pair[kind]?.exists) {
    const candidate = firstPairWith(kind) || firstPairWith("fake") || firstPairWith("real");
    if (candidate) {
      state.pairId = candidate.id;
      pair = candidate;
      if (!candidate[kind]?.exists) kind = candidate.fake?.exists ? "fake" : "real";
      syncPairSelects();
    }
  }
  if (!pair || !pair[kind]?.exists) {
    showFallbackForAct();
    if (!options.quiet) toast("That clip is not in the demo pack.", "warn");
    return false;
  }
  state.clipKind = kind;
  updateClipKindButtons();
  updateDetectLabel();
  return requestSource({ mode: kind, pair_id: pair.id }, options);
}

async function loadCompareSource(variant, options = {}) {
  let pair = currentPair();
  let chosen = variant;
  if (!pair || !pair.attacked?.[chosen]?.exists) {
    pair = firstPairWith("compare") || pair;
    if (pair) {
      state.pairId = pair.id;
      chosen = pair.attacked?.[state.variant]?.exists
        ? state.variant
        : ["b", "a", "c", "d"].find((item) => pair.attacked?.[item]?.exists);
      syncPairSelects();
    }
  }
  if (!pair || !chosen || !pair.attacked?.[chosen]?.exists) {
    showFallbackForAct();
    if (!options.quiet) toast("No prepared comparison pair available.", "warn");
    return false;
  }
  state.variant = chosen;
  updateVariantButtons();
  return requestSource({ mode: "compare", pair_id: pair.id, variant: chosen }, options);
}

async function setVariant(variant) {
  state.variant = variant;
  updateVariantButtons();
  if (state.server?.mode === "compare") {
    resetAttack();
    await loadCompareSource(variant);
  } else {
    await pushAttackConfig();
  }
}

async function onPairChange(event) {
  state.pairId = event.target.value;
  syncPairSelects();
  updateVariantButtons();
  updateClipKindButtons();
  updateDetectLabel();
  if (state.act === 2) {
    resetDetection();
    await loadClipSource(state.clipKind, { quiet: true });
  } else if (state.act === 3) {
    resetAttack();
    await loadCompareSource(state.variant, { quiet: true });
  }
}

async function setMethod(method) {
  if (method !== "pos" && method !== "chrom" && method !== "green") return;
  state.method = method;
  updateMethodButtons();
  try {
    await postJson("/api/method", { method });
    toast(`${method.toUpperCase()} selected. Pulse buffer restarted.`, "info");
  } catch (error) {
    toast(error.message, "error");
  }
}

async function setPulseWindow(windowSec) {
  if (![6, 10, 15].includes(windowSec) || windowSec === state.pulseWindowSec) return;
  state.pulseWindowSec = windowSec;
  updateMethodButtons();
  try {
    const server = await postJson("/api/pulse-window", { window_sec: windowSec });
    renderServerState(server);
    toast(`Live pulse window set to ${windowSec} s (6 s warmup; M2 detector stays ${state.stressWindowSec} s).`, "info");
  } catch (error) {
    toast(error.message, "error");
  }
}

async function togglePause() {
  if (!state.server || state.server.mode === "idle") {
    toast("Start the camera or upload a video first.", "warn");
    return;
  }
  const paused = !state.server.paused;
  try {
    const server = await postJson("/api/pause", { paused });
    renderServerState(server);
    updatePauseLabels(paused);
  } catch (error) {
    toast(error.message, "error");
  }
}

async function restartDemo() {
  try {
    const response = await postJson("/api/restart", {});
    renderServerState(response.state);
  } catch {
    /* ignore */
  }
  resetClientStateDefaults();
  els.targetBpmSlider.value = "105";
  els.targetBpmValue.textContent = "105";
  syncPairSelects();
  updateVariantButtons();
  updateClipKindButtons();
  updateMethodButtons();
  updateControlButtons();
  resetDetection();
  resetAttack();
  updatePauseLabels(false);
  await setAct(1);
  toast("Demo reset. Act 1 is ready.", "info");
}

async function runDetection() {
  if (["camera", "uploaded_clip"].includes(state.server?.mode) ||
      (state.server?.mode === "clip" && state.server?.detector_config?.scoring_mode === "trained_dfd")) {
    els.stage.classList.remove("is-scanning");
    void els.stage.offsetWidth;
    els.stage.classList.add("is-scanning");
    window.setTimeout(() => els.stage.classList.remove("is-scanning"), 1250);
    updateLiveDetectionCard(state.server);
    return;
  }

  const clip = currentClip();
  if (!clip?.exists || clip.score == null) {
    toast("No cached detector score is available for this clip.", "warn");
    return;
  }
  const target = Number(clip.score);
  resetDetection();
  state.detection.revealed = true;
  els.runDetection.disabled = true;
  els.stage.classList.add("is-scanning");
  els.detectVerdict.textContent = "SCORING";
  els.clipCaption.textContent = "Cached M2 DFD score · cross-region pulse coherence";
  els.featureChips.forEach((chip) => chip.classList.remove("on"));

  await animateNumber(0, target, 1250, (value) => {
    els.detectScore.textContent = value.toFixed(2);
    els.detectFill.style.width = `${Math.min(100, value * 100)}%`;
  });
  const fake = target >= 0.65;
  els.detectCard.classList.add(fake ? "is-fake" : "is-real");
  els.detectVerdict.textContent = fake ? "FAKE" : "REAL";
  els.featureChips.forEach((chip, index) => {
    window.setTimeout(() => chip.classList.add("on"), 80 + index * 160);
  });
  window.setTimeout(() => els.stage.classList.remove("is-scanning"), 400);
  window.setTimeout(() => { els.runDetection.disabled = false; }, 400);
}

async function replayAttack() {
  if (state.server?.mode === "compare" && state.server?.detector_config?.scoring_mode === "trained_dfd") {
    updateLiveAttackOverlay(state.server);
    return;
  }
  const pair = currentPair();
  const attacked = currentAttacked();
  if (!pair || !attacked) return;
  if (state.server?.mode !== "compare" || state.server?.status === "error") {
    const loaded = await loadCompareSource(state.variant, { quiet: true });
    if (!loaded) return;
  }
  resetAttack();
  state.attack.revealed = true;
  els.replayAttack.disabled = true;
  els.attackLabelLeft.textContent = "clean score";
  els.attackLabelRight.textContent = "attacked score";

  const cleanScore = pair.fake?.score == null ? null : Number(pair.fake.score);
  const attackedScore = attacked.score == null ? null : Number(attacked.score);
  if (cleanScore != null) {
    await animateAttackScore(els.attackScoreLeft, cleanScore, 900);
    els.attackVerdictLeft.textContent = cleanScore >= 0.65 ? "FAKE" : "REAL";
    els.attackVerdictLeft.classList.toggle("is-real", cleanScore < 0.65);
  }
  await delay(220);
  if (attackedScore != null) {
    await animateAttackScore(els.attackScoreRight, attackedScore, 1100);
    const bypassed = attackedScore < 0.65;
    els.attackVerdictRight.textContent = bypassed ? "REAL" : "FAKE";
    els.attackVerdictRight.classList.toggle("is-real", bypassed);
    els.attackResult.classList.add(bypassed ? "is-bypassed" : "is-not-bypassed");
    els.bypassStamp.textContent = bypassed ? "DETECTOR BYPASSED" : "STILL CAUGHT";
  }
  els.replayAttack.disabled = false;
}

async function pollState() {
  if (state.polling) return;
  state.polling = true;
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) throw new Error(`state ${response.status}`);
    renderServerState(await response.json());
  } catch (error) {
    console.error("pollState failed:", error);
    setRunStatus("Console offline", "error");
    els.signalPill.textContent = "offline";
    els.signalPill.className = "signal-pill is-error";
  } finally {
    state.polling = false;
  }
}

function renderServerState(server) {
  if (!server) return;
  const previous = state.server;
  state.server = server;

  if (!previous && server.mode !== "idle" && Number.isFinite(server.active_act)) {
    const serverAct = Math.max(1, Math.min(4, Number(server.active_act)));
    if (server.mode === "uploaded_stress" || server.mode === "live_stress") {
      state.act4View = "stress";
    }
    if (serverAct !== state.act) {
      state.act = serverAct;
      updateActChrome();
    }
  }

  if (typeof server.simulate_deepfake === "boolean") {
    state.simulateDeepfake = server.simulate_deepfake;
  }
  if (server.attack_config) {
    if (server.attack_config.variant) state.variant = server.attack_config.variant;
    if (server.attack_config.modulation_mode) state.modulationMode = server.attack_config.modulation_mode;
    if (server.attack_config.left_mode) state.leftMode = server.attack_config.left_mode;
    if (server.attack_config.view_mode) state.viewMode = server.attack_config.view_mode;
    if (server.attack_config.amplitude != null) {
      state.amplitude = Number(server.attack_config.amplitude);
    }
    if (!state.draggingBpm && server.attack_config.target_bpm != null) {
      state.targetBpm = Math.round(Number(server.attack_config.target_bpm));
      els.targetBpmSlider.value = String(state.targetBpm);
      els.targetBpmValue.textContent = String(state.targetBpm);
    }
  }
  if (server.stress_config) {
    state.stressCodec = server.stress_config.codec || "jpeg";
    if (server.stress_config.preset) state.stressPreset = server.stress_config.preset;
    if (server.stress_config.input_mode) state.stressInput = server.stress_config.input_mode;
    if (server.stress_config.window_sec != null) {
      state.stressWindowSec = Math.round(Number(server.stress_config.window_sec));
    }
  }
  if (server.pulse_window_sec != null) {
    state.pulseWindowSec = Math.round(Number(server.pulse_window_sec));
  }
  if (["pos", "chrom", "green"].includes(server.method) && server.method !== state.method) {
    state.method = server.method;
    updateMethodButtons();
  }

  if (previous && previous.mode !== server.mode) {
    resetDetection();
    if (state.act === 3) resetAttack();
  }

  const effectiveMode = server.status === "error"
    ? "error"
    : server.status === "opening" && !state.browserCamera?.running
      ? "idle"
      : server.mode;
  els.stage.dataset.mode = effectiveMode;
  if (effectiveMode !== "idle" && effectiveMode !== "error") {
    ensureStreamAlive();
  }

  updateSignalReadout(server);
  updateRunStatus(server);
  updateSourceChrome(server);
  updateControlButtons();
  updateVariantButtons();

  if (!state.connectingCamera && !state.uploading) {
    if (server.status === "opening" && state.lastStatus !== "opening" && !state.browserCamera?.running) {
      showConnecting(
        ["camera", "live_attack", "live_stress"].includes(server.mode) ? "Opening the camera" : "Loading video",
        "Waiting for the first frame and MediaPipe Face Landmarker.",
      );
    }
    if (server.status === "error") {
      if (server.error && server.error !== state.lastErrorShown) {
        state.lastErrorShown = server.error;
        toast(server.error, "error");
      }
      if (state.lastStatus !== "error") showErrorFallback(server);
    } else if (server.status !== "opening") {
      if (server.error && server.error !== state.lastErrorShown) {
        state.lastErrorShown = server.error;
        toast(server.error, "warn");
      }
      if (server.mode === "idle") showFallbackForAct();
    }
  }

  if (state.act === 1) updateActOneOverlay(server);
  if (state.act === 2) {
    updateDetectionCard(server);
    updateLiveDetectionCard(server);
  }
  if (state.act === 3) updateLiveAttackOverlay(server);
  if (state.act === 4) {
    if (state.act4View === "stress") {
      updateLiveStressOverlay(server);
    }
    const digest = JSON.stringify(server.session_log || {});
    if (digest !== state.lastSessionDigest) {
      state.lastSessionDigest = digest;
      const hovering = els.chartTooltip && !els.chartTooltip.hidden;
      if (state.act4View === "benchmarks" && !hovering) renderResults();
    }
  }

  if (previous && previous.paused !== server.paused) {
    updatePauseLabels(Boolean(server.paused));
  }
  state.lastStatus = server.status;
}

function onKeyDown(event) {
  const tag = event.target?.tagName?.toLowerCase();
  if (tag === "input" || tag === "select" || tag === "textarea" || event.target?.isContentEditable) return;
  if (els.preflightDialog.open || els.figuresDialog.open) return;
  if (event.metaKey || event.ctrlKey || event.altKey) return;

  if (["1", "2", "3", "4"].includes(event.key)) {
    event.preventDefault();
    setAct(Number(event.key));
  } else if (event.code === "Space") {
    event.preventDefault();
    togglePause();
  } else if (event.key.toLowerCase() === "c") {
    event.preventDefault();
    toggleCamera();
  } else if (event.key.toLowerCase() === "m") {
    event.preventDefault();
    const cycle = ["pos", "chrom", "green"];
    setMethod(cycle[(cycle.indexOf(state.method) + 1) % cycle.length]);
  } else if (event.key.toLowerCase() === "f") {
    event.preventDefault();
    toggleFullscreen();
  } else if (event.key.toLowerCase() === "r") {
    event.preventDefault();
    restartDemo();
  }
}

async function toggleFullscreen() {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    toast("Fullscreen was blocked by the browser.", "warn");
  }
}
