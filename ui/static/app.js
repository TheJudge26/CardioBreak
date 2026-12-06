/* CardioBreak Live Forensic Lab — getUserMedia WebSocket, live FFT spectra, M2 physiology & Act 3 bypass. */

(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const STORY = {
    1: {
      eyebrow: "Act 1 · Build",
      title: "Live pulse",
      copy: "A heartbeat can be extracted from your laptop camera in real time — watch the cardiac peak emerge on the 42–180 BPM FFT spectrum.",
      cue: "“This is a real pulse measured from tiny skin-colour changes — no wearable.”",
    },
    2: {
      eyebrow: "Act 2 · Detect",
      title: "Catch the fake",
      copy: "CardioBreak checks whether forehead and cheeks share a phase-locked biological pulse. Toggle Simulate Deepfake to see a real face flip from REAL to FAKE live.",
      cue: "“A stationary real face shows synchronized forehead & cheek rhythms (REAL). Strip that pulse, and the detector flags FAKE.”",
    },
    3: {
      eyebrow: "Act 3 · Break",
      title: "Give it a pulse",
      copy: "Left strips the biological pulse (FAKE); right injects a feathered skin-matte synthetic pulse (TPDF). Switch to Delta ×25 to inspect the hidden mask.",
      cue: "“Look at the dual FFT spectrum: drag the Target BPM slider and watch the injected spike lock on while the verdict flips FAKE → REAL.”",
    },
    4: {
      eyebrow: "Act 4 · Evaluate",
      title: "Stress & scorecard",
      copy: "Stress-test your live pulse under 4M → 250k compression & 6–15 s windows, or inspect interactive M1–M4 benchmarks alongside your live session scorecard.",
      cue: "“Step compression down to 250k and watch the cardiac peak collapse — then switch to Benchmarks to compare your live session against REPORT.md.”",
    },
  };

  const state = {
    manifest: null,
    app: null,
    act: 1,
    act4View: "benchmarks",
    stressPreset: "500k",
    stressInput: "raw",
    stressWindowSec: 10,
    pulseWindowSec: 15,
    focusedMetric: null,
    lastSessionDigest: "",
    pairId: null,
    variant: "b",
    clipKind: "fake",
    method: "pos",
    simulateDeepfake: false,
    leftMode: "simulated_fake",
    viewMode: "split",
    amplitude: 1.8,
    targetBpm: 105,
    draggingBpm: false,
    bpmThrottleTimer: null,
    mirror: true,
    cameraDeviceId: "",
    cameraBackend: "browser",
    server: null,
    lastStatus: null,
    lastErrorShown: null,
    polling: false,
    connectingCamera: false,
    streamRetryAt: 0,
    detection: { revealed: false, animation: null },
    attack: { revealed: false, animation: null },
    fallbackAction: null,
    fallbackSecondaryAction: null,
  };

  const els = {};

  /* ------------------------------------------------------ BrowserCamera */

  class BrowserCamera {
    constructor(videoEl, canvasEl, onTelemetry, onStatusChange) {
      this.video = videoEl;
      this.canvas = canvasEl;
      this.ctx = canvasEl.getContext("2d", { willReadFrequently: false });
      this.onTelemetry = onTelemetry;
      this.onStatusChange = onStatusChange;
      this.stream = null;
      this.ws = null;
      this.running = false;
      this.paused = false;
      this.inFlight = false;
      this.timer = null;
      this.mirror = true;
      this.deviceId = "";
      this.captureWidth = 640;
      this.captureHeight = 360;
      this.targetIntervalMs = 52; // ~19 fps with strict 1-frame in-flight backpressure
    }

    isSupported() {
      return Boolean(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
    }

    async acquireStream(deviceId = "") {
      if (!this.isSupported()) {
        throw new Error(
          `Browser camera API unavailable on ${window.location.origin} (requires http://localhost:8000 or HTTPS).`,
        );
      }
      this.stopStreamOnly();
      this.deviceId = deviceId || this.deviceId || "";
      const videoConstraints = {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 30 },
      };
      if (this.deviceId) {
        videoConstraints.deviceId = { exact: this.deviceId };
      } else {
        videoConstraints.facingMode = "user";
      }

      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false,
        });
      } catch (err) {
        if (
          err?.name === "OverconstrainedError" ||
          err?.name === "NotFoundError" ||
          err?.name === "AbortError"
        ) {
          this.deviceId = "";
          stream = await navigator.mediaDevices.getUserMedia({
            video: true,
            audio: false,
          });
        } else {
          throw err;
        }
      }
      this.stream = stream;
      this.video.srcObject = stream;
      await this.video.play();

      const track = stream.getVideoTracks()[0];
      const settings = track?.getSettings?.() || {};
      if (settings.deviceId) this.deviceId = settings.deviceId;
      const vw = settings.width || this.video.videoWidth || 640;
      const vh = settings.height || this.video.videoHeight || 360;
      const scale = Math.min(1, 640 / Math.max(vw, 1));
      this.captureWidth = Math.max(320, Math.round(vw * scale));
      this.captureHeight = Math.max(180, Math.round(vh * scale));
      this.canvas.width = this.captureWidth;
      this.canvas.height = this.captureHeight;
    }

    async startStreaming() {
      this.running = true;
      this.paused = false;
      await this.connectWebSocket();
      this.startLoop();
      this.onStatusChange?.(true);
    }

    async start(deviceId = "") {
      await this.acquireStream(deviceId);
      await this.startStreaming();
    }

    connectWebSocket() {
      return new Promise((resolve, reject) => {
        this.closeWebSocket();
        const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
        const ws = new WebSocket(`${proto}//${window.location.host}/ws/camera`);
        ws.binaryType = "arraybuffer";
        let settled = false;

        ws.onopen = () => {
          this.ws = ws;
          this.inFlight = false;
          settled = true;
          resolve();
        };
        ws.onerror = () => {
          if (!settled) {
            settled = true;
            reject(new Error("Could not connect to the local camera WebSocket (/ws/camera)."));
          }
        };
        ws.onmessage = (event) => {
          this.inFlight = false;
          try {
            const payload = JSON.parse(event.data);
            this.onTelemetry?.(payload);
          } catch {
            /* ignore malformed payload */
          }
        };
        ws.onclose = () => {
          this.inFlight = false;
          if (this.ws === ws) this.ws = null;
          if (this.running) {
            window.setTimeout(() => {
              if (this.running && !this.ws) {
                this.connectWebSocket().catch(() => {});
              }
            }, 900);
          }
        };
      });
    }

    startLoop() {
      this.stopLoop();
      const tick = () => {
        if (!this.running) return;
        this.sendFrameIfReady();
        this.timer = window.setTimeout(tick, this.targetIntervalMs);
      };
      this.timer = window.setTimeout(tick, 30);
    }

    setPaused(paused) {
      this.paused = Boolean(paused);
    }

    sendFrameIfReady() {
      if (!this.running || this.paused || this.inFlight) return;
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
      if (!this.video || this.video.readyState < 2) return;

      const w = this.captureWidth;
      const h = this.captureHeight;
      this.ctx.save();
      if (this.mirror) {
        this.ctx.translate(w, 0);
        this.ctx.scale(-1, 1);
      }
      this.ctx.drawImage(this.video, 0, 0, w, h);
      this.ctx.restore();

      this.inFlight = true;
      // High-fidelity 0.95 JPEG over loopback preserves subtle green-channel rPPG deltas.
      this.canvas.toBlob(
        async (blob) => {
          if (!blob || !this.running || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
            this.inFlight = false;
            return;
          }
          try {
            const buffer = await blob.arrayBuffer();
            if (this.ws && this.ws.readyState === WebSocket.OPEN) {
              this.ws.send(buffer);
            } else {
              this.inFlight = false;
            }
          } catch {
            this.inFlight = false;
          }
        },
        "image/jpeg",
        0.95,
      );
    }

    stopLoop() {
      if (this.timer !== null) {
        window.clearTimeout(this.timer);
        this.timer = null;
      }
    }

    closeWebSocket() {
      if (this.ws) {
        const ws = this.ws;
        this.ws = null;
        try {
          ws.close();
        } catch {
          /* ignore */
        }
      }
      this.inFlight = false;
    }

    stopStreamOnly() {
      this.stopLoop();
      if (this.stream) {
        for (const track of this.stream.getTracks()) track.stop();
        this.stream = null;
      }
      if (this.video) this.video.srcObject = null;
    }

    stop() {
      this.running = false;
      this.paused = false;
      this.stopStreamOnly();
      this.closeWebSocket();
      this.onStatusChange?.(false);
    }

    async listCameras() {
      if (!navigator.mediaDevices?.enumerateDevices) return [];
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices.filter((dev) => dev.kind === "videoinput");
    }
  }

  let browserCamera = null;

  function releaseCameraOnUnload() {
    const hadBrowserCam = Boolean(browserCamera?.running);
    browserCamera?.stop();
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
    browserCamera = new BrowserCamera(
      els.cameraVideo,
      els.cameraCanvas,
      (payload) => renderServerState(payload),
      () => updateControlButtons(),
    );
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
    // Reconcile stale browser-camera state left over from a reloaded/closed tab
    if (
      state.server?.camera_started &&
      state.server?.camera_source === "browser" &&
      !browserCamera.running
    ) {
      try {
        const cleaned = await postJson("/api/camera/stop", {});
        renderServerState(cleaned);
      } catch {
        /* ignore */
      }
    }
    window.setInterval(() => {
      if (state.connectingCamera) return;
      if (
        browserCamera?.running &&
        !browserCamera.paused &&
        browserCamera.ws?.readyState === WebSocket.OPEN &&
        ["camera", "live_attack", "live_stress"].includes(state.server?.mode)
      ) {
        return;
      }
      pollState();
    }, 420);
  }

  function ensureStreamAlive(force = false) {
    if (!els.stream) return;
    const now = Date.now();
    if (!force && els.stream.complete && els.stream.naturalWidth > 0) return;
    if (now - state.streamRetryAt < 1200) return;
    state.streamRetryAt = now;
    els.stream.src = `/stream.mjpg?t=${now}`;
  }

  function activeCameraModeForAct(act = state.act) {
    if (act === 4) return "live_stress";
    if (act === 3) return "live_attack";
    return "camera";
  }

  function cacheElements() {
    els.stage = $("#stage");
    els.stream = $("#stream");
    els.dropOverlay = $("#drop-overlay");
    els.stepNumber = $("#step-number");
    els.runStatus = $("#run-status");
    els.runStatusLabel = $("#run-status-label");
    els.uploadChip = $("#upload-chip");
    els.uploadChipName = $("#upload-chip-name");
    els.uploadClearBtn = $("#upload-clear-btn");
    els.uploadButton = $("#upload-button");
    els.videoUploadInput = $("#video-upload-input");
    els.preflightDot = $("#preflight-dot");
    els.storyEyebrow = $("#story-eyebrow");
    els.storyTitle = $("#story-title");
    els.storyCopy = $("#story-copy");
    els.presenterCue = $("#presenter-cue");
    els.steps = $$("#steps li");
    els.controlSets = $$(".control-set");
    els.bpmValue = $("#bpm-value");
    els.snrValue = $("#snr-value");
    els.bufferValue = $("#buffer-value");
    els.methodValue = $("#method-value");
    els.signalPill = $("#signal-pill");
    els.signalSource = $("#signal-source");
    els.signalFps = $("#signal-fps");
    els.waveSidebar = $("#wave-sidebar-path");
    els.waveFloat = $("#wave-float-path");
    els.podSnrMeta = $("#pod-snr-meta");
    els.podPeakMeta = $("#pod-peak-meta");
    els.act1SpecArea = $("#act1-spec-area");
    els.act1SpecLine = $("#act1-spec-line");
    els.act1SpecPeak = $("#act1-spec-peak");
    els.qualityPill = $("#quality-pill");
    els.qualityLabel = $("#quality-label");
    els.roiDotFh = $("#roi-dot-fh");
    els.roiDotLc = $("#roi-dot-lc");
    els.roiDotRc = $("#roi-dot-rc");
    els.bpmFloatValue = $("#bpm-float-value");
    els.bpmFloatState = $("#bpm-float-state");
    els.faceWarning = $("#face-warning");
    els.faceWarningTitle = $("#face-warning-title");
    els.faceWarningSub = $("#face-warning-sub");
    els.sourcePill = $("#source-pill");
    els.sourcePillLabel = $("#source-pill-label");
    els.methodPill = $("#method-pill");
    els.fallback = $("#stage-fallback");
    els.fallbackEyebrow = $("#fallback-eyebrow");
    els.fallbackTitle = $("#fallback-title");
    els.fallbackCopy = $("#fallback-copy");
    els.fallbackHint = $("#fallback-hint");
    els.fallbackAction = $("#fallback-action");
    els.fallbackSecondary = $("#fallback-secondary");
    els.simFakePill = $("#sim-fake-pill");
    els.simulateFakeToggle = $("#simulate-fake-toggle");
    els.detectCard = $("#detect-card");
    els.detectScore = $("#detect-score");
    els.detectVerdict = $("#detect-verdict");
    els.detectFill = $("#detect-fill");
    els.detectClipLabel = $("#detect-clip-label");
    els.liveDetectCard = $("#live-detect-card");
    els.liveDetectScore = $("#live-detect-score");
    els.liveDetectVerdict = $("#live-detect-verdict");
    els.liveDetectFill = $("#live-detect-fill");
    els.liveDetectStatus = $("#live-detect-status");
    els.liveCohValue = $("#live-coh-value");
    els.livePlvValue = $("#live-plv-value");
    els.liveSpreadValue = $("#live-spread-value");
    els.liveSnrValue = $("#live-snr-value");
    els.roiForeheadBpm = $("#roi-forehead-bpm");
    els.roiLeftBpm = $("#roi-left-bpm");
    els.roiRightBpm = $("#roi-right-bpm");
    els.clipCaption = $("#clip-caption");
    els.featureChips = $$("#feature-chips span");
    els.liveFeatureChips = $$("#live-feature-chips span");
    els.detectLivePill = $("#detect-live-pill");
    els.detectCachedPill = $("#detect-cached-pill");
    els.pairSelect2Wrap = $("#pair-select-2-wrap");
    els.pairSelect2 = $("#pair-select-2");
    els.clipKindGroup = $("#clip-kind-group");
    els.pairSelect3Wrap = $("#pair-select-3-wrap");
    els.pairSelect3 = $("#pair-select-3");
    els.compareLeftTag = $("#compare-left-tag");
    els.compareRightTag = $("#compare-right-tag");
    els.compareLeftSub = $("#compare-left-sub");
    els.compareRightSub = $("#compare-right-sub");
    els.psnrPill = $("#psnr-pill");
    els.attackResult = $("#attack-result");
    els.attackLabelLeft = $("#attack-label-left");
    els.attackLabelRight = $("#attack-label-right");
    els.attackScoreLeft = $("#attack-score-left");
    els.attackScoreRight = $("#attack-score-right");
    els.attackVerdictLeft = $("#attack-verdict-left");
    els.attackVerdictRight = $("#attack-verdict-right");
    els.bypassStamp = $("#bypass-stamp");
    els.attackFootnote = $("#attack-footnote");
    els.act3SpecLeft = $("#act3-spec-left");
    els.act3SpecRight = $("#act3-spec-right");
    els.act3SpecRightArea = $("#act3-spec-right-area");
    els.act3SpecTarget = $("#act3-spec-target");
    els.dualTargetTag = $("#dual-target-tag");
    els.leftModeGroup = $("#left-mode-group");
    els.viewModeGroup = $("#view-mode-group");
    els.ampModeGroup = $("#amp-mode-group");
    els.targetBpmSlider = $("#target-bpm-slider");
    els.targetBpmValue = $("#target-bpm-value");
    els.liveBpmWrap = $("#live-bpm-wrap");
    els.stressLeftTag = $("#stress-left-tag");
    els.stressLeftSub = $("#stress-left-sub");
    els.stressRightTag = $("#stress-right-tag");
    els.stressRightSub = $("#stress-right-sub");
    els.stressPsnrPill = $("#stress-psnr-pill");
    els.stressDock = $("#stress-dock");
    els.stressLabelLeft = $("#stress-label-left");
    els.stressBpmLeft = $("#stress-bpm-left");
    els.stressMetaLeft = $("#stress-meta-left");
    els.stressLabelRight = $("#stress-label-right");
    els.stressBpmRight = $("#stress-bpm-right");
    els.stressMetaRight = $("#stress-meta-right");
    els.stressSnrDrop = $("#stress-snr-drop");
    els.stressStamp = $("#stress-stamp");
    els.stressFootnote = $("#stress-footnote");
    els.act4SpecClean = $("#act4-spec-clean");
    els.act4SpecCleanArea = $("#act4-spec-clean-area");
    els.act4SpecStress = $("#act4-spec-stress");
    els.stressInputGroup = $("#stress-input-group");
    els.stressPresetGroup = $("#stress-preset-group");
    els.stressWindowGroup = $("#stress-window-group");
    els.pause4 = $("#pause-4");
    els.pause4Label = $("#pause-4-label");
    els.backToAttack = $("#back-to-attack");
    els.exportSession = $("#export-session");
    els.restartDemo = $("#restart-demo");
    els.resultsBadge = $("#results-badge");
    els.resultsFocusReset = $("#results-focus-reset");
    els.sessionStrip = $("#session-strip");
    els.resultsChartsOverview = $("#results-charts-overview");
    els.resultsDetail = $("#results-detail");
    els.detailTag = $("#detail-tag");
    els.detailTitle = $("#detail-title");
    els.detailSubtitle = $("#detail-subtitle");
    els.chartDetail = $("#chart-detail");
    els.chartDetailLegend = $("#chart-detail-legend");
    els.detailSideCard = $("#detail-side-card");
    els.chartTooltip = $("#chart-tooltip");
    els.resultsStage = $("#results-stage");
    els.resultsCards = $("#results-cards");
    els.chartM2 = $("#chart-m2");
    els.chartM3 = $("#chart-m3");
    els.chartM4 = $("#chart-m4");
    els.chartM4Legend = $("#chart-m4-legend");
    els.metricsSource = $("#metrics-source");
    els.act1Note = $("#act1-note");
    els.act4Note = $("#act4-note");
    els.startCamera = $("#start-camera");
    els.startCameraLabel = $("#start-camera-label");
    els.act2CameraBtn = $("#act2-camera-btn");
    els.cameraSelectWrap = $("#camera-select-wrap");
    els.cameraSelect = $("#camera-select");
    els.mirrorToggle = $("#mirror-toggle");
    els.useDemoClip = $("#use-demo-clip");
    els.pause2 = $("#pause-2");
    els.pause3 = $("#pause-3");
    els.pause2Label = $("#pause-2-label");
    els.pause3Label = $("#pause-3-label");
    els.runDetection = $("#run-detection");
    els.replayAttack = $("#replay-attack");
    els.openFigures = $("#open-figures");
    els.preflightDialog = $("#preflight-dialog");
    els.checkList = $("#check-list");
    els.figuresDialog = $("#figures-dialog");
    els.figuresGrid = $("#figures-grid");
    els.toastStack = $("#toast-stack");
    els.cameraVideo = $("#camera-video");
    els.cameraCanvas = $("#camera-canvas");
  }

  function bindEvents() {
    $$(".segment[data-method]").forEach((btn) => {
      btn.addEventListener("click", () => setMethod(btn.dataset.method));
    });
    $$(".segment[data-clip-kind]").forEach((btn) => {
      btn.addEventListener("click", () => loadClipSource(btn.dataset.clipKind));
    });
    $$(".segment[data-variant]").forEach((btn) => {
      btn.addEventListener("click", () => setVariant(btn.dataset.variant));
    });
    $$(".segment[data-left-mode]").forEach((btn) => {
      btn.addEventListener("click", () => setLeftMode(btn.dataset.leftMode));
    });
    $$(".segment[data-view-mode]").forEach((btn) => {
      btn.addEventListener("click", () => setViewMode(btn.dataset.viewMode));
    });
    $$(".segment[data-amplitude]").forEach((btn) => {
      btn.addEventListener("click", () => setAmplitude(Number(btn.dataset.amplitude)));
    });
    $$(".segment[data-act4-view]").forEach((btn) => {
      btn.addEventListener("click", () => setAct4View(btn.dataset.act4View));
    });
    $$(".segment[data-stress-input]").forEach((btn) => {
      btn.addEventListener("click", () => setStressInput(btn.dataset.stressInput));
    });
    $$(".segment[data-stress-preset]").forEach((btn) => {
      btn.addEventListener("click", () => setStressPreset(btn.dataset.stressPreset));
    });
    $$(".segment[data-stress-window]").forEach((btn) => {
      btn.addEventListener("click", () => setStressWindow(Number(btn.dataset.stressWindow)));
    });
    $$(".segment[data-pulse-window]").forEach((btn) => {
      btn.addEventListener("click", () => setPulseWindow(Number(btn.dataset.pulseWindow)));
    });
    els.steps.forEach((item) => {
      item.querySelector("button").addEventListener("click", () => setAct(Number(item.dataset.step)));
    });

    els.startCamera.addEventListener("click", toggleCamera);
    els.act2CameraBtn.addEventListener("click", () => ensureLiveCameraForAct(2));
    els.simulateFakeToggle.addEventListener("click", toggleSimulateDeepfake);
    els.cameraSelect.addEventListener("change", onCameraDeviceChange);
    els.mirrorToggle.addEventListener("click", toggleMirror);
    els.useDemoClip.addEventListener("click", useDemoClip);
    els.uploadButton.addEventListener("click", () => els.videoUploadInput.click());
    els.videoUploadInput.addEventListener("change", onUploadFilePicked);
    els.uploadClearBtn.addEventListener("click", clearUploadedClip);

    // Drag-and-drop video upload onto the stage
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

  /* ------------------------------------------------------------ manifest */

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

  function currentPair() {
    if (!state.manifest) return null;
    return state.manifest.pairs.find((pair) => pair.id === state.pairId) || state.manifest.pairs[0] || null;
  }

  function currentClip() {
    const pair = currentPair();
    return pair ? pair[state.clipKind] : null;
  }

  function currentAttacked() {
    const pair = currentPair();
    return pair ? pair.attacked?.[state.variant] : null;
  }

  function clipsAvailable() {
    return Boolean(state.manifest?.pairs?.some((pair) => pair.has_fake || pair.has_real));
  }

  function compareAvailable() {
    return Boolean(state.manifest?.pairs?.some((pair) => pair.has_compare));
  }

  function isLiveCameraActive() {
    return Boolean(
      browserCamera?.running ||
      (state.server?.camera_started && ["camera", "live_attack", "live_stress"].includes(state.server?.mode)),
    );
  }

  function hasUploadedClip() {
    return Boolean(state.server?.uploaded_clip);
  }

  function firstPairWith(kind) {
    const pairs = state.manifest?.pairs || [];
    if (kind === "fake" || kind === "real") {
      return pairs.find((pair) => pair[kind]?.exists) || null;
    }
    if (kind === "compare") {
      return pairs.find((pair) => pair.has_compare) || null;
    }
    return null;
  }

  function updatePairSelects() {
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

  function syncPairSelects() {
    for (const select of [els.pairSelect2, els.pairSelect3]) {
      if (select && state.pairId) select.value = state.pairId;
    }
  }

  function updateVariantButtons() {
    const pair = currentPair();
    const clipCompare = state.server?.mode === "compare";
    for (const button of $$(".segment[data-variant]")) {
      const variant = button.dataset.variant;
      const available = clipCompare ? Boolean(pair?.attacked?.[variant]?.exists) : true;
      button.disabled = !available;
      button.classList.toggle("is-active", variant === state.variant);
    }
  }

  function updateClipKindButtons() {
    const pair = currentPair();
    for (const button of $$(".segment[data-clip-kind]")) {
      const kind = button.dataset.clipKind;
      const available = Boolean(pair?.[kind]?.exists);
      button.disabled = !available;
      button.classList.toggle("is-active", kind === state.clipKind);
    }
  }

  function updateMethodButtons() {
    for (const button of $$(".segment[data-method]")) {
      button.classList.toggle("is-active", button.dataset.method === state.method);
    }
    for (const button of $$(".segment[data-pulse-window]")) {
      button.classList.toggle("is-active", Number(button.dataset.pulseWindow) === state.pulseWindowSec);
    }
    els.methodValue.textContent = state.method.toUpperCase();
    els.methodPill.textContent = `${state.method.toUpperCase()} · ${state.pulseWindowSec} s window`;
  }

  function updateControlButtons() {
    const running = isLiveCameraActive();
    const uploaded = state.server?.uploaded_clip;
    const mode = state.server?.mode || "idle";

    els.uploadChip.hidden = !uploaded;
    if (uploaded) {
      els.uploadChipName.textContent = uploaded.name;
    }

    els.startCamera.classList.toggle("is-stop", running);
    els.startCameraLabel.textContent = running ? "Stop camera" : "Start camera";
    els.mirrorToggle.classList.toggle("is-on", state.mirror);

    // Act 2 Simulate Deepfake toggle
    els.simulateFakeToggle.classList.toggle("is-danger", state.simulateDeepfake);
    els.simulateFakeToggle.hidden = mode !== "camera";
    els.simFakePill.hidden = !(mode === "camera" && state.simulateDeepfake);
    els.act2CameraBtn.querySelector("span:last-child").textContent =
      running && mode === "camera" ? "Live active" : "Use live camera";

    // Act 3 controls
    const inClipCompare = mode === "compare";
    const inUploadedAttack = mode === "uploaded_attack";
    els.leftModeGroup.hidden = inClipCompare || inUploadedAttack;
    els.ampModeGroup.hidden = inClipCompare;
    els.liveBpmWrap.hidden = inClipCompare;
    els.viewModeGroup.hidden = inClipCompare;
    els.replayAttack.hidden = !inClipCompare;
    els.pairSelect3Wrap.hidden = !inClipCompare || !compareAvailable();

    $$(".segment[data-left-mode]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.leftMode === state.leftMode);
    });
    $$(".segment[data-amplitude]").forEach((btn) => {
      btn.classList.toggle("is-active", Math.abs(Number(btn.dataset.amplitude) - state.amplitude) < 0.05);
    });
    $$(".segment[data-view-mode]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.viewMode === state.viewMode);
    });
    updateTargetMarker(state.targetBpm);

    // Act 4 controls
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

  async function refreshCameraDeviceList() {
    try {
      const cams = await browserCamera.listCameras();
      if (cams.length <= 1) {
        els.cameraSelectWrap.hidden = true;
        return;
      }
      els.cameraSelect.innerHTML = "";
      cams.forEach((cam, idx) => {
        els.cameraSelect.add(new Option(cam.label || `Camera ${idx + 1}`, cam.deviceId));
      });
      if (browserCamera.deviceId) els.cameraSelect.value = browserCamera.deviceId;
      els.cameraSelectWrap.hidden = false;
    } catch {
      els.cameraSelectWrap.hidden = true;
    }
  }

  /* ---------------------------------------------------------------- acts */

  function updateActChrome() {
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
      if (browserCamera?.running) {
        const nextMode = res?.state?.mode;
        browserCamera.setPaused(!["camera", "live_attack", "live_stress"].includes(nextMode));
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
      if (browserCamera?.running) {
        browserCamera.setPaused(true);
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
      if (camSource === "browser" && browserCamera?.running) {
        browserCamera.setPaused(false);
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
      });
      renderServerState(server);
      if (!quiet) {
        toast(
          `M4 Stress · ${server.stress_config?.label || state.stressPreset} · ${state.stressWindowSec}s window`,
          "info",
        );
      }
    } catch (error) {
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
    if (browserCamera?.running) {
      browserCamera.setPaused(false);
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
    } else if (browserCamera?.running && !onLiveCamMode) {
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
      await browserCamera.acquireStream(state.cameraDeviceId);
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
      await browserCamera.startStreaming();
      await refreshCameraDeviceList();
      ensureStreamAlive();
      els.stage.dataset.mode = mode;
      toast("Laptop camera live. Hold steady ~6 seconds for BPM & M2 lock.", "info");
    } catch (error) {
      browserCamera.stop();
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
    browserCamera.stop();
    state.cameraBackend = "opencv";
    showConnecting("Opening server OpenCV camera", "Connecting to local camera device on the Python host.");
    await requestSource({ mode, variant: state.variant, camera_source: "opencv" });
    updateControlButtons();
  }

  async function stopCamera() {
    browserCamera.stop();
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
    if (browserCamera?.running) {
      try {
        await browserCamera.start(state.cameraDeviceId);
        toast("Switched camera device.", "info");
      } catch (error) {
        toast(error.message || "Could not switch camera.", "error");
        await stopCamera();
      }
    }
  }

  function toggleMirror() {
    state.mirror = !state.mirror;
    if (browserCamera) browserCamera.mirror = state.mirror;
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
        left_mode: state.leftMode,
        view_mode: state.viewMode,
      });
      renderServerState(server);
      if (!quiet) {
        toast(
          `Variant ${state.variant.toUpperCase()} · amp ${state.amplitude} · ${state.targetBpm} BPM`,
          "info",
        );
      }
    } catch (error) {
      if (!quiet) toast(error.message, "error");
    }
  }

  /* ------------------------------------------------------ local video upload */

  async function onUploadFilePicked(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) await uploadVideoFile(file);
  }

  async function uploadVideoFile(file) {
    const act = state.act;
    if (act === 4) {
      state.act4View = "stress";
      updateControlButtons();
    }
    if (browserCamera?.running) browserCamera.setPaused(true);
    showConnecting("Loading uploaded video", `Analyzing ${file.name} locally on localhost…`);
    try {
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
      ensureStreamAlive();
      renderServerState(server);
      const warn = server.uploaded_clip?.short_warning;
      toast(warn || `Loaded ${file.name} locally across Acts 1–4.`, warn ? "warn" : "info");
    } catch (error) {
      toast(error.message || "Could not load video file.", "error");
      if (browserCamera?.running && !hasUploadedClip()) {
        browserCamera.setPaused(false);
        els.stage.dataset.mode = state.server?.mode || activeCameraModeForAct();
      } else {
        showFallbackForAct();
      }
    }
  }

  async function clearUploadedClip(quiet = false) {
    try {
      const server = await postJson("/api/upload/clear", {});
      if (browserCamera?.running) {
        browserCamera.setPaused(!["camera", "live_attack", "live_stress"].includes(server.mode));
      }
      renderServerState(server);
      if (server.mode === "idle") showFallbackForAct();
      if (!quiet) toast("Cleared uploaded clip.", "info");
    } catch (error) {
      if (!quiet) toast(error.message, "error");
    }
  }

  async function requestSource(payload, options = {}) {
    if (browserCamera?.running) {
      browserCamera.setPaused(!["camera", "live_attack", "live_stress"].includes(payload?.mode));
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
          : ["b", "a", "c"].find((item) => pair.attacked?.[item]?.exists);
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
    if (method !== "pos" && method !== "chrom") return;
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

  function updatePauseLabels(paused) {
    els.pause2Label.textContent = paused ? "Resume" : "Pause";
    els.pause3Label.textContent = paused ? "Resume" : "Pause";
    if (els.pause4Label) els.pause4Label.textContent = paused ? "Resume" : "Pause";
    $(".pause-icon", els.pause2).textContent = paused ? "▶" : "❚❚";
    $(".pause-icon", els.pause3).textContent = paused ? "▶" : "❚❚";
    if (els.pause4) $(".pause-icon", els.pause4).textContent = paused ? "▶" : "❚❚";
  }

  async function restartDemo() {
    try {
      const response = await postJson("/api/restart", {});
      renderServerState(response.state);
    } catch {
      /* ignore */
    }
    state.pairId = state.manifest?.default_pair || state.manifest?.pairs[0]?.id || null;
    state.variant = state.manifest?.default_variant || "b";
    state.clipKind = "fake";
    state.method = "pos";
    state.simulateDeepfake = false;
    state.leftMode = "simulated_fake";
    state.viewMode = "split";
    state.amplitude = 1.8;
    state.targetBpm = 105;
    state.stressPreset = "500k";
    state.stressInput = "raw";
    state.stressWindowSec = 10;
    state.pulseWindowSec = 15;
    state.focusedMetric = null;
    state.act4View = "benchmarks";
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

  /* ---------------------------------------------------------- server state */

  async function pollState() {
    if (state.polling) return;
    state.polling = true;
    try {
      const response = await fetch("/api/state", { cache: "no-store" });
      if (!response.ok) throw new Error(`state ${response.status}`);
      renderServerState(await response.json());
    } catch {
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
      if (server.stress_config.preset) state.stressPreset = server.stress_config.preset;
      if (server.stress_config.input_mode) state.stressInput = server.stress_config.input_mode;
      if (server.stress_config.window_sec != null) {
        state.stressWindowSec = Math.round(Number(server.stress_config.window_sec));
      }
    }
    if (server.pulse_window_sec != null) {
      state.pulseWindowSec = Math.round(Number(server.pulse_window_sec));
    }

    if (previous && previous.mode !== server.mode) {
      resetDetection();
      if (state.act === 3) resetAttack();
    }

    const effectiveMode = server.status === "error"
      ? "error"
      : server.status === "opening" && !browserCamera?.running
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

    if (!state.connectingCamera) {
      if (server.status === "opening" && state.lastStatus !== "opening" && !browserCamera?.running) {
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

  function updateRunStatus(server) {
    if (server.status === "error") return setRunStatus("Needs attention", "error");
    if (server.status === "opening") return setRunStatus("Opening source", "warn");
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

  function setRunStatus(label, tone) {
    els.runStatusLabel.textContent = label;
    els.runStatus.className = `run-status ${tone === "live" ? "is-live" : tone === "warn" ? "is-warn" : tone === "error" ? "is-error" : "is-idle"}`;
  }

  function updateSignalReadout(server) {
    const bpm = server.bpm == null ? null : Number(server.bpm);
    const snr = server.snr_db == null ? null : Number(server.snr_db);
    const bpmText = bpm == null ? "--" : String(Math.round(bpm));
    els.bpmValue.textContent = bpmText;
    els.bpmFloatValue.textContent = bpmText;
    const snrText = snr == null ? "--" : `${snr >= 0 ? "+" : ""}${snr.toFixed(1)} dB`;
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

  function updateSourceChrome(server) {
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

  /* --------------------------------------------------------------- act 1 */

  function updateActOneOverlay(server) {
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

  function drawWave(path, values, width, height) {
    if (!path) return;
    const list = Array.isArray(values) ? values.map(Number).filter(Number.isFinite) : [];
    if (list.length < 2) {
      path.setAttribute("d", `M0 ${height / 2}H${width}`);
      return;
    }
    const max = Math.max(...list.map((value) => Math.abs(value)), 1e-6);
    const points = list.map((value, index) => {
      const x = (index / (list.length - 1)) * width;
      const y = height / 2 - (value / max) * (height / 2 - 4);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    path.setAttribute("d", `M${points.join("L")}`);
  }

  function bpmToX(bpm, width) {
    const clamped = Math.max(42, Math.min(180, Number(bpm) || 42));
    return ((clamped - 42) / (180 - 42)) * width;
  }

  function drawSpectrum(linePath, areaPath, peakLine, spec, width, height) {
    if (!linePath) return;
    const powers = Array.isArray(spec?.power) ? spec.power.map(Number) : [];
    const baseY = height - 2;
    if (powers.length < 2 || powers.every((v) => !Number.isFinite(v) || v <= 0)) {
      linePath.setAttribute("d", `M0 ${baseY}H${width}`);
      if (areaPath) areaPath.setAttribute("d", `M0 ${baseY}H${width}`);
      if (peakLine) {
        peakLine.setAttribute("x1", "-10");
        peakLine.setAttribute("x2", "-10");
      }
      return;
    }
    const pts = powers.map((p, idx) => {
      const x = (idx / (powers.length - 1)) * width;
      const val = Number.isFinite(p) ? Math.max(0, Math.min(1, p)) : 0;
      const y = baseY - val * (height - 6);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const dLine = `M${pts.join("L")}`;
    linePath.setAttribute("d", dLine);
    if (areaPath) {
      areaPath.setAttribute("d", `${dLine}L${width},${baseY}L0,${baseY}Z`);
    }
    if (peakLine) {
      const px = spec?.peak_bpm != null ? bpmToX(spec.peak_bpm, width).toFixed(1) : "-10";
      peakLine.setAttribute("x1", px);
      peakLine.setAttribute("x2", px);
    }
  }

  function updateTargetMarker(bpm) {
    if (!els.act3SpecTarget) return;
    const x = bpmToX(bpm, 260).toFixed(1);
    els.act3SpecTarget.setAttribute("x1", x);
    els.act3SpecTarget.setAttribute("x2", x);
    if (els.dualTargetTag) els.dualTargetTag.textContent = `Target ${Math.round(bpm)} BPM`;
  }

  /* --------------------------------------------------------------- act 2 */

  function updateDetectLabel() {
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

  function resetDetection() {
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

  function updateRunAvailability() {
    const clip = currentClip();
    const hasScore = clip?.exists && clip?.score != null;
    const isLive = ["camera", "uploaded_clip"].includes(state.server?.mode);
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

  function updateDetectionCard(server) {
    if (!state.detection.revealed) {
      els.detectVerdict.textContent = server.status === "opening" ? "LOADING" : "READY";
    }
  }

  function updateLiveDetectionCard(server) {
    if (!server) return;
    const isLiveSource = ["camera", "uploaded_clip"].includes(server.mode);
    const det = server.detector_features;

    els.liveDetectCard.hidden = !isLiveSource;
    els.detectCard.hidden = isLiveSource;
    els.detectLivePill.hidden = !isLiveSource;
    els.detectCachedPill.hidden = isLiveSource;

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
      els.liveSnrValue.textContent = det.snr_db != null
        ? `${det.snr_db >= 0 ? "+" : ""}${Number(det.snr_db).toFixed(1)} dB`
        : "--";

      const bpms = det.roi_bpms || {};
      els.roiForeheadBpm.textContent = bpms.forehead != null ? `${Math.round(bpms.forehead)}` : "--";
      els.roiLeftBpm.textContent = bpms.left_cheek != null ? `${Math.round(bpms.left_cheek)}` : "--";
      els.roiRightBpm.textContent = bpms.right_cheek != null ? `${Math.round(bpms.right_cheek)}` : "--";

      els.clipCaption.textContent = server.simulate_deepfake
        ? "Simulated deepfake active: cardiac skin pulse stripped + decorrelated patch jitter injected."
        : "Webcam-calibrated physiology proxy (M2 coherence, narrowband PLV, BPM sync & SNR @ 0.50 gate; offline DFD model uses 51 features @ 0.65).";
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

  async function runDetection() {
    if (["camera", "uploaded_clip"].includes(state.server?.mode)) {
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

  function animateNumber(from, to, duration, onUpdate) {
    return new Promise((resolve) => {
      const start = performance.now();
      const tick = (now) => {
        const progress = Math.min(1, (now - start) / duration);
        const eased = 1 - Math.pow(1 - progress, 3);
        onUpdate(from + (to - from) * eased);
        if (progress < 1) {
          state.detection.animation = requestAnimationFrame(tick);
        } else {
          state.detection.animation = null;
          resolve();
        }
      };
      state.detection.animation = requestAnimationFrame(tick);
    });
  }

  /* --------------------------------------------------------------- act 3 */

  function resetAttack() {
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

  function updateLiveAttackOverlay(server) {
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

    // Draw dual overlaid FFT spectra (Left in red, Right in teal, dashed Target BPM line)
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

    if (cleanDet?.status === "ready") {
      els.attackScoreLeft.textContent = Number(cleanDet.score).toFixed(2);
      const bpmTag = leftBpm != null ? ` · ${Math.round(leftBpm)} BPM` : "";
      els.attackVerdictLeft.textContent = `${cleanDet.verdict}${bpmTag}`;
      els.attackVerdictLeft.classList.toggle("is-real", cleanDet.verdict === "REAL");
    } else {
      els.attackScoreLeft.textContent = leftBpm != null ? `${Math.round(leftBpm)}` : "--";
      els.attackVerdictLeft.textContent = cleanDet?.status === "low_signal" ? "HOLD STEADY" : "MEASURING";
      els.attackVerdictLeft.classList.remove("is-real");
    }

    if (atkDet?.status === "ready") {
      els.attackScoreRight.textContent = Number(atkDet.score).toFixed(2);
      const bpmTag = rightBpm != null ? ` · ${Math.round(rightBpm)} BPM` : "";
      els.attackVerdictRight.textContent = `${atkDet.verdict}${bpmTag}`;
      els.attackVerdictRight.classList.toggle("is-real", atkDet.verdict === "REAL");
    } else {
      els.attackScoreRight.textContent = rightBpm != null ? `${Math.round(rightBpm)}` : "--";
      els.attackVerdictRight.textContent = atkDet?.status === "low_signal" ? "HOLD STEADY" : "MEASURING";
      els.attackVerdictRight.classList.remove("is-real");
    }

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

  async function replayAttack() {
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

  function animateAttackScore(element, target, duration) {
    return new Promise((resolve) => {
      const start = performance.now();
      const tick = (now) => {
        const progress = Math.min(1, (now - start) / duration);
        const eased = 1 - Math.pow(1 - progress, 3);
        element.textContent = (target * eased).toFixed(2);
        if (progress < 1) {
          state.attack.animation = requestAnimationFrame(tick);
        } else {
          state.attack.animation = null;
          resolve();
        }
      };
      state.attack.animation = requestAnimationFrame(tick);
    });
  }

  function delay(ms) {
    return new Promise((resolve) => window.setTimeout(resolve, ms));
  }

  /* --------------------------------------------------------------- act 4 */

  function updateLiveStressOverlay(server) {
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
    els.stressRightSub.textContent = `${label} · ${winSec} s window`;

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
    const cleanSnr = ls.clean_snr_db;
    const stressSnr = ls.stressed_snr_db;
    const cleanDet = ls.clean_detector;
    const stressDet = ls.stressed_detector;

    els.stressBpmLeft.textContent = cleanBpm != null ? String(Math.round(cleanBpm)) : "--";
    if (cleanDet?.status === "ready") {
      const snrTag = cleanSnr != null ? `${cleanSnr >= 0 ? "+" : ""}${Number(cleanSnr).toFixed(1)} dB · ` : "";
      els.stressMetaLeft.textContent = `${snrTag}${cleanDet.verdict} (${Number(cleanDet.score).toFixed(2)})`;
      els.stressMetaLeft.classList.toggle("is-real", cleanDet.verdict === "REAL");
    } else if (cleanSnr != null) {
      els.stressMetaLeft.textContent = `SNR ${cleanSnr >= 0 ? "+" : ""}${Number(cleanSnr).toFixed(1)} dB`;
      els.stressMetaLeft.classList.add("is-real");
    } else {
      els.stressMetaLeft.textContent = "buffering…";
    }

    els.stressBpmRight.textContent = stressBpm != null ? String(Math.round(stressBpm)) : "--";
    if (stressDet?.status === "ready") {
      const snrTag = stressSnr != null ? `${stressSnr >= 0 ? "+" : ""}${Number(stressSnr).toFixed(1)} dB · ` : "";
      els.stressMetaRight.textContent = `${snrTag}${stressDet.verdict} (${Number(stressDet.score).toFixed(2)})`;
      els.stressMetaRight.classList.toggle("is-real", stressDet.verdict === "REAL");
    } else if (stressSnr != null) {
      els.stressMetaRight.textContent = `SNR ${stressSnr >= 0 ? "+" : ""}${Number(stressSnr).toFixed(1)} dB`;
      els.stressMetaRight.classList.remove("is-real");
    } else {
      els.stressMetaRight.textContent = "compressing…";
    }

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

    if (!ready) {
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

  function showChartTooltip(event, html) {
    if (!els.chartTooltip || !els.resultsStage) return;
    els.chartTooltip.innerHTML = html;
    els.chartTooltip.hidden = false;
    const bounds = els.resultsStage.getBoundingClientRect();
    const x = Math.min(bounds.width - 190, Math.max(12, event.clientX - bounds.left + 12));
    const y = Math.min(bounds.height - 64, Math.max(12, event.clientY - bounds.top - 42));
    els.chartTooltip.style.left = `${x}px`;
    els.chartTooltip.style.top = `${y}px`;
  }

  function hideChartTooltip() {
    if (els.chartTooltip) els.chartTooltip.hidden = true;
  }

  function bindTooltip(node, html) {
    node.classList.add("chart-interactive");
    node.addEventListener("mouseenter", (e) => showChartTooltip(e, html));
    node.addEventListener("mousemove", (e) => showChartTooltip(e, html));
    node.addEventListener("mouseleave", hideChartTooltip);
  }

  function renderResults() {
    hideChartTooltip();
    renderResultCards();
    renderSessionStrip();
    const focused = state.focusedMetric;
    els.resultsFocusReset.hidden = !focused;
    els.resultsBadge.textContent = focused
      ? `Inspecting ${focused.toUpperCase()} · click card again for overview`
      : "Click M1–M4 to inspect";
    els.resultsChartsOverview.hidden = Boolean(focused);
    els.resultsDetail.hidden = !focused;
    if (focused) {
      renderFocusedDetail(focused);
    } else {
      renderCharts();
    }
    updateMetricsSource();
  }

  function cardLiveBadge(cardId) {
    const log = state.server?.session_log;
    if (!log) return "";
    if (cardId === "m1" && log.act1?.bpm != null) {
      return `Live ${Math.round(log.act1.bpm)} BPM`;
    }
    if (cardId === "m2") {
      const liveEntry = log.act2_real || log.act2_uploaded;
      if (liveEntry?.score != null && log.act2_sim_fake?.score != null) {
        return `${Number(liveEntry.score).toFixed(2)} vs ${Number(log.act2_sim_fake.score).toFixed(2)}`;
      }
      if (liveEntry?.score != null) return `Proxy ${liveEntry.verdict}`;
    }
    if (cardId === "m3" && log.act3?.right_score != null) {
      return log.act3.bypassed ? "Live BYPASS" : `Live ${Number(log.act3.right_score).toFixed(2)}`;
    }
    if (cardId === "m4" && log.act4_sweep) {
      const count = Object.keys(log.act4_sweep).length;
      if (count > 0) return `${count}/5 swept`;
    }
    return "";
  }

  function renderResultCards() {
    const cards = state.manifest?.result_cards || [];
    els.resultsCards.innerHTML = "";
    for (const card of cards) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `result-card${state.focusedMetric === card.id ? " is-focused" : ""}`;
      button.dataset.metric = card.id;
      button.setAttribute("aria-pressed", String(state.focusedMetric === card.id));
      const liveChip = cardLiveBadge(card.id);
      button.innerHTML = `
        <div class="result-card-top">
          <span class="tag">${escapeHtml(card.tag)}</span>
          <span class="result-title">${escapeHtml(card.title)}</span>
          ${liveChip ? `<span class="live-chip">${escapeHtml(liveChip)}</span>` : ""}
        </div>
        <div class="result-value"><strong>${escapeHtml(String(card.value))}</strong><span>${escapeHtml(card.unit)}</span></div>
        <p>${escapeHtml(card.detail)}</p>`;
      button.addEventListener("click", () => {
        state.focusedMetric = state.focusedMetric === card.id ? null : card.id;
        renderResults();
      });
      els.resultsCards.appendChild(button);
    }
  }

  function renderSessionStrip() {
    if (!els.sessionStrip) return;
    const log = state.server?.session_log || {};
    const pills = [];
    if (log.act1?.bpm != null) {
      const snr = log.act1.snr_db != null ? ` · ${log.act1.snr_db >= 0 ? "+" : ""}${Number(log.act1.snr_db).toFixed(1)} dB` : "";
      pills.push(`<span class="session-pill"><strong>Act 1</strong> ${Math.round(log.act1.bpm)} BPM${escapeHtml(snr)}</span>`);
    }
    if (log.act2_real?.score != null || log.act2_uploaded?.score != null || log.act2_sim_fake?.score != null) {
      const realPart = log.act2_real ? `Real ${Number(log.act2_real.score).toFixed(2)} (${log.act2_real.verdict})` : "";
      const upPart = log.act2_uploaded ? `Clip ${Number(log.act2_uploaded.score).toFixed(2)} (${log.act2_uploaded.verdict})` : "";
      const fakePart = log.act2_sim_fake ? `SimFake ${Number(log.act2_sim_fake.score).toFixed(2)} (${log.act2_sim_fake.verdict})` : "";
      pills.push(`<span class="session-pill"><strong>Act 2</strong> ${escapeHtml([realPart, upPart, fakePart].filter(Boolean).join(" · "))}</span>`);
    }
    if (log.act3?.left_score != null && log.act3?.right_score != null) {
      pills.push(
        `<span class="session-pill"><strong>Act 3</strong> ${Number(log.act3.left_score).toFixed(2)} → ${Number(log.act3.right_score).toFixed(2)} (${escapeHtml(log.act3.bypassed ? "BYPASSED" : log.act3.right_verdict)})</span>`,
      );
    }
    const sweepKeys = Object.keys(log.act4_sweep || {});
    if (sweepKeys.length > 0) {
      pills.push(`<span class="session-pill"><strong>Act 4</strong> ${sweepKeys.length} bitrate${sweepKeys.length === 1 ? "" : "s"} swept live</span>`);
    }

    els.sessionStrip.innerHTML = `<span class="session-strip-title">Your Live Session</span>${
      pills.length
        ? pills.join("")
        : '<span class="session-pill is-empty">Run Acts 1–4 with your webcam or a local video to populate live measurements next to REPORT.md benchmarks.</span>'
    }`;
  }

  function renderFocusedDetail(metricId) {
    const metrics = state.manifest?.metrics || {};
    const log = state.server?.session_log || {};
    els.chartDetailLegend.innerHTML = "";
    els.detailSideCard.innerHTML = "";

    if (metricId === "m1") {
      const m1 = metrics.m1 || {};
      const methods = m1.methods || {};
      const items = ["Green", "CHROM", "POS"]
        .filter((k) => methods[k]?.mae != null)
        .map((k) => ({
          label: k,
          value: methods[k].mae,
          ci: methods[k].ci,
          color: k === "POS" ? "#0f766e" : (k === "CHROM" ? "#2563eb" : "#94a3b8"),
        }));
      els.detailTag.textContent = "M1";
      els.detailTitle.textContent = "UBFC-rPPG Heart-Rate MAE (lower is better)";
      els.detailSubtitle.textContent = `${m1.n_subjects || 8} subjects · ${m1.window || "15s"} window · gate ≤ ${m1.gate || 5.0} BPM`;
      barChart(els.chartDetail, items, {
        min: 0,
        max: 8.5,
        gate: m1.gate ?? 5.0,
        format: (v) => `${v.toFixed(2)}`,
        unit: "BPM MAE",
      });
      els.detailSideCard.innerHTML = `
        <h4>M1 Published vs Your Session</h4>
        <div class="detail-kv"><span>Best published (POS)</span><strong>${Number(methods.POS?.mae ?? 2.73).toFixed(2)} BPM MAE</strong></div>
        <div class="detail-kv"><span>CHROM baseline</span><strong>${Number(methods.CHROM?.mae ?? 3.06).toFixed(2)} BPM MAE</strong></div>
        <div class="detail-kv"><span>Green channel</span><strong>${Number(methods.Green?.mae ?? 5.40).toFixed(2)} BPM MAE</strong></div>
        <div class="detail-kv"><span>Your Act 1 live BPM</span><strong>${log.act1?.bpm != null ? `${Math.round(log.act1.bpm)} BPM` : "Not run yet"}</strong></div>
        <div class="detail-kv"><span>Your Act 1 peak SNR</span><strong>${log.act1?.snr_db != null ? `${log.act1.snr_db >= 0 ? "+" : ""}${Number(log.act1.snr_db).toFixed(1)} dB` : "--"}</strong></div>
        <p class="detail-note">POS projects orthogonal to specular reflection noise, cutting heart-rate error nearly in half compared to raw green intensity.</p>`;
      return;
    }

    if (metricId === "m2") {
      const m2 = metrics.m2 || {};
      const ablation = (m2.ablation || []).map((item) => ({
        label: item.label,
        shortLabel: shortAblation(item.label),
        value: item.auc,
      }));
      els.detailTag.textContent = "M2";
      els.detailTitle.textContent = "Multi-ROI Physiology Detector Ablation";
      els.detailSubtitle.textContent = `${m2.n_clips || 122} DFD clips · gate ≥ 0.65 ROC-AUC`;
      barChart(els.chartDetail, ablation, {
        min: 0.45,
        max: 0.74,
        gate: m2.gate ?? 0.65,
        colors: ["#94a3b8", "#60a5fa", "#0f766e"],
        format: (v) => v.toFixed(3),
        unit: "ROC-AUC",
      });
      els.detailSideCard.innerHTML = `
        <h4>M2 Published vs Your Session</h4>
        <div class="detail-kv"><span>Published ROC-AUC (DFD, 0.65)</span><strong>${Number(m2.final?.auc ?? 0.6685).toFixed(4)}</strong></div>
        <div class="detail-kv"><span>Published accuracy</span><strong>${((m2.final?.accuracy ?? 0.623) * 100).toFixed(1)}%</strong></div>
        <div class="detail-kv"><span>Your Real face (proxy, 0.50)</span><strong>${log.act2_real?.score != null ? `${Number(log.act2_real.score).toFixed(2)} (${log.act2_real.verdict})` : "Not run yet"}</strong></div>
        ${log.act2_uploaded?.score != null ? `<div class="detail-kv"><span>Uploaded clip (proxy, 0.50)</span><strong>${Number(log.act2_uploaded.score).toFixed(2)} (${log.act2_uploaded.verdict})</strong></div>` : ""}
        <div class="detail-kv"><span>Your Sim. Fake (proxy, 0.50)</span><strong>${log.act2_sim_fake?.score != null ? `${Number(log.act2_sim_fake.score).toFixed(2)} (${log.act2_sim_fake.verdict})` : "Toggle in Act 2"}</strong></div>
        <p class="detail-note">The offline M2 benchmark runs a 51-feature LogisticRegression on DFD clips (0.65 gate); the live webcam view uses a 6-scalar physiology proxy (0.50 gate) built from those same coherence, PLV, and spectral features.</p>`;
      return;
    }

    if (metricId === "m3") {
      const m3 = metrics.m3 || {};
      const variants = m3.variants || {};
      const collapse = [
        { label: "Clean", value: m3.clean_auc, color: "#0f172a" },
        ...["a", "b", "c"].map((key) => ({
          label: variants[key]?.label || `Var ${key.toUpperCase()}`,
          value: variants[key]?.auc,
          ci: variants[key]?.auc_ci,
          color: key === "c" ? "#b42318" : key === "b" ? "#ea580c" : "#d97706",
          extra: `Bypass ${((variants[key]?.bypass ?? 0) * 100).toFixed(1)}% · PSNR ${Number(variants[key]?.psnr ?? 54.35).toFixed(1)} dB`,
        })),
      ].filter((item) => item.value != null);
      els.detailTag.textContent = "M3";
      els.detailTitle.textContent = "Adversarial Pulse Injection Attack Collapse";
      els.detailSubtitle.textContent = `amp ${m3.amplitude ?? 0.8} · 54.35 dB PSNR · drops detector below 0.65 gate`;
      barChart(els.chartDetail, collapse, {
        min: 0.45,
        max: 0.80,
        gate: m3.gate ?? 0.65,
        format: (v) => v.toFixed(3),
        unit: "ROC-AUC",
      });
      els.detailSideCard.innerHTML = `
        <h4>M3 Variants &amp; Live Bypass</h4>
        <div class="detail-kv"><span>Var A (Rigid Sine)</span><strong>${((variants.a?.bypass ?? 0.361) * 100).toFixed(1)}% bypass</strong></div>
        <div class="detail-kv"><span>Var B (HRV Drift)</span><strong>${((variants.b?.bypass ?? 0.389) * 100).toFixed(1)}% bypass</strong></div>
        <div class="detail-kv"><span>Var C (Patch Jitter)</span><strong>${((variants.c?.bypass ?? 0.361) * 100).toFixed(1)}% bypass</strong></div>
        <div class="detail-kv"><span>Your Act 3 run</span><strong>${log.act3 ? `${Number(log.act3.left_score).toFixed(2)} → ${Number(log.act3.right_score).toFixed(2)}` : "Not run yet"}</strong></div>
        <div class="detail-kv"><span>Your Act 3 PSNR</span><strong>${log.act3?.psnr_db != null ? `${Number(log.act3.psnr_db).toFixed(1)} dB` : "--"}</strong></div>
        <p class="detail-note">Injecting a feathered skin-matte pulse with TPDF dithering remains invisible (> 50 dB) yet fools physiological consistency detectors.</p>`;
      return;
    }

    // M4 Focus: Bitrate + Window Sweep + Corneal Study + Live Stress Sweep
    const m4 = metrics.m4 || {};
    const bitrate = (m4.bitrate || []).slice().sort((a, b) => b.kbps - a.kbps);
    const windows = m4.window || [];
    const corneal = m4.corneal || {};
    const liveSweep = Object.values(log.act4_sweep || {}).sort((a, b) => b.kbps - a.kbps);
    els.detailTag.textContent = "M4";
    els.detailTitle.textContent = "Compression, Window & Corneal Stress Studies";
    els.detailSubtitle.textContent = "H.264 4M → 250k + live swept session points";
    lineChart(els.chartDetail, bitrate, m4.gate ?? 0.65, liveSweep);
    els.chartDetailLegend.innerHTML = `
      <span><i class="legend-swatch" style="background:#0f766e"></i>Published AUC</span>
      <span><i class="legend-swatch" style="background:#d92d20"></i>Published FPR</span>
      ${liveSweep.length ? '<span><i class="legend-swatch" style="background:#d97706"></i>Live Session Score</span>' : ""}`;
    const winRows = windows.map((w) => `<div class="detail-kv"><span>Window ${w.sec}s</span><strong>AUC ${Number(w.auc).toFixed(3)}</strong></div>`).join("");
    const sweepByInput = log.act4_sweep_by_input || {};
    const injSweep = Object.values(sweepByInput.injected || {}).sort((a, b) => b.kbps - a.kbps);
    const sweepRows = (liveSweep.length || injSweep.length)
      ? [
          ...liveSweep.map((row) => `<div class="detail-kv"><span>Live ${escapeHtml(row.input_mode === "injected" ? "inj" : "raw")} · ${escapeHtml(row.label)}</span><strong>${row.snr_drop_db != null ? `ΔSNR -${Math.abs(row.snr_drop_db).toFixed(1)} dB` : `${row.psnr_db ?? "--"} dB`}</strong></div>`),
          ...injSweep
            .filter((row) => !liveSweep.some((r) => r.preset === row.preset && r.input_mode === "injected"))
            .map((row) => `<div class="detail-kv"><span>Live inj · ${escapeHtml(row.label)}</span><strong>${row.snr_drop_db != null ? `ΔSNR -${Math.abs(row.snr_drop_db).toFixed(1)} dB` : `${row.psnr_db ?? "--"} dB`}</strong></div>`),
        ].join("")
      : '<p class="detail-note">Switch to <strong>Live Stress</strong> to sweep 4M → 250k live on your webcam and plot your own degradation points here.</p>';
    els.detailSideCard.innerHTML = `
      <h4>Window &amp; Corneal Limits</h4>
      ${winRows}
      <div class="detail-kv"><span>Corneal IoU AUC</span><strong>${Number(corneal.iou_auc ?? 0.5078).toFixed(4)}</strong></div>
      <div class="detail-kv"><span>Corneal NCC AUC</span><strong>${Number(corneal.ncc_auc ?? 0.4375).toFixed(4)}</strong></div>
      <div class="detail-kv"><span>Median iris width</span><strong>${Number(corneal.median_iris_px ?? 17.6).toFixed(1)} px</strong></div>
      <h4>Your Live M4 Sweep</h4>
      ${sweepRows}`;
  }

  function updateMetricsSource() {
    const metrics = state.manifest?.metrics || {};
    const measured = Object.values(metrics).filter((item) => item?.source === "measured").length;
    els.metricsSource.textContent = measured
      ? `${measured} measured milestone${measured === 1 ? "" : "s"} · saved artifacts`
      : "Published report metrics";
    els.act4Note.textContent = state.focusedMetric
      ? `Inspecting ${state.focusedMetric.toUpperCase()} · hover bars/points for exact values`
      : "Click M1–M4 cards to inspect · switch to Live Stress for real-time M4";
  }

  function renderCharts() {
    const metrics = state.manifest?.metrics || {};
    const m2 = metrics.m2 || {};
    const m3 = metrics.m3 || {};
    const m4 = metrics.m4 || {};
    const liveSweep = Object.values(state.server?.session_log?.act4_sweep || {}).sort((a, b) => b.kbps - a.kbps);

    const ablation = (m2.ablation || []).map((item) => ({
      label: shortAblation(item.label),
      fullLabel: item.label,
      value: item.auc,
    }));
    barChart(els.chartM2, ablation, {
      min: 0.45,
      max: 0.72,
      gate: m2.gate ?? 0.65,
      colors: ["#94a3b8", "#60a5fa", "#0f766e"],
      format: (value) => value.toFixed(3),
      unit: "ROC-AUC",
    });

    const variants = m3.variants || {};
    const collapse = [
      { label: "Clean", value: m3.clean_auc, color: "#0f172a" },
      ...["a", "b", "c"].map((key) => ({
        label: key.toUpperCase(),
        fullLabel: variants[key]?.label || `Variant ${key.toUpperCase()}`,
        value: variants[key]?.auc,
        ci: variants[key]?.auc_ci,
        color: key === "c" ? "#b42318" : key === "b" ? "#ea580c" : "#d97706",
        extra: `Bypass ${((variants[key]?.bypass ?? 0) * 100).toFixed(1)}% · PSNR ${Number(variants[key]?.psnr ?? 54.35).toFixed(1)} dB`,
      })),
    ].filter((item) => item.value != null);
    barChart(els.chartM3, collapse, {
      min: 0.45,
      max: 0.8,
      gate: m3.gate ?? 0.65,
      format: (value) => value.toFixed(3),
      unit: "ROC-AUC",
    });

    const bitrate = (m4.bitrate || []).slice().sort((a, b) => b.kbps - a.kbps);
    lineChart(els.chartM4, bitrate, m4.gate ?? 0.65, liveSweep);
    els.chartM4Legend.innerHTML = `
      <span><i class="legend-swatch" style="background:#0f766e"></i>AUC</span>
      <span><i class="legend-swatch" style="background:#d92d20"></i>FPR</span>
      ${liveSweep.length ? '<span><i class="legend-swatch" style="background:#d97706"></i>Live</span>' : ""}`;
  }

  function shortAblation(label) {
    if (!label) return "";
    if (label.includes("Pivot")) return "+Pivot";
    if (label.includes("PLV")) return "+PLV";
    return "Coh";
  }

  const NS = "http://www.w3.org/2000/svg";

  function svgNode(tag, attrs = {}) {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
    return node;
  }

  function svgText(x, y, text, attrs = {}) {
    const node = svgNode("text", {
      x,
      y,
      fill: "#526375",
      "font-size": 9,
      "font-family": "Cascadia Code, Consolas, monospace",
      ...attrs,
    });
    node.textContent = text;
    return node;
  }

  function barChart(container, items, options) {
    container.innerHTML = "";
    if (!items.length) {
      container.appendChild(emptyChart("No data"));
      return;
    }
    const width = 360;
    const height = 192;
    const margin = { top: 28, right: 14, bottom: 32, left: 34 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    const min = options.min ?? 0;
    const max = options.max ?? 1;
    const y = (value) => margin.top + (1 - (value - min) / (max - min)) * plotH;
    const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });

    for (let tick = 0; tick <= 2; tick += 1) {
      const value = min + ((max - min) * tick) / 2;
      const yy = y(value);
      svg.appendChild(svgNode("line", {
        x1: margin.left, x2: width - margin.right, y1: yy, y2: yy,
        stroke: "#e3ebf1", "stroke-width": 1,
      }));
      svg.appendChild(svgText(margin.left - 6, yy + 3, formatTick(value), { "text-anchor": "end", "font-size": 8 }));
    }

    if (options.gate != null && options.gate >= min && options.gate <= max) {
      const gateY = y(options.gate);
      svg.appendChild(svgNode("line", {
        x1: margin.left, x2: width - margin.right, y1: gateY, y2: gateY,
        stroke: "#d92d20", "stroke-width": 1.1, "stroke-dasharray": "4 3", opacity: 0.75,
      }));
      svg.appendChild(svgText(width - margin.right, 10, `— gate ${options.gate.toFixed(2)}`, {
        "text-anchor": "end", fill: "#b42318", "font-size": 7.8,
      }));
    }

    const slot = plotW / items.length;
    const barW = Math.min(38, slot * 0.56);
    items.forEach((item, index) => {
      const cx = margin.left + slot * (index + 0.5);
      const barH = Math.max(1, (margin.top + plotH) - y(item.value));
      const color = item.color || options.colors?.[index] || "#0f766e";
      const rect = svgNode("rect", {
        x: cx - barW / 2,
        y: y(item.value),
        width: barW,
        height: barH,
        rx: 3,
        fill: color,
        opacity: 0.92,
      });
      const ciLine = Array.isArray(item.ci) && item.ci.length === 2
        ? `<br>95% CI: [${Number(item.ci[0]).toFixed(3)}, ${Number(item.ci[1]).toFixed(3)}]`
        : "";
      const extraLine = item.extra ? `<br>${escapeHtml(item.extra)}` : "";
      bindTooltip(
        rect,
        `<strong>${escapeHtml(item.fullLabel || item.label)}</strong><br>${options.format(item.value)} ${escapeHtml(options.unit || "")}${ciLine}${extraLine}`,
      );
      svg.appendChild(rect);

      let labelAnchorY = y(item.value);
      if (Array.isArray(item.ci) && item.ci.length === 2) {
        const [low, high] = item.ci;
        if (Number.isFinite(low) && Number.isFinite(high)) {
          labelAnchorY = Math.min(labelAnchorY, y(high));
          svg.appendChild(svgNode("line", {
            x1: cx, x2: cx, y1: y(low), y2: y(high),
            stroke: "#405164", "stroke-width": 1.2,
          }));
          for (const value of [low, high]) {
            svg.appendChild(svgNode("line", {
              x1: cx - 4, x2: cx + 4, y1: y(value), y2: y(value),
              stroke: "#405164", "stroke-width": 1.2,
            }));
          }
        }
      }

      let labelY = Math.max(12, labelAnchorY - 6);
      if (options.gate != null && options.gate >= min && options.gate <= max) {
        const gY = y(options.gate);
        if (Math.abs(labelY - gY) < 9) {
          labelY = labelY <= gY ? Math.max(12, gY - 10) : gY + 11;
        }
      }
      svg.appendChild(svgText(cx, labelY, options.format(item.value), {
        "text-anchor": "middle", fill: "#405164", "font-size": 8.5,
      }));
      svg.appendChild(svgText(cx, height - 12, item.label, {
        "text-anchor": "middle", fill: "#5b6d80", "font-size": 8.5,
        "font-family": "Segoe UI, Arial, sans-serif",
      }));
    });

    container.appendChild(svg);
  }

  function lineChart(container, rows, gate, liveSweep = []) {
    container.innerHTML = "";
    if (!rows.length) {
      container.appendChild(emptyChart("No data"));
      return;
    }
    const width = 360;
    const height = 192;
    const margin = { top: 26, right: 38, bottom: 30, left: 34 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    const aucMin = 0.45;
    const aucMax = 0.72;
    const yAuc = (value) => margin.top + (1 - (value - aucMin) / (aucMax - aucMin)) * plotH;
    const yFpr = (value) => margin.top + (1 - value) * plotH;
    const x = (index) => margin.left + (plotW * index) / Math.max(rows.length - 1, 1);
    const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });

    for (let tick = 0; tick <= 2; tick += 1) {
      const value = aucMin + ((aucMax - aucMin) * tick) / 2;
      const yy = yAuc(value);
      svg.appendChild(svgNode("line", {
        x1: margin.left, x2: width - margin.right, y1: yy, y2: yy,
        stroke: "#e3ebf1", "stroke-width": 1,
      }));
      svg.appendChild(svgText(margin.left - 6, yy + 3, value.toFixed(2), { "text-anchor": "end", "font-size": 8 }));
    }
    for (const fpr of [0, 0.5, 1]) {
      const yy = yFpr(fpr);
      svg.appendChild(svgText(width - margin.right + 8, yy + 3, `${Math.round(fpr * 100)}%`, {
        "text-anchor": "start", fill: "#b42318", "font-size": 7.5,
      }));
    }

    if (gate != null) {
      const gateY = yAuc(gate);
      svg.appendChild(svgNode("line", {
        x1: margin.left, x2: width - margin.right, y1: gateY, y2: gateY,
        stroke: "#d92d20", "stroke-width": 1, "stroke-dasharray": "4 3", opacity: 0.7,
      }));
    }

    const aucPath = rows.map((row, index) => `${index === 0 ? "M" : "L"}${x(index)},${yAuc(row.auc)}`).join("");
    const fprPath = rows
      .map((row, index) => (row.fpr == null ? "" : `${index === 0 ? "M" : "L"}${x(index)},${yFpr(row.fpr)}`))
      .join("");
    svg.appendChild(svgNode("path", { d: aucPath, fill: "none", stroke: "#0f766e", "stroke-width": 1.8, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    if (fprPath) {
      svg.appendChild(svgNode("path", { d: fprPath, fill: "none", stroke: "#d92d20", "stroke-width": 1.4, "stroke-dasharray": "3 3", "stroke-linejoin": "round" }));
    }

    const liveByKbps = new Map((liveSweep || []).map((item) => [Number(item.kbps), item]));
    rows.forEach((row, index) => {
      const cx = x(index);
      const livePt = liveByKbps.get(Number(row.kbps));
      const circle = svgNode("circle", { cx, cy: yAuc(row.auc), r: 3.4, fill: "#0f766e", stroke: "#fff", "stroke-width": 1.1 });
      const liveTip = livePt
        ? `<br>Live: ${livePt.stressed_snr_db != null ? `SNR ${livePt.stressed_snr_db} dB` : ""}${livePt.psnr_db != null ? ` · PSNR ${livePt.psnr_db} dB` : ""}`
        : "";
      bindTooltip(
        circle,
        `<strong>${row.kbps >= 1000 ? `${row.kbps / 1000} Mbps` : `${row.kbps} kbps`}</strong><br>AUC ${row.auc.toFixed(4)}${row.fpr == null ? "" : ` · FPR ${(row.fpr * 100).toFixed(1)}%`}${liveTip}`,
      );
      svg.appendChild(circle);
      if (row.fpr != null) {
        const fprBox = svgNode("rect", {
          x: cx - 2.6, y: yFpr(row.fpr) - 2.6, width: 5.2, height: 5.2, rx: 1,
          fill: "#d92d20", stroke: "#fff", "stroke-width": 0.9,
        });
        bindTooltip(
          fprBox,
          `<strong>${row.kbps >= 1000 ? `${row.kbps / 1000} Mbps` : `${row.kbps} kbps`}</strong><br>False Positive Rate: ${(row.fpr * 100).toFixed(1)}%`,
        );
        svg.appendChild(fprBox);
      }
      if (livePt && livePt.stressed_score != null) {
        const scoreClamped = Math.max(0, Math.min(1, Number(livePt.stressed_score)));
        const cy = yFpr(scoreClamped);
        const diamond = svgNode("polygon", {
          points: `${cx},${cy - 4.5} ${cx + 4.5},${cy} ${cx},${cy + 4.5} ${cx - 4.5},${cy}`,
          fill: "#d97706",
          stroke: "#fff",
          "stroke-width": 1,
        });
        bindTooltip(
          diamond,
          `<strong>Live ${escapeHtml(livePt.label)}</strong><br>M2 fake score (0–1 axis): ${scoreClamped.toFixed(2)} (${escapeHtml(livePt.stressed_verdict || "")})<br>PSNR: ${livePt.psnr_db ?? "--"} dB`,
        );
        svg.appendChild(diamond);
      }
      svg.appendChild(svgText(cx, height - 11, row.kbps >= 1000 ? `${row.kbps / 1000}M` : `${row.kbps}k`, {
        "text-anchor": "middle", fill: "#5b6d80", "font-size": 8, "font-family": "Segoe UI, Arial, sans-serif",
      }));
    });

    container.appendChild(svg);
  }

  function emptyChart(text) {
    const node = document.createElement("div");
    node.className = "figures-empty";
    node.textContent = text;
    return node;
  }

  function formatTick(value) {
    return Math.abs(value) >= 1 ? value.toFixed(1) : value.toFixed(2);
  }

  /* ------------------------------------------------------------ fallback UI */

  function showFallbackForAct() {
    if (state.act === 4 && state.act4View === "benchmarks") return;
    if (state.act === 4 && state.act4View === "stress") {
      setFallback({
        eyebrow: "Act 4 · Live Compression Stress",
        title: "Stress-test your pulse live",
        copy: "Compare your uncompressed webcam (or an injected synthetic pulse) side-by-side against 2M → 250k compression and 6–15 s windows in real time.",
        actionLabel: "Start live stress camera",
        action: () => startBrowserCamera("live_stress"),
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
    if (state.act === 1) {
      setFallback({
        eyebrow: "Act 1 · Build",
        title: "Start with a live pulse",
        copy: "Allow your laptop webcam or drop any local video clip. BPM and live FFT spectrum lock in after six seconds.",
        actionLabel: "Start laptop camera",
        action: () => startBrowserCamera("camera"),
        secondaryLabel: "Upload local video",
        secondaryAction: () => els.videoUploadInput.click(),
        hint: "Tip: sit still, face even lighting, and keep forehead and cheeks unobstructed.",
      });
      return;
    }
    if (state.act === 2) {
      setFallback({
        eyebrow: "Act 2 · Detect",
        title: "Live 3-ROI M2 physiology detector",
        copy: "Start your laptop camera (or upload a clip) to measure forehead & cheek coherence, narrowband PLV, and BPM sync — then toggle Simulate Deepfake to watch REAL flip to FAKE.",
        actionLabel: "Start laptop camera",
        action: () => startBrowserCamera("camera"),
        secondaryLabel: "Upload local video",
        secondaryAction: () => els.videoUploadInput.click(),
        hint: "Calibrated for indoor webcams with a low-signal guard against motion and dark lighting.",
      });
      return;
    }
    if (state.act === 3) {
      setFallback({
        eyebrow: "Act 3 · Break",
        title: "Live Fake → Injected bypass",
        copy: "Left strips your biological pulse so the live detector flags FAKE. Right injects a feathered skin pulse (TPDF) so the spectral peak locks on and flips the verdict back to REAL.",
        actionLabel: "Start live camera attack",
        action: () => startBrowserCamera("live_attack"),
        secondaryLabel: "Upload video to attack",
        secondaryAction: () => els.videoUploadInput.click(),
        hint: "Switch to Delta ×25 at any time to reveal the hidden feathered skin mask.",
      });
    }
  }

  function showConnecting(title, copy) {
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

  function showCameraErrorFallback(message) {
    setFallback({
      eyebrow: "Camera unavailable",
      title: "Could not access browser webcam",
      copy: message,
      actionLabel: "Retry laptop camera",
      action: () => startBrowserCamera(activeCameraModeForAct()),
      secondaryLabel: "Try server OpenCV camera",
      secondaryAction: () => startOpenCVCamera(activeCameraModeForAct()),
      hint: "Open http://localhost:8000 (not an untrusted LAN IP) and allow camera access, or upload any local video.",
    });
  }

  function showErrorFallback(server) {
    if (state.act === 4 && state.act4View === "benchmarks") return;
    setFallback({
      eyebrow: "Preview unavailable",
      title: "Could not start preview source",
      copy: server.error || "The local preview could not start.",
      actionLabel: "Use browser laptop camera",
      action: () => startBrowserCamera(activeCameraModeForAct()),
      secondaryLabel: "Upload local video",
      secondaryAction: () => els.videoUploadInput.click(),
      hint: "Browser webcam mode works on Windows, WSL2, macOS, and Linux without OpenCV device setup.",
    });
  }

  function setFallback({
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

  /* ------------------------------------------------------------- preflight */

  function updatePreflightDot() {
    const checks = state.manifest?.checks || {};
    const values = Object.values(checks);
    const missing = values.some((item) => item.status === "missing");
    const warn = values.some((item) => item.status === "warn");
    els.preflightDot.className = `preflight-dot${missing ? " is-missing" : warn ? " is-warn" : ""}`;
  }

  function renderPreflight() {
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
    const wsCheck = document.createElement("div");
    wsCheck.className = `check-row is-${browserCamera?.isSupported() ? "ready" : "warn"}`;
    wsCheck.innerHTML = `
      <span class="check-dot"></span>
      <span class="check-copy"><strong>Browser getUserMedia API</strong><span>${
        browserCamera?.isSupported()
          ? "Available in this browser tab — ready for real-time laptop webcam capture"
          : "Unavailable on this origin (open via http://localhost:8000)"
      }</span></span>
      <span class="check-state">${browserCamera?.isSupported() ? "ready" : "warn"}</span>`;
    els.checkList.appendChild(wsCheck);
  }

  function openPreflight() {
    renderPreflight();
    if (typeof els.preflightDialog.showModal === "function") els.preflightDialog.showModal();
    else els.preflightDialog.setAttribute("open", "");
  }

  function updateFigureButton() {
    const figures = state.manifest?.figures || [];
    const available = figures.some((figure) => figure.exists);
    els.openFigures.disabled = !available;
    els.openFigures.title = available ? "" : "No PNGs were copied; Act 4 charts render directly from metrics";
  }

  function openFigures() {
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

  /* --------------------------------------------------------------- helpers */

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
      setMethod(state.method === "pos" ? "chrom" : "pos");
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

  async function postJson(url, body) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store",
    });
    if (!response.ok) {
      let detail = `Request failed (${response.status})`;
      try {
        const payload = await response.json();
        if (payload?.detail) detail = payload.detail;
      } catch {
        /* ignore */
      }
      throw new Error(detail);
    }
    return response.json();
  }

  function toast(message, tone = "info") {
    if (!message) return;
    while (els.toastStack.children.length >= 2) {
      els.toastStack.firstElementChild?.remove();
    }
    const node = document.createElement("div");
    node.className = `toast${tone === "error" ? " is-error" : tone === "warn" ? " is-warn" : ""}`;
    node.textContent = message;
    els.toastStack.appendChild(node);
    window.setTimeout(() => {
      node.style.opacity = "0";
      node.style.transform = "translateY(6px)";
      window.setTimeout(() => node.remove(), 220);
    }, 3000);
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }
})();
