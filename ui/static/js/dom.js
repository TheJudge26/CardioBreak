/** DOM querying, element caching, HTTP JSON requests, toasts, and formatting utilities. */

import { els } from "./state.js";

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

export function cacheElements() {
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
  els.detectorEngineWrap = $("#detector-engine-wrap");
  els.detectorEngine = $("#detector-engine");
  els.trainedDfdOption = $("#trained-dfd-option");
  els.liveDetectModel = $("#live-detect-model");
  els.liveDetectGate = $("#live-detect-gate");
  els.liveDetectGateLabel = $("#live-detect-gate-label");
  els.attackModelLabel = $("#attack-model-label");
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
  els.modulationModeGroup = $("#modulation-mode-group");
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
  els.stressCodecWrap = $("#stress-codec-wrap");
  els.stressCodec = $("#stress-codec");
  els.stressH264Option = $("#stress-h264-option");
  els.stressCodecStatus = $("#stress-codec-status");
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

export function delay(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

export async function postJson(url, body) {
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

export function toast(message, tone = "info") {
  if (!message || !els.toastStack) return;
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

export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function formatSignedDb(value, fallback = "--") {
  if (value == null) return fallback;
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
  return `${num >= 0 ? "+" : ""}${num.toFixed(1)} dB`;
}
