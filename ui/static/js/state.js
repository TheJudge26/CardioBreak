/** Shared client state, DOM element cache, story copy, and manifest selectors. */

export const STORY = {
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

export const state = {
  manifest: null,
  app: null,
  act: 1,
  act4View: "benchmarks",
  stressPreset: "500k",
  stressInput: "raw",
  stressCodec: "jpeg",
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
  modulationMode: "additive",
  targetBpm: 105,
  draggingBpm: false,
  bpmThrottleTimer: null,
  mirror: true,
  cameraDeviceId: "",
  cameraBackend: "browser",
  browserCamera: null,
  server: null,
  lastStatus: null,
  lastErrorShown: null,
  polling: false,
  connectingCamera: false,
  uploading: false,
  streamRetryAt: 0,
  detection: { revealed: false, animation: null },
  attack: { revealed: false, animation: null },
  fallbackAction: null,
  fallbackSecondaryAction: null,
};

export const els = {};

export function currentPair() {
  if (!state.manifest) return null;
  return state.manifest.pairs.find((pair) => pair.id === state.pairId) || state.manifest.pairs[0] || null;
}

export function currentClip() {
  const pair = currentPair();
  return pair ? pair[state.clipKind] : null;
}

export function currentAttacked() {
  const pair = currentPair();
  return pair ? pair.attacked?.[state.variant] : null;
}

export function compareAvailable() {
  return Boolean(state.manifest?.pairs?.some((pair) => pair.has_compare));
}

export function hasUploadedClip() {
  return Boolean(state.server?.uploaded_clip);
}

export function activeCameraModeForAct(act = state.act) {
  if (act === 4) return "live_stress";
  if (act === 3) return "live_attack";
  return "camera";
}

export function isLiveCameraActive() {
  return Boolean(
    state.browserCamera?.running ||
    (state.server?.camera_started && ["camera", "live_attack", "live_stress"].includes(state.server?.mode)),
  );
}

export function firstPairWith(kind) {
  const pairs = state.manifest?.pairs || [];
  if (kind === "fake" || kind === "real") {
    return pairs.find((pair) => pair[kind]?.exists) || null;
  }
  if (kind === "compare") {
    return pairs.find((pair) => pair.has_compare) || null;
  }
  return null;
}

export function resetClientStateDefaults() {
  state.pairId = state.manifest?.default_pair || state.manifest?.pairs[0]?.id || null;
  state.variant = state.manifest?.default_variant || "b";
  state.clipKind = "fake";
  state.method = "pos";
  state.simulateDeepfake = false;
  state.leftMode = "simulated_fake";
  state.viewMode = "split";
  state.amplitude = 1.8;
  state.modulationMode = "additive";
  state.targetBpm = 105;
  state.stressPreset = "500k";
  state.stressInput = "raw";
  state.stressCodec = "jpeg";
  state.stressWindowSec = 10;
  state.pulseWindowSec = 15;
  state.focusedMetric = null;
  state.act4View = "benchmarks";
}
