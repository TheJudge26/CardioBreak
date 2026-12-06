/** Browser getUserMedia webcam capture and backpressured /ws/camera streaming client. */

export class BrowserCamera {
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
