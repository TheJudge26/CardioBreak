/** SVG chart builders, sparkline/spectrum renderers, and benchmark hover tooltips. */

import { escapeHtml } from "./dom.js";
import { els } from "./state.js";

const SVG_NS = "http://www.w3.org/2000/svg";

export function drawWave(path, values, width, height) {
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

export function bpmToX(bpm, width) {
  const clamped = Math.max(42, Math.min(180, Number(bpm) || 42));
  return ((clamped - 42) / (180 - 42)) * width;
}

export function drawSpectrum(linePath, areaPath, peakLine, spec, width, height) {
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

export function showChartTooltip(event, html) {
  if (!els.chartTooltip || !els.resultsStage) return;
  els.chartTooltip.innerHTML = html;
  els.chartTooltip.hidden = false;
  const bounds = els.resultsStage.getBoundingClientRect();
  const x = Math.min(bounds.width - 190, Math.max(12, event.clientX - bounds.left + 12));
  const y = Math.min(bounds.height - 64, Math.max(12, event.clientY - bounds.top - 42));
  els.chartTooltip.style.left = `${x}px`;
  els.chartTooltip.style.top = `${y}px`;
}

export function hideChartTooltip() {
  if (els.chartTooltip) els.chartTooltip.hidden = true;
}

export function bindTooltip(node, html) {
  node.classList.add("chart-interactive");
  node.addEventListener("mouseenter", (e) => showChartTooltip(e, html));
  node.addEventListener("mousemove", (e) => showChartTooltip(e, html));
  node.addEventListener("mouseleave", hideChartTooltip);
}

export function shortAblation(label) {
  if (!label) return "";
  if (label.includes("Pivot")) return "+Pivot";
  if (label.includes("PLV")) return "+PLV";
  return "Coh";
}

function svgNode(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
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

function emptyChart(text) {
  const node = document.createElement("div");
  node.className = "figures-empty";
  node.textContent = text;
  return node;
}

function formatTick(value) {
  return Math.abs(value) >= 1 ? value.toFixed(1) : value.toFixed(2);
}

export function barChart(container, items, options) {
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

export function lineChart(container, rows, gate, liveSweep = []) {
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
