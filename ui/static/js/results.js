/** Act 4 Benchmarks tab: M1–M4 cards, interactive focus drilldown, and session strip. */

import { barChart, hideChartTooltip, lineChart, shortAblation } from "./charts.js";
import { escapeHtml, formatSignedDb } from "./dom.js";
import { els, state } from "./state.js";

function buildM3CollapseItems(m3, compactLabels) {
  const variants = m3.variants || {};
  return [
    { label: "Clean", value: m3.clean_auc, color: "#0f172a" },
    ...["a", "b", "c", "d"].map((key) => ({
      label: compactLabels ? key.toUpperCase() : (variants[key]?.label || `Var ${key.toUpperCase()}`),
      fullLabel: variants[key]?.label || `Variant ${key.toUpperCase()}`,
      value: variants[key]?.auc,
      ci: variants[key]?.auc_ci,
      color: key === "d" ? "#7c3aed" : key === "c" ? "#b42318" : key === "b" ? "#ea580c" : "#d97706",
      extra: `Bypass ${((variants[key]?.bypass ?? 0) * 100).toFixed(1)}% · PSNR ${Number(variants[key]?.psnr ?? 54.35).toFixed(1)} dB`,
    })),
  ].filter((item) => item.value != null);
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
    if (liveEntry?.score != null) return `${liveEntry.scoring_mode === "trained_dfd" ? "DFD" : "Proxy"} ${liveEntry.verdict}`;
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

export function renderResultCards() {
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

export function renderSessionStrip() {
  if (!els.sessionStrip) return;
  const log = state.server?.session_log || {};
  const pills = [];
  if (log.act1?.bpm != null) {
    const snr = log.act1.snr_db != null ? ` · ${formatSignedDb(log.act1.snr_db)}` : "";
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

function renderM1Detail(m1, log) {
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
    <div class="detail-kv"><span>Your Act 1 peak SNR</span><strong>${formatSignedDb(log.act1?.snr_db)}</strong></div>
    <p class="detail-note">POS projects orthogonal to specular reflection noise, cutting heart-rate error nearly in half compared to raw green intensity.</p>`;
}

function renderM2Detail(m2, log) {
  const modelLabel = (entry) => `${entry?.scoring_mode === "trained_dfd" ? "DFD" : "proxy"}, ${Number(entry?.gate ?? 0.50).toFixed(2)}`;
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
    <div class="detail-kv"><span>Your Real face (${modelLabel(log.act2_real)})</span><strong>${log.act2_real?.score != null ? `${Number(log.act2_real.score).toFixed(2)} (${log.act2_real.verdict})` : "Not run yet"}</strong></div>
    ${log.act2_uploaded?.score != null ? `<div class="detail-kv"><span>Uploaded clip (${modelLabel(log.act2_uploaded)})</span><strong>${Number(log.act2_uploaded.score).toFixed(2)} (${log.act2_uploaded.verdict})</strong></div>` : ""}
    <div class="detail-kv"><span>Your Sim. Fake (${modelLabel(log.act2_sim_fake)})</span><strong>${log.act2_sim_fake?.score != null ? `${Number(log.act2_sim_fake.score).toFixed(2)} (${log.act2_sim_fake.verdict})` : "Toggle in Act 2"}</strong></div>
    <p class="detail-note">Choose the webcam proxy (0.50 score threshold) or trained DFD classifier (0.65 UI score threshold) in Acts 2–3. The published benchmark's 0.65 ROC-AUC gate measures dataset performance.</p>`;
}

function renderM3Detail(m3, log) {
  const variants = m3.variants || {};
  const collapse = buildM3CollapseItems(m3, false);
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
    <div class="detail-kv"><span>Var D (Arterial Harmonic)</span><strong>${variants.d?.bypass != null ? `${(variants.d.bypass * 100).toFixed(1)}% bypass` : "Pending run"}</strong></div>
    <div class="detail-kv"><span>Your Act 3 run</span><strong>${log.act3 ? `${Number(log.act3.left_score).toFixed(2)} → ${Number(log.act3.right_score).toFixed(2)}` : "Not run yet"}</strong></div>
    <div class="detail-kv"><span>Your Act 3 PSNR</span><strong>${log.act3?.psnr_db != null ? `${Number(log.act3.psnr_db).toFixed(1)} dB` : "--"}</strong></div>
    <p class="detail-note">Injecting a feathered skin-matte pulse with TPDF dithering remains invisible (> 50 dB) yet fools physiological consistency detectors.</p>`;
}

function formatSweepRow(labelPrefix, row) {
  const valueText = row.snr_drop_db != null
    ? `ΔSNR -${Math.abs(row.snr_drop_db).toFixed(1)} dB`
    : `${row.psnr_db ?? "--"} dB`;
  return `<div class="detail-kv"><span>${labelPrefix} · ${escapeHtml(row.label)}</span><strong>${valueText}</strong></div>`;
}

function renderM4Detail(m4, log) {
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
        ...liveSweep.map((row) => formatSweepRow(`Live ${row.input_mode === "injected" ? "inj" : "raw"}`, row)),
        ...injSweep
          .filter((row) => !liveSweep.some((r) => r.preset === row.preset && r.input_mode === "injected"))
          .map((row) => formatSweepRow("Live inj", row)),
      ].join("")
    : '<p class="detail-note">Switch to <strong>Live Stress</strong> for Fast JPEG Sim on camera or clips. Upload a video and select Real H.264 yuv420p to verify temporal compression artifacts.</p>';
  els.detailSideCard.innerHTML = `
    <h4>Window &amp; Corneal Limits</h4>
    ${winRows}
    <div class="detail-kv"><span>Corneal IoU AUC</span><strong>${Number(corneal.iou_auc ?? 0.5078).toFixed(4)}</strong></div>
    <div class="detail-kv"><span>Corneal NCC AUC</span><strong>${Number(corneal.ncc_auc ?? 0.4375).toFixed(4)}</strong></div>
    <div class="detail-kv"><span>Median iris width</span><strong>${Number(corneal.median_iris_px ?? 17.6).toFixed(1)} px</strong></div>
    <h4>Your Live M4 Sweep</h4>
    ${sweepRows}`;
}

export function renderFocusedDetail(metricId) {
  const metrics = state.manifest?.metrics || {};
  const log = state.server?.session_log || {};
  els.chartDetailLegend.innerHTML = "";
  els.detailSideCard.innerHTML = "";

  if (metricId === "m1") renderM1Detail(metrics.m1 || {}, log);
  else if (metricId === "m2") renderM2Detail(metrics.m2 || {}, log);
  else if (metricId === "m3") renderM3Detail(metrics.m3 || {}, log);
  else renderM4Detail(metrics.m4 || {}, log);
}

export function renderCharts() {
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

  const collapse = buildM3CollapseItems(m3, true);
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

export function updateMetricsSource() {
  const metrics = state.manifest?.metrics || {};
  const measured = Object.values(metrics).filter((item) => item?.source === "measured").length;
  els.metricsSource.textContent = measured
    ? `${measured} measured milestone${measured === 1 ? "" : "s"} · saved artifacts`
    : "Published report metrics";
  els.act4Note.textContent = state.focusedMetric
    ? `Inspecting ${state.focusedMetric.toUpperCase()} · hover bars/points for exact values`
    : "Click M1–M4 cards to inspect · switch to Live Stress for real-time M4";
}

export function renderResults() {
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
