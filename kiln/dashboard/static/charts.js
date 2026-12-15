// Bespoke high-DPI interactive SVG charts for Kiln Observatory

import { escHtml, jobCaption, jobLabel, jobMeta } from "./job-labels.js";
export { escHtml };

export const PALETTE = [
  "#f59e0b", // ember gold
  "#06b6d4", // electric cyan
  "#10b981", // emerald
  "#a855f7", // violet
  "#f43f5e", // rose
  "#38bdf8", // sky
  "#fb923c", // orange
  "#84cc16", // lime
  "#ec4899", // pink
  "#6366f1", // indigo
];

export const STATUS_COLORS = {
  done: "#10b981",
  incorrect: "#f97316",
  crashed: "#f43f5e",
  invalid: "#ef4444",
  invalidated: "#94a3b8",
  cancelled: "#64748b",
  running: "#38bdf8",
  queued: "#6366f1",
};

export const LOWER_IS_BETTER = new Set([
  "t_step_wall_us",
  "itl_p50_ms",
  "itl_p90_ms",
  "ttft_s",
  "ttft_p50_ms",
  "max_logit_abs_diff",
  "e2e_latency_s",
  "denoise_step_ms",
  "rtf",
]);

// SVG text has no native ellipsis. Measure with the same font used in the chart.
let labelContext;
export function fitSvgLabel(text, maxWidth, font) {
  labelContext ??= document.createElement("canvas").getContext("2d");
  labelContext.font = font;
  if (labelContext.measureText(text).width <= maxWidth) return text;
  let prefix = "";
  for (const ch of text) {
    if (labelContext.measureText(prefix + ch + "…").width > maxWidth) break;
    prefix += ch;
  }
  return prefix.trimEnd() + "…";
}

export function fmtMetric(key, val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  const v = Number(val);
  if (key === "speedup" || key === "steady_speedup") return `${v.toFixed(3)}×`;
  if (key === "decode_tps" || key === "output_tput" || key === "active_decode_tps" || key === "prefill_tps" || key === "baseline_tps") {
    return v >= 10000 ? `${(v / 1000).toFixed(1)}k` : v.toFixed(1);
  }
  if (key === "spec_accept_length") return `${v.toFixed(2)} tok`;
  if (key === "t_step_wall_us") return `${(v / 1000).toFixed(2)} ms`;
  if (key === "itl_p90_ms" || key === "itl_p50_ms" || key === "ttft_p50_ms" || key === "denoise_step_ms") return `${v.toFixed(2)} ms`;
  if (key === "ttft_s" || key === "e2e_latency_s") return `${v.toFixed(2)} s`;
  if (key === "max_logit_abs_diff" || key === "ssim" || key === "latent_cosine") return v.toFixed(4);
  if (key === "variance_pct") return `${v.toFixed(2)}%`;
  return v.toFixed(3);
}

const ENTITY_COLOR_CACHE = {
  run: new Map(),
  agent: new Map(),
  tier: new Map([
    ["slow", "#f59e0b"],
    ["fast", "#06b6d4"],
    ["micro", "#a855f7"],
  ]),
};

function fnv1aHash(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

export function getEntityColor(kind, id) {
  const key = String(id || "unknown");
  const cache = ENTITY_COLOR_CACHE[kind] || (ENTITY_COLOR_CACHE[kind] = new Map());
  if (cache.has(key)) return cache.get(key);
  const col = PALETTE[fnv1aHash(`${kind}:${key}`) % PALETTE.length];
  cache.set(key, col);
  return col;
}

export function agentColorMap(agents, kind = "agent") {
  const map = new Map();
  [...new Set(agents)].sort().forEach((ag) => map.set(ag, getEntityColor(kind, ag)));
  return map;
}

function niceTicks(min, max, count = 5) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  if (min === max) {
    const pad = Math.abs(min) * 0.1 || 1;
    min -= pad;
    max += pad;
  }
  const range = max - min;
  const rough = range / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(rough));
  const norm = rough / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const start = Math.floor(min / step) * step;
  const ticks = [];
  for (let v = start; v <= max + step * 0.5; v += step) {
    ticks.push(Number(v.toPrecision(10)));
    if (ticks.length > 20) break;
  }
  return ticks;
}

function starPath(cx, cy, outerR, innerR) {
  const pts = [];
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? outerR : innerR;
    const angle = (Math.PI / 5) * i - Math.PI / 2;
    pts.push(`${(cx + r * Math.cos(angle)).toFixed(2)},${(cy + r * Math.sin(angle)).toFixed(2)}`);
  }
  return `M${pts.join(" L")} Z`;
}

function positionTooltip(tipEl, ev, html) {
  tipEl.innerHTML = html;
  tipEl.classList.remove("hidden");
  const pad = 14;
  const rect = tipEl.getBoundingClientRect();
  let x = ev.clientX + pad;
  let y = ev.clientY + pad;
  if (x + rect.width > window.innerWidth - 10) x = ev.clientX - rect.width - pad;
  if (y + rect.height > window.innerHeight - 10) y = ev.clientY - rect.height - pad;
  tipEl.style.left = `${Math.max(8, x)}px`;
  tipEl.style.top = `${Math.max(8, y)}px`;
}

export function hideTooltip(tipEl) {
  tipEl?.classList.add("hidden");
}

function tooltipJobLabel(job) {
  const label = jobLabel(job);
  const meta = jobMeta(job);
  return `<div class="tt-job"><strong>${escHtml(label)}</strong>${
    meta ? `<small>${escHtml(meta)}</small>` : ""
  }${
    label !== job.id ? `<small class="mono tt-k">${escHtml(job.id)}</small>` : ""
  }</div>`;
}

function jobTooltipHtml(job, runLabel, metricKey, agentProfiles = null) {
  const sp = job.speedup != null ? `${Number(job.speedup).toFixed(4)}×` : "—";
  const prof = agentProfiles?.[job.agent] || null;
  const badges = [];
  if (job.is_ensemble) badges.push(`<span class="badge amber">★ Ensemble (${job.parent_ids.length}P)</span>`);
  if (job.certified) badges.push(`<span class="badge pd">✓ Cert ×${job.certified_count || 1}</span>`);
  if (prof?.kind === "model" && prof.role) badges.push(`<span class="badge">${escHtml(prof.role)}</span>`);
  const extraVal = metricKey && metricKey !== "speedup"
    ? `<span class="tt-k">${escHtml(metricKey)}</span><span class="tt-v">${escHtml(fmtMetric(metricKey, job[metricKey]))}</span>`
    : "";
  const modelRow = prof?.display_model
    ? `<span class="tt-k">${prof.kind === "model" ? "Model / Think" : "Role"}</span><span class="tt-v">${escHtml(prof.display_model)}</span>`
    : "";
  return `
    <div class="tt-head">
      ${tooltipJobLabel(job)}
      <span class="status-badge status-${escHtml(job.status)}">${escHtml(job.status)}</span>
    </div>
    ${badges.length ? `<div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:6px">${badges.join("")}</div>` : ""}
    <div class="tt-grid">
      ${runLabel ? `<span class="tt-k">Run</span><span class="tt-v">${escHtml(runLabel)}</span>` : ""}
      <span class="tt-k">Agent / Tier</span><span class="tt-v">${escHtml(job.agent)} · ${escHtml(job.tier)}</span>
      ${modelRow}
      <span class="tt-k">Speedup</span><span class="tt-v" style="color:var(--accent-amber-text, var(--accent-amber))">${sp}</span>
      ${extraVal}
      <span class="tt-k">Decode / Prefill</span><span class="tt-v">${fmtMetric("decode_tps", job.decode_tps)} / ${fmtMetric("prefill_tps", job.prefill_tps)}</span>
      ${job.spec_accept_length != null ? `<span class="tt-k">Spec τ / Rate</span><span class="tt-v">${job.spec_accept_length.toFixed(2)} (${job.spec_accept_rate != null ? (job.spec_accept_rate * 100).toFixed(1) + "%" : "—"})</span>` : ""}
      ${job.variance_pct != null ? `<span class="tt-k">Variance</span><span class="tt-v">±${job.variance_pct.toFixed(2)}%</span>` : ""}
    </div>
    ${job.note ? `<div class="tt-note">${escHtml(job.note)}</div>` : ""}
    ${job.error ? `<div class="tt-note" style="color:var(--accent-rose)">${escHtml(job.error.slice(0, 180))}</div>` : ""}
  `;
}

export function classifyJobOutcome(job, metricKey) {
  const st = job.status || "done";
  if (st === "queued" || st === "running") return "pending";
  if (st === "cancelled") return "cancelled";
  if (st === "incorrect") return "incorrect";
  if (st === "crashed" || st === "invalid" || st === "invalidated") return "crashed";
  const rawVal = job[metricKey];
  if (st === "done" && rawVal !== null && rawVal !== undefined && Number.isFinite(Number(rawVal))) {
    return "valid";
  }
  return "missing_metric";
}

function buildStepEnvelope(pts, lowerBetter, maxX) {
  const envelope = [];
  let bestY = null;
  for (const pt of pts) {
    const improved = bestY === null || (lowerBetter ? pt.y < bestY : pt.y > bestY);
    if (improved) {
      if (bestY !== null) envelope.push({ x: pt.x, y: bestY, job: pt.job });
      bestY = pt.y;
      envelope.push({ x: pt.x, y: bestY, job: pt.job });
    }
  }
  if (bestY !== null && envelope.length && maxX > envelope[envelope.length - 1].x) {
    envelope.push({ x: maxX, y: bestY, job: envelope[envelope.length - 1].job });
  }
  return envelope;
}

/**
 * Hero Evolution Chart: Multi-run or single-run Trial Scatter + Best-so-Far Step Envelope
 */
export function renderEvolutionChart({
  host,
  legendHost,
  tooltipEl,
  seriesList, // [{ runId, label, color, jobs, agentProfiles }]
  agentProfiles = {},
  metricKey = "speedup",
  xMode = "time", // "time" | "step"
  colorBy = "agent", // "agent" | "tier" | "status" | "run"
  showVariance = true,
  showFailedRail = true,
  zoomDomain = null, // [x0, x1] | null
  selectedJobId = null,
  hiddenSeries = new Set(),
  onToggleSeries = null,
  onZoomChange = null,
  onSelectJob = null,
  onHoverJob = null,
}) {
  // Always abort previous window listeners before re-rendering.
  host._kilnAbort?.abort();
  host._kilnAbort = new AbortController();
  const { signal } = host._kilnAbort;

  const width = Math.max(host.clientWidth || 720, 360);
  const height = Math.max(host.clientHeight || 360, 260);
  const isCompare = seriesList.length > 1;
  const effectiveColorBy = isCompare ? "run" : colorBy;
  const lowerBetter = LOWER_IS_BETTER.has(metricKey);

  // Build points per series using unified outcome classifier.
  const allAgents = [];
  const allTiers = [];
  let missingMetricCount = 0;

  const prepared = seriesList.map((s) => {
    const sorted = [...s.jobs].sort((a, b) => ((a.submitted_at || 0) - (b.submitted_at || 0)) || a.id.localeCompare(b.id));
    const t0 = sorted.find((j) => j.submitted_at)?.submitted_at || 0;
    const validPts = [];
    const railPts = []; // incorrect | crashed | pending only (NOT missing_metric or cancelled)
    const seriesColor = s.color || getEntityColor("run", s.runId);
    const runHidden = effectiveColorBy === "run" && hiddenSeries.has(s.runId);

    sorted.forEach((job, idx) => {
      allAgents.push(job.agent);
      allTiers.push(job.tier);
      const x = xMode === "step"
        ? idx + 1
        : (job.submitted_at && t0 ? Math.max(0, (job.submitted_at - t0) / 3600) : idx * 0.05);
      const outcome = classifyJobOutcome(job, metricKey);
      const skey = effectiveColorBy === "run"
        ? s.runId
        : (effectiveColorBy === "tier" ? job.tier : (effectiveColorBy === "status" ? job.status : job.agent));
      if (runHidden || hiddenSeries.has(skey)) return;
      const seriesProfiles = s.agentProfiles || agentProfiles;
      if (outcome === "valid") {
        validPts.push({ x, y: Number(job[metricKey]), job, outcome, runId: s.runId, runLabel: s.label, seriesColor, agentProfiles: seriesProfiles });
      } else if (outcome === "missing_metric") {
        missingMetricCount++;
      } else if (outcome === "incorrect" || outcome === "crashed" || outcome === "pending") {
        railPts.push({ x, job, outcome, runId: s.runId, runLabel: s.label, seriesColor, agentProfiles: seriesProfiles });
      }
    });

    const maxSeriesX = Math.max(
      validPts.length ? validPts[validPts.length - 1].x : 0,
      railPts.length ? railPts[railPts.length - 1].x : 0
    );

    // Compute per-tier envelopes in single-run multi-tier mode so fast & slow never mix into one envelope!
    const distinctTiers = [...new Set(validPts.map((p) => p.job.tier))];
    const envelopes = [];
    if (!isCompare && distinctTiers.length > 1) {
      distinctTiers.forEach((tname) => {
        const tierPts = validPts.filter((p) => p.job.tier === tname);
        const env = buildStepEnvelope(tierPts, lowerBetter, maxSeriesX);
        if (env.length >= 2) {
          envelopes.push({
            label: `Best (${tname})`,
            tier: tname,
            color: getEntityColor("tier", tname),
            dashed: tname !== "slow",
            points: env,
          });
        }
      });
    } else {
      const env = buildStepEnvelope(validPts, lowerBetter, maxSeriesX);
      if (env.length >= 2) {
        envelopes.push({
          label: isCompare ? `${s.label}` : "Best-so-Far 包络",
          tier: distinctTiers[0] || "all",
          color: isCompare ? seriesColor : "#f59e0b",
          dashed: false,
          points: env,
        });
      }
    }

    return {
      ...s,
      color: seriesColor,
      validPts,
      failedPts: railPts,
      envelopes,
    };
  });

  const allValid = prepared.flatMap((s) => s.validPts);
  const allRail = showFailedRail ? prepared.flatMap((s) => s.failedPts) : [];
  const allEnvelopes = prepared.flatMap((s) => s.envelopes);

  const agColors = agentColorMap(allAgents, "agent");
  const tierColors = agentColorMap(allTiers, "tier");

  // Always render interactive legend even when all series are toggled off so the user can re-enable them!
  if (legendHost) {
    const items = [];
    const mkToggle = (key, dotHtml, labelHtml, tipText = "点击显示/隐藏该系列") => {
      const muted = hiddenSeries.has(key) ? "is-muted" : "";
      if (onToggleSeries) {
        return `<button type="button" class="legend-item legend-toggle ${muted}" data-series-key="${escHtml(key)}" title="${escHtml(tipText)}">${dotHtml}${labelHtml}</button>`;
      }
      return `<span class="legend-item" title="${escHtml(tipText)}">${dotHtml}${labelHtml}</span>`;
    };
    if (effectiveColorBy === "run") {
      prepared.forEach((s) => {
        items.push(mkToggle(s.runId, `<span class="legend-line" style="background:${s.color}"></span>`, escHtml(s.label)));
      });
    } else if (effectiveColorBy === "tier") {
      tierColors.forEach((col, name) => items.push(mkToggle(name, `<span class="legend-dot" style="background:${col}"></span>`, escHtml(name))));
    } else if (effectiveColorBy === "status") {
      ["done", "incorrect", "crashed", "running"].forEach((st) => items.push(mkToggle(st, `<span class="legend-dot" style="background:${STATUS_COLORS[st]}"></span>`, escHtml(st))));
    } else {
      const primaryProfiles = prepared[0]?.agentProfiles || agentProfiles || {};
      agColors.forEach((col, name) => {
        const prof = primaryProfiles[name];
        const tag = prof?.short_model && prof.reasoning_effort
          ? `${prof.short_model}[${prof.reasoning_effort}]`
          : prof?.short_tag;
        const subHtml = prof?.kind === "model" && tag
          ? ` <span class="legend-sub">${escHtml(tag)}</span>`
          : "";
        const tip = prof?.tooltip ? `${prof.tooltip}（点击显隐）` : `${name}（点击显隐）`;
        items.push(mkToggle(name, `<span class="legend-dot" style="background:${col}"></span>`, `<span class="legend-agent">${escHtml(name)}${subHtml}</span>`, tip));
      });
    }
    if (!isCompare) {
      allEnvelopes.forEach((env) => {
        const dashStyle = env.dashed ? `border-top:2px dashed ${env.color};background:transparent;height:0` : `background:${env.color}`;
        items.push(`<span class="legend-item"><span class="legend-line" style="${dashStyle}"></span>${escHtml(env.label)}</span>`);
      });
    }
    items.push(`<span class="legend-item"><span style="color:var(--accent-amber-text, var(--accent-amber));font-size:13px">★</span> Ensemble 合流</span>`);
    items.push(`<span class="legend-item"><span style="color:var(--accent-cyan-text, var(--accent-cyan));font-weight:700">◎</span> Verifier 认证</span>`);
    if (showFailedRail && allRail.length) {
      const incCnt = allRail.filter((p) => p.outcome === "incorrect").length;
      const crCnt = allRail.filter((p) => p.outcome === "crashed").length;
      const pendCnt = allRail.filter((p) => p.outcome === "pending").length;
      const railParts = [];
      if (incCnt) railParts.push(`<span style="color:var(--accent-orange)">×</span> Incorrect (${incCnt})`);
      if (crCnt) railParts.push(`<span style="color:var(--accent-rose-text, var(--accent-rose))">△</span> Crash/Invalid (${crCnt})`);
      if (pendCnt) railParts.push(`<span style="color:var(--accent-cyan-text, var(--accent-cyan))">○</span> Pending (${pendCnt})`);
      items.push(`<span class="legend-item">${railParts.join(" &nbsp;")}</span>`);
    }
    if (missingMetricCount > 0) {
      items.push(`<span class="legend-item" style="color:var(--text-muted)">(${missingMetricCount} done 未采集 ${escHtml(metricKey)})</span>`);
    }
    legendHost.innerHTML = items.join("");
    if (onToggleSeries) {
      legendHost.querySelectorAll(".legend-toggle").forEach((btn) => {
        btn.addEventListener("click", () => onToggleSeries(btn.getAttribute("data-series-key")));
      });
    }
  }

  if (!allValid.length && !allRail.length) {
    host.innerHTML = `<div class="empty-state">${hiddenSeries.size ? "当前所有图例系列均已隐藏，点击上方图例重新显示。" : `当前筛选条件下暂无可绘制的指标数据${missingMetricCount ? `（有 ${missingMetricCount} 条 Done 记录未采集 ${escHtml(metricKey)}）` : "（可切换 Tier 或指标）"}。`}</div>`;
    return;
  }

  const pointColor = (pt) => {
    if (effectiveColorBy === "run") return pt.seriesColor;
    if (effectiveColorBy === "tier") return tierColors.get(pt.job.tier) || "#38bdf8";
    if (effectiveColorBy === "status") return STATUS_COLORS[pt.job.status] || "#10b981";
    return agColors.get(pt.job.agent) || "#f59e0b";
  };

  // X & Y domains (include visible envelope Y values so zoomed step envelopes never clip out of view)
  const allXs = [...allValid.map((p) => p.x), ...allRail.map((p) => p.x)];
  let xMin = Math.min(...allXs);
  let xMax = Math.max(...allXs);
  if (xMin === xMax) xMax = xMin + 1;
  if (zoomDomain && zoomDomain[1] > zoomDomain[0]) {
    [xMin, xMax] = zoomDomain;
  }

  const visValid = allValid.filter((p) => p.x >= xMin && p.x <= xMax);
  const visEnvYs = [];
  allEnvelopes.forEach((env) => {
    for (let i = 0; i < env.points.length; i++) {
      const p = env.points[i];
      if (p.x >= xMin && p.x <= xMax) visEnvYs.push(p.y);
      else if (i > 0 && env.points[i - 1].x < xMin && p.x > xMin) visEnvYs.push(env.points[i - 1].y);
    }
  });
  const ys = [...(visValid.length ? visValid : allValid).map((p) => p.y), ...visEnvYs];
  let yMin = ys.length ? Math.min(...ys) : 0.9;
  let yMax = ys.length ? Math.max(...ys) : 1.2;
  if (metricKey === "speedup" || metricKey === "steady_speedup") {
    yMin = Math.min(yMin, 0.96);
    yMax = Math.max(yMax, 1.05);
  }
  const yPad = (yMax - yMin) * 0.12 || 0.05;
  yMin = Math.max(0, yMin - yPad);
  yMax = yMax + yPad;

  const railH = showFailedRail && allRail.length ? 26 : 0;
  const pad = { top: 16, right: 20, bottom: 34 + railH, left: 62 };
  const plotW = Math.max(100, width - pad.left - pad.right);
  const plotH = Math.max(100, height - pad.top - pad.bottom);

  const sx = (x) => pad.left + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * plotW;
  const sy = (y) => pad.top + (1 - (y - yMin) / Math.max(1e-9, yMax - yMin)) * plotH;

  const xTicks = niceTicks(xMin, xMax, 7);
  const yTicks = niceTicks(yMin, yMax, 5);

  const clipId = `clip-evo-${Math.random().toString(36).slice(2, 8)}`;

  let svgParts = [
    `<svg class="kiln-svg" viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">`,
    `<defs>`,
    `<clipPath id="${clipId}"><rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH + railH + 8}" /></clipPath>`,
  ];
  allEnvelopes.forEach((env, idx) => {
    svgParts.push(`
      <linearGradient id="envGrad-${clipId}-${idx}" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${env.color}" stop-opacity="${isCompare ? "0.10" : "0.20"}" />
        <stop offset="100%" stop-color="${env.color}" stop-opacity="0.01" />
      </linearGradient>
    `);
  });
  svgParts.push(`</defs>`);

  // Grid & Axes
  yTicks.forEach((t) => {
    const py = sy(t);
    if (py < pad.top - 2 || py > pad.top + plotH + 2) return;
    svgParts.push(`<line class="grid-line" x1="${pad.left}" y1="${py}" x2="${pad.left + plotW}" y2="${py}" />`);
    svgParts.push(`<text class="axis-text" x="${pad.left - 8}" y="${py + 3.5}" text-anchor="end">${escHtml(fmtMetric(metricKey, t))}</text>`);
  });

  xTicks.forEach((t) => {
    const px = sx(t);
    if (px < pad.left - 2 || px > pad.left + plotW + 2) return;
    svgParts.push(`<line class="grid-line" x1="${px}" y1="${pad.top}" x2="${px}" y2="${pad.top + plotH}" />`);
    const lbl = xMode === "step" ? `#${Math.round(t)}` : `${t.toFixed(1)}h`;
    svgParts.push(`<text class="axis-text" x="${px}" y="${pad.top + plotH + railH + 18}" text-anchor="middle">${lbl}</text>`);
  });

  // 1.0x baseline dashed line for speedup metrics
  if ((metricKey === "speedup" || metricKey === "steady_speedup") && 1.0 >= yMin && 1.0 <= yMax) {
    const bY = sy(1.0);
    svgParts.push(`<line class="baseline-line" x1="${pad.left}" y1="${bY}" x2="${pad.left + plotW}" y2="${bY}" />`);
    svgParts.push(`<rect x="${pad.left + 6}" y="${bY - 17}" width="84" height="14" rx="4" fill="var(--bg-panel)" fill-opacity="0.88" stroke="rgba(245,158,11,0.35)" stroke-width="0.8" />`);
    svgParts.push(`<text class="axis-text" x="${pad.left + 12}" y="${bY - 7}" text-anchor="start" style="fill:var(--accent-amber-text, var(--accent-amber));font-size:9.5px">Baseline 1.00×</text>`);
  }

  // Event rail divider (failures + pending)
  const railCenterY = pad.top + plotH + 14;
  if (railH > 0) {
    svgParts.push(`<rect x="${pad.left}" y="${pad.top + plotH + 3}" width="${plotW}" height="${railH - 4}" rx="4" fill="rgba(244,63,94,0.04)" stroke="var(--border)" stroke-dasharray="3 3" />`);
    svgParts.push(`<text class="axis-text" x="${pad.left - 8}" y="${railCenterY + 3}" text-anchor="end" style="fill:var(--text-muted);font-size:9.5px">Events</text>`);
  }

  // Interactive plot group (clipped)
  svgParts.push(`<g clip-path="url(#${clipId})">`);

  // Running-best step envelopes + gradient area
  allEnvelopes.forEach((env, idx) => {
    if (env.points.length < 2) return;
    const lineD = env.points.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(2)},${sy(p.y).toFixed(2)}`).join(" ");
    const baseEdgeY = lowerBetter ? pad.top : pad.top + plotH;
    const areaD = `${lineD} L${sx(env.points[env.points.length - 1].x).toFixed(2)},${baseEdgeY} L${sx(env.points[0].x).toFixed(2)},${baseEdgeY} Z`;
    if (!isCompare && !env.dashed) {
      svgParts.push(`<path d="${areaD}" fill="url(#envGrad-${clipId}-${idx})" pointer-events="none" />`);
    }
    const dashAttr = env.dashed ? `stroke-dasharray="6 4"` : "";
    svgParts.push(`<path d="${lineD}" fill="none" stroke="${env.color}" stroke-width="${isCompare ? 2.4 : 2.5}" ${dashAttr} stroke-linejoin="round" pointer-events="none" />`);
  });

  // Variance whiskers
  if (showVariance && (metricKey === "speedup" || metricKey === "decode_tps" || metricKey === "steady_speedup")) {
    allValid.forEach((pt) => {
      const vp = pt.job.variance_pct;
      if (!vp || vp <= 0.1 || pt.x < xMin || pt.x > xMax) return;
      const delta = pt.y * (Math.min(vp, 25) / 100);
      const px = sx(pt.x);
      const y1 = sy(pt.y + delta);
      const y2 = sy(Math.max(0, pt.y - delta));
      svgParts.push(`<line x1="${px.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${px.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${pointColor(pt)}" stroke-opacity="0.32" stroke-width="1.4" pointer-events="none" />`);
    });
  }

  // Scatter glyphs (wrapped with transparent r=10 hit targets for dense cluster precision)
  allValid.forEach((pt, idx) => {
    if (pt.x < xMin - 0.001 || pt.x > xMax + 0.001) return;
    const cx = sx(pt.x);
    const cy = sy(pt.y);
    const col = pointColor(pt);
    const isSlow = pt.job.tier === "slow";
    const isEns = pt.job.is_ensemble;
    const isCert = pt.job.certified;
    const isSel = selectedJobId && pt.job.id === selectedJobId;
    const jidAttr = escHtml(pt.job.id);

    const gInner = [];
    gInner.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="10" fill="transparent" />`);
    if (isSel) {
      gInner.push(`<circle class="plot-selected-ring" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="11" fill="none" stroke="var(--accent-cyan)" stroke-width="2" pointer-events="none" />`);
    }
    if (isCert) {
      gInner.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isEns ? 9.5 : 7.5}" fill="none" stroke="var(--accent-cyan-text, #22d3ee)" stroke-width="1.6" stroke-opacity="0.85" pointer-events="none" />`);
    }
    if (isEns) {
      gInner.push(`<path class="plot-glyph" d="${starPath(cx, cy, 7.2, 3.3)}" fill="${col}" stroke="var(--chart-point-stroke, #080c14)" stroke-width="1" opacity="0.95" />`);
    } else if (isSlow) {
      const r = 5.4;
      gInner.push(`<polygon class="plot-glyph" points="${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}" fill="${col}" stroke="var(--chart-point-stroke, #080c14)" stroke-width="1" opacity="0.9" />`);
    } else {
      gInner.push(`<circle class="plot-glyph" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.3" fill="${col}" stroke="var(--chart-point-stroke, #080c14)" stroke-width="0.9" opacity="0.58" />`);
    }
    svgParts.push(`<g class="plot-point ${isSel ? "is-selected" : ""}" data-pidx="${idx}" data-kind="valid" data-job-id="${jidAttr}">${gInner.join("")}</g>`);
  });

  // Event rail glyphs (incorrect / crashed / pending) with generous r=9 hit targets
  allRail.forEach((pt, idx) => {
    if (pt.x < xMin - 0.001 || pt.x > xMax + 0.001) return;
    const cx = sx(pt.x);
    const cy = railCenterY;
    const jidAttr = escHtml(pt.job.id);
    let glyph = "";
    if (pt.outcome === "incorrect") {
      const r = 3.6;
      glyph = `<path class="plot-glyph" d="M${cx - r},${cy - r} L${cx + r},${cy + r} M${cx + r},${cy - r} L${cx - r},${cy + r}" stroke="#f97316" stroke-width="1.7" opacity="0.85" />`;
    } else if (pt.outcome === "pending") {
      glyph = `<circle class="plot-glyph" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.8" fill="none" stroke="#38bdf8" stroke-width="1.7" opacity="0.9" />`;
    } else {
      const r = 4.1;
      glyph = `<polygon class="plot-glyph" points="${cx},${cy - r} ${cx + r},${cy + r} ${cx - r},${cy + r}" fill="#f43f5e" opacity="0.78" />`;
    }
    svgParts.push(`<g class="plot-point" data-pidx="${idx}" data-kind="failed" data-job-id="${jidAttr}"><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="9" fill="transparent" />${glyph}</g>`);
  });

  // Crosshair & brush selection overlay
  svgParts.push(`<line id="evoCrossX-${clipId}" x1="0" y1="${pad.top}" x2="0" y2="${pad.top + plotH + railH}" stroke="rgba(148,163,184,0.35)" stroke-dasharray="3 3" visibility="hidden" pointer-events="none" />`);
  svgParts.push(`<rect id="evoBrush-${clipId}" x="0" y="${pad.top}" width="0" height="${plotH}" fill="rgba(6,182,212,0.16)" stroke="var(--accent-cyan)" stroke-width="1" visibility="hidden" pointer-events="none" />`);
  svgParts.push(`</g>`);

  svgParts.push(`</svg>`);
  host.innerHTML = svgParts.join("");

  const svg = host.querySelector("svg");
  const crossX = svg.querySelector(`#evoCrossX-${clipId}`);
  const brushRect = svg.querySelector(`#evoBrush-${clipId}`);

  // Hover & click handlers on points
  svg.querySelectorAll(".plot-point").forEach((el) => {
    const kind = el.getAttribute("data-kind");
    const idx = Number(el.getAttribute("data-pidx"));
    const pt = kind === "valid" ? allValid[idx] : allRail[idx];
    if (!pt) return;
    el.addEventListener("mouseenter", (ev) => {
      const px = sx(pt.x);
      crossX.setAttribute("x1", px);
      crossX.setAttribute("x2", px);
      crossX.setAttribute("visibility", "visible");
      positionTooltip(tooltipEl, ev, jobTooltipHtml(pt.job, isCompare ? pt.runLabel : null, metricKey, pt.agentProfiles));
      onHoverJob?.(pt.job.id);
    });
    el.addEventListener("mousemove", (ev) => {
      positionTooltip(tooltipEl, ev, jobTooltipHtml(pt.job, isCompare ? pt.runLabel : null, metricKey, pt.agentProfiles));
    });
    el.addEventListener("mouseleave", () => {
      crossX.setAttribute("visibility", "hidden");
      hideTooltip(tooltipEl);
      onHoverJob?.(null);
    });
    el.addEventListener("click", (ev) => {
      ev.stopPropagation();
      hideTooltip(tooltipEl);
      onSelectJob?.(pt.runId, pt.job.id);
    });
  });

  // Brush-to-zoom on drag + double-click to reset (scoped cleanly via AbortController signal)
  if (onZoomChange) {
    let dragStart = null;
    svg.addEventListener("dblclick", (ev) => {
      if (ev.target.closest(".plot-point")) return;
      if (zoomDomain) onZoomChange(null);
    });
    svg.addEventListener("mousedown", (ev) => {
      if (ev.target.closest(".plot-point")) return;
      const rect = svg.getBoundingClientRect();
      const lx = ((ev.clientX - rect.left) / rect.width) * width;
      if (lx < pad.left || lx > pad.left + plotW) return;
      dragStart = lx;
      brushRect.setAttribute("x", lx);
      brushRect.setAttribute("width", 0);
      brushRect.setAttribute("visibility", "visible");
    });
    window.addEventListener("mousemove", (ev) => {
      if (dragStart === null) return;
      const rect = svg.getBoundingClientRect();
      const lx = Math.max(pad.left, Math.min(pad.left + plotW, ((ev.clientX - rect.left) / rect.width) * width));
      brushRect.setAttribute("x", Math.min(dragStart, lx));
      brushRect.setAttribute("width", Math.abs(lx - dragStart));
    }, { signal });
    window.addEventListener("mouseup", (ev) => {
      if (dragStart === null) return;
      const rect = svg.getBoundingClientRect();
      const lx = Math.max(pad.left, Math.min(pad.left + plotW, ((ev.clientX - rect.left) / rect.width) * width));
      const dStart = dragStart;
      dragStart = null;
      brushRect.setAttribute("visibility", "hidden");
      if (Math.abs(lx - dStart) > 14) {
        const px0 = Math.min(dStart, lx);
        const px1 = Math.max(dStart, lx);
        const nx0 = xMin + ((px0 - pad.left) / plotW) * (xMax - xMin);
        const nx1 = xMin + ((px1 - pad.left) / plotW) * (xMax - xMin);
        onZoomChange([nx0, nx1]);
      }
    }, { signal });
  }
}

/**
 * 2D Multi-Objective Pareto Trade-off Chart
 */
export function renderParetoChart({
  host,
  tooltipEl,
  runId,
  jobs,
  xKey = "decode_tps",
  yKey = "prefill_tps",
  onSelectJob = null,
  onHoverJob = null,
}) {
  const width = Math.max(host.clientWidth || 380, 260);
  const height = Math.max(host.clientHeight || 280, 220);
  const pts = jobs
    .filter((j) => j.status === "done" && Number.isFinite(Number(j[xKey])) && Number.isFinite(Number(j[yKey])))
    .map((j) => ({ x: Number(j[xKey]), y: Number(j[yKey]), job: j }));

  if (!pts.length) {
    host.innerHTML = `<div class="empty-state-sm">所选指标组合 (${escHtml(xKey)} vs ${escHtml(yKey)}) 暂无足够成对数据。</div>`;
    return;
  }

  const xLower = LOWER_IS_BETTER.has(xKey);
  const yLower = LOWER_IS_BETTER.has(yKey);

  // Compute 2D non-dominated frontier
  const frontier = pts.filter((p) => !pts.some((o) => {
    if (o.job.id === p.job.id) return false;
    const xBetterEq = xLower ? o.x <= p.x + 1e-12 : o.x >= p.x - 1e-12;
    const yBetterEq = yLower ? o.y <= p.y + 1e-12 : o.y >= p.y - 1e-12;
    const xStrict = xLower ? o.x < p.x - 1e-12 : o.x > p.x + 1e-12;
    const yStrict = yLower ? o.y < p.y - 1e-12 : o.y > p.y + 1e-12;
    return xBetterEq && yBetterEq && (xStrict || yStrict);
  })).sort((a, b) => a.x - b.x);
  const frontierSet = new Set(frontier.map((p) => p.job.id));

  let xMin = Math.min(...pts.map((p) => p.x));
  let xMax = Math.max(...pts.map((p) => p.x));
  let yMin = Math.min(...pts.map((p) => p.y));
  let yMax = Math.max(...pts.map((p) => p.y));
  const xPad = (xMax - xMin) * 0.1 || 1;
  const yPad = (yMax - yMin) * 0.12 || 0.1;
  xMin -= xPad; xMax += xPad; yMin = Math.max(0, yMin - yPad); yMax += yPad;

  const pad = { top: 14, right: 16, bottom: 32, left: 56 };
  const plotW = Math.max(80, width - pad.left - pad.right);
  const plotH = Math.max(80, height - pad.top - pad.bottom);
  const sx = (v) => pad.left + ((v - xMin) / Math.max(1e-9, xMax - xMin)) * plotW;
  const sy = (v) => pad.top + (1 - (v - yMin) / Math.max(1e-9, yMax - yMin)) * plotH;

  const agColors = agentColorMap(pts.map((p) => p.job.agent));
  const parts = [`<svg class="kiln-svg" viewBox="0 0 ${width} ${height}">`];

  niceTicks(yMin, yMax, 4).forEach((t) => {
    const py = sy(t);
    if (py < pad.top - 2 || py > pad.top + plotH + 2) return;
    parts.push(`<line class="grid-line" x1="${pad.left}" y1="${py}" x2="${pad.left + plotW}" y2="${py}" />`);
    parts.push(`<text class="axis-text" x="${pad.left - 6}" y="${py + 3}" text-anchor="end">${escHtml(fmtMetric(yKey, t))}</text>`);
  });
  niceTicks(xMin, xMax, 4).forEach((t) => {
    const px = sx(t);
    if (px < pad.left - 2 || px > pad.left + plotW + 2) return;
    parts.push(`<line class="grid-line" x1="${px}" y1="${pad.top}" x2="${px}" y2="${pad.top + plotH}" />`);
    parts.push(`<text class="axis-text" x="${px}" y="${pad.top + plotH + 16}" text-anchor="middle">${escHtml(fmtMetric(xKey, t))}</text>`);
  });

  if (frontier.length >= 2) {
    const fd = frontier.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    parts.push(`<path d="${fd}" fill="none" stroke="var(--accent-amber)" stroke-width="2" stroke-dasharray="5 3" />`);
  }

  pts.forEach((p, idx) => {
    const cx = sx(p.x);
    const cy = sy(p.y);
    const isF = frontierSet.has(p.job.id);
    const col = isF ? "#f59e0b" : (agColors.get(p.job.agent) || "#64748b");
    const jidAttr = escHtml(p.job.id);
    const halo = isF ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="8.5" fill="rgba(245,158,11,0.18)" pointer-events="none" />` : "";
    parts.push(`<g class="plot-point" data-idx="${idx}" data-job-id="${jidAttr}"><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="9" fill="transparent" />${halo}<circle class="plot-glyph" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isF ? 5.2 : 3.7}" fill="${col}" stroke="var(--chart-point-stroke, #080c14)" stroke-width="0.9" opacity="${isF ? 1 : 0.6}" /></g>`);
  });

  parts.push(`</svg>`);
  host.innerHTML = parts.join("");

  host.querySelectorAll(".plot-point").forEach((el) => {
    const p = pts[Number(el.getAttribute("data-idx"))];
    el.addEventListener("mouseenter", (ev) => {
      positionTooltip(tooltipEl, ev, jobTooltipHtml(p.job, null, yKey));
      onHoverJob?.(p.job.id);
    });
    el.addEventListener("mousemove", (ev) => positionTooltip(tooltipEl, ev, jobTooltipHtml(p.job, null, yKey)));
    el.addEventListener("mouseleave", () => {
      hideTooltip(tooltipEl);
      onHoverJob?.(null);
    });
    el.addEventListener("click", () => { hideTooltip(tooltipEl); onSelectJob?.(runId, p.job.id); });
  });
}

/**
 * Top 5 Champions M-Regime & Steady Speedups Diverging Bar Chart
 */
export function renderRegimeBucketsChart({ host, tooltipEl, runId, jobs, onSelectJob = null, onHoverJob = null }) {
  const top = jobs
    .filter((j) => j.status === "done" && j.speedup != null)
    .sort((a, b) => b.speedup - a.speedup)
    .slice(0, 5);

  if (!top.length) {
    host.innerHTML = `<div class="empty-state-sm">暂无已完成的候选数据。</div>`;
    return;
  }

  // Collect active regime keys across top jobs
  const candidateKeys = [
    { key: "speedup", label: "Overall", get: (j) => j.speedup },
    { key: "steady_speedup", label: "Steady", get: (j) => j.steady_speedup },
    { key: "decode_small", label: "M≤48", get: (j) => j.bucket_speedups?.decode_small },
    { key: "decode_mid", label: "M49-256", get: (j) => j.bucket_speedups?.decode_mid },
    { key: "decode_verify_65_128", label: "Ver65-128", get: (j) => j.bucket_speedups?.decode_verify_65_128 },
    { key: "prefill_large", label: "Prefill>512", get: (j) => j.bucket_speedups?.prefill_large },
  ].filter((k) => top.some((j) => Number.isFinite(Number(k.get(j)))));

  const width = Math.max(host.clientWidth || 380, 260);
  const height = Math.max(host.clientHeight || 280, 220);
  const legendCols = Math.min(top.length, Math.max(1, Math.floor(width / 170)));
  const legendW = width / legendCols;
  const legendFont = "500 11px system-ui, sans-serif";
  const pad = { top: 18 * Math.ceil(top.length / legendCols) + 10, right: 14, bottom: 26, left: 46 };
  const plotW = Math.max(80, width - pad.left - pad.right);
  const plotH = Math.max(80, height - pad.top - pad.bottom);

  const vals = top.flatMap((j) => candidateKeys.map((k) => Number(k.get(j))).filter(Number.isFinite));
  const yMin = Math.min(0.85, Math.min(...vals) - 0.04);
  const yMax = Math.max(1.12, Math.max(...vals) + 0.05);
  const sy = (v) => pad.top + (1 - (v - yMin) / Math.max(1e-9, yMax - yMin)) * plotH;
  const baseY = sy(1.0);

  const parts = [`<svg class="kiln-svg" viewBox="0 0 ${width} ${height}">`];
  niceTicks(yMin, yMax, 4).forEach((t) => {
    const py = sy(t);
    if (py < pad.top - 2 || py > pad.top + plotH + 2) return;
    parts.push(`<line class="grid-line" x1="${pad.left}" y1="${py}" x2="${pad.left + plotW}" y2="${py}" />`);
    parts.push(`<text class="axis-text" x="${pad.left - 6}" y="${py + 3}" text-anchor="end">${t.toFixed(2)}×</text>`);
  });
  parts.push(`<line class="baseline-line" x1="${pad.left}" y1="${baseY}" x2="${pad.left + plotW}" y2="${baseY}" />`);

  // Wrap the legend into rows so each experiment keeps a readable label.
  top.forEach((j, i) => {
    const lx = (i % legendCols) * legendW + 2;
    const ly = Math.floor(i / legendCols) * 18 + 4;
    const label = fitSvgLabel(jobLabel(j), legendW - 24, legendFont);
    parts.push(`<g transform="translate(${lx},${ly})">
      <title>${escHtml(jobCaption(j))}</title>
      <rect width="8" height="8" rx="2" fill="${PALETTE[i % PALETTE.length]}" />
      <text x="13" y="8" fill="var(--text-secondary)" style="font:${legendFont}">${escHtml(label)}</text>
    </g>`);
  });

  const groupW = plotW / Math.max(1, candidateKeys.length);
  const barW = Math.max(5, Math.min(14, (groupW - 14) / Math.max(1, top.length)));

  candidateKeys.forEach((k, gIdx) => {
    const gx = pad.left + gIdx * groupW + groupW / 2;
    parts.push(`<text class="axis-text" x="${gx}" y="${pad.top + plotH + 16}" text-anchor="middle">${escHtml(k.label)}</text>`);
    const totalBarsW = top.length * (barW + 2) - 2;
    const startX = gx - totalBarsW / 2;
    top.forEach((j, jIdx) => {
      const val = Number(k.get(j));
      if (!Number.isFinite(val)) return;
      const bx = startX + jIdx * (barW + 2);
      const yVal = sy(val);
      const rectY = Math.min(baseY, yVal);
      const rectH = Math.max(2, Math.abs(yVal - baseY));
      const fill = val < 1.0 ? "#f43f5e" : PALETTE[jIdx % PALETTE.length];
      parts.push(`<rect class="plot-point plot-glyph" data-jidx="${jIdx}" data-job-id="${escHtml(j.id)}" data-klabel="${escHtml(k.label)}" data-val="${val.toFixed(4)}" x="${bx.toFixed(1)}" y="${rectY.toFixed(1)}" width="${barW.toFixed(1)}" height="${rectH.toFixed(1)}" rx="2" fill="${fill}" opacity="0.88" />`);
    });
  });

  parts.push(`</svg>`);
  host.innerHTML = parts.join("");

  host.querySelectorAll(".plot-point").forEach((el) => {
    const j = top[Number(el.getAttribute("data-jidx"))];
    const lbl = el.getAttribute("data-klabel");
    const val = el.getAttribute("data-val");
    el.addEventListener("mouseenter", (ev) => {
      onHoverJob?.(j.id);
      positionTooltip(tooltipEl, ev, `
        <div class="tt-head">${tooltipJobLabel(j)}<span class="badge amber">${escHtml(lbl)}: ${val}×</span></div>
        <div class="tt-grid">
          <span class="tt-k">Agent</span><span class="tt-v">${escHtml(j.agent)}</span>
          <span class="tt-k">Overall Speedup</span><span class="tt-v">${fmtMetric("speedup", j.speedup)}</span>
          <span class="tt-k">Cold / Steady TPS</span><span class="tt-v">${fmtMetric("decode_tps", j.cold_repeat_tps)} / ${fmtMetric("decode_tps", j.steady_decode_tps)}</span>
        </div>
      `);
    });
    el.addEventListener("mouseleave", () => {
      hideTooltip(tooltipEl);
      onHoverJob?.(null);
    });
    el.addEventListener("click", () => { hideTooltip(tooltipEl); onSelectJob?.(runId, j.id); });
  });
}

/**
 * Per-Agent Stacked Outcome Bars & Personal Best
 */
export function renderAgentActivityChart({ host, jobs }) {
  const byAgent = new Map();
  for (const j of jobs) {
    const ag = j.agent || "unknown";
    if (!byAgent.has(ag)) {
      byAgent.set(ag, { agent: ag, cert: 0, done: 0, incorrect: 0, crashed: 0, total: 0, best: null });
    }
    const row = byAgent.get(ag);
    row.total++;
    if (j.status === "done") {
      if (j.certified) row.cert++;
      else row.done++;
      if (j.speedup != null && (row.best === null || j.speedup > row.best)) row.best = j.speedup;
    } else if (j.status === "incorrect") {
      row.incorrect++;
    } else if (j.status !== "queued" && j.status !== "running") {
      row.crashed++;
    }
  }
  const rows = [...byAgent.values()].sort((a, b) => (b.best || 0) - (a.best || 0) || b.total - a.total).slice(0, 7);
  if (!rows.length) {
    host.innerHTML = `<div class="empty-state-sm">暂无 Agent 提交记录。</div>`;
    return;
  }

  const maxTotal = Math.max(...rows.map((r) => r.total), 1);
  host.innerHTML = `<div style="display:flex;flex-direction:column;gap:7px;padding-top:2px;">` + rows.map((r) => {
    const pct = (n) => ((n / maxTotal) * 100).toFixed(1);
    const bestStr = r.best != null ? `${r.best.toFixed(3)}×` : "—";
    return `
      <div style="display:grid;grid-template-columns:82px minmax(0,1fr) 54px;gap:8px;align-items:center;font-size:11.5px;">
        <span class="mono" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--text-secondary)" title="${escHtml(r.agent)}">${escHtml(r.agent)}</span>
        <div style="display:flex;height:12px;border-radius:4px;overflow:hidden;background:var(--bg-input);border:1px solid var(--border)" title="Cert:${r.cert} Done:${r.done} Inc:${r.incorrect} Crash:${r.crashed}">
          ${r.cert ? `<div style="width:${pct(r.cert)}%;background:#22d3ee"></div>` : ""}
          ${r.done ? `<div style="width:${pct(r.done)}%;background:#10b981"></div>` : ""}
          ${r.incorrect ? `<div style="width:${pct(r.incorrect)}%;background:#f97316"></div>` : ""}
          ${r.crashed ? `<div style="width:${pct(r.crashed)}%;background:#f43f5e"></div>` : ""}
        </div>
        <span class="mono num" style="text-align:right;font-weight:700;color:${r.best >= 1.1 ? "var(--accent-amber-text, var(--accent-amber))" : "var(--text-primary)"}">${bestStr}</span>
      </div>
    `;
  }).join("") + `</div>`;
}

/**
 * Baseline TPS Stability Sparkline with Engine Boot ID Restart Markers
 */
export function renderBaselineStabilityChart({ host, jobs }) {
  const pts = jobs
    .filter((j) => Number.isFinite(Number(j.baseline_tps)) && Number(j.baseline_tps) > 0)
    .sort((a, b) => (a.submitted_at || 0) - (b.submitted_at || 0));

  if (pts.length < 2) {
    host.innerHTML = `<div class="empty-state-sm" style="padding:14px">暂无多点 Baseline 采样记录。</div>`;
    return;
  }

  const width = Math.max(host.clientWidth || 320, 220);
  const height = Math.max(host.clientHeight || 88, 72);
  const pad = { top: 10, right: 10, bottom: 18, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const vals = pts.map((p) => Number(p.baseline_tps));
  const yMin = Math.min(...vals) * 0.985;
  const yMax = Math.max(...vals) * 1.015;
  const sx = (i) => pad.left + (i / Math.max(1, pts.length - 1)) * plotW;
  const sy = (v) => pad.top + (1 - (v - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

  const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(Number(p.baseline_tps)).toFixed(1)}`).join(" ");
  let restarts = "";
  let prevBoot = pts[0].engine_boot_id;
  let bootChanges = 0;
  pts.forEach((p, i) => {
    if (p.engine_boot_id && prevBoot && p.engine_boot_id !== prevBoot) {
      bootChanges++;
      const x = sx(i).toFixed(1);
      restarts += `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${pad.top + plotH}" stroke="#f43f5e" stroke-dasharray="2 2" stroke-width="1.2" />`;
    }
    if (p.engine_boot_id) prevBoot = p.engine_boot_id;
  });

  host.innerHTML = `
    <svg class="kiln-svg" viewBox="0 0 ${width} ${height}">
      <line class="grid-line" x1="${pad.left}" y1="${pad.top}" x2="${pad.left + plotW}" y2="${pad.top}" />
      <line class="grid-line" x1="${pad.left}" y1="${pad.top + plotH}" x2="${pad.left + plotW}" y2="${pad.top + plotH}" />
      <text class="axis-text" x="${pad.left - 6}" y="${pad.top + 4}" text-anchor="end">${fmtMetric("baseline_tps", yMax)}</text>
      <text class="axis-text" x="${pad.left - 6}" y="${pad.top + plotH + 3}" text-anchor="end">${fmtMetric("baseline_tps", yMin)}</text>
      ${restarts}
      <path d="${d}" fill="none" stroke="#06b6d4" stroke-width="1.8" />
      <text class="axis-text" x="${pad.left + plotW}" y="${height - 3}" text-anchor="end">${pts.length} samples · ${bootChanges} engine restarts</text>
    </svg>
  `;
}

/**
 * Execution Swimlanes (Queue -> Prebuild -> Eval) grouped by Agent or Tier
 */
export function renderSwimlanesChart({ host, tooltipEl, runId, jobs, groupBy = "agent", onSelectJob = null }) {
  const dated = jobs.filter((j) => j.submitted_at && j.submitted_at > 0);
  if (!dated.length) {
    host.innerHTML = `<div class="empty-state-sm">暂无带时间戳的执行记录。</div>`;
    return;
  }

  const groups = [...new Set(dated.map((j) => j[groupBy] || "unknown"))].sort();
  const tMin = Math.min(...dated.map((j) => j.submitted_at));
  const tMax = Math.max(...dated.map((j) => j.finished_at || j.started_at || j.submitted_at));
  const span = Math.max(60, tMax - tMin);

  const width = Math.max(host.clientWidth || 520, 320);
  const rowH = 34;
  const pad = { top: 14, right: 16, bottom: 26, left: 86 };
  const height = Math.max(200, pad.top + pad.bottom + groups.length * rowH);
  host.style.height = `${Math.min(height, 360)}px`;

  const plotW = width - pad.left - pad.right;
  const sx = (t) => pad.left + ((t - tMin) / span) * plotW;

  const parts = [`<svg class="kiln-svg" viewBox="0 0 ${width} ${height}">`];
  niceTicks(0, span / 3600, 6).forEach((hr) => {
    const px = sx(tMin + hr * 3600);
    if (px < pad.left || px > pad.left + plotW + 2) return;
    parts.push(`<line class="grid-line" x1="${px}" y1="${pad.top}" x2="${px}" y2="${height - pad.bottom}" />`);
    parts.push(`<text class="axis-text" x="${px}" y="${height - 8}" text-anchor="middle">+${hr.toFixed(1)}h</text>`);
  });

  groups.forEach((g, gi) => {
    const cy = pad.top + gi * rowH + rowH / 2;
    parts.push(`<line class="grid-line" x1="${pad.left}" y1="${cy + rowH / 2}" x2="${pad.left + plotW}" y2="${cy + rowH / 2}" />`);
    parts.push(`<text class="axis-text" x="${pad.left - 8}" y="${cy + 3.5}" text-anchor="end">${escHtml(g.slice(0, 12))}</text>`);
  });

  dated.forEach((j, idx) => {
    const gi = groups.indexOf(j[groupBy] || "unknown");
    const cy = pad.top + gi * rowH + rowH / 2;
    const xSub = sx(j.submitted_at);
    const xStart = j.started_at ? sx(j.started_at) : null;
    const xEnd = j.finished_at ? sx(j.finished_at) : null;
    const col = j.status === "done"
      ? (j.is_ensemble ? "#f59e0b" : "#10b981")
      : (STATUS_COLORS[j.status] || "#64748b");

    if (xStart && xStart > xSub + 1) {
      parts.push(`<rect x="${xSub.toFixed(1)}" y="${(cy - 3).toFixed(1)}" width="${(xStart - xSub).toFixed(1)}" height="6" rx="2" fill="rgba(148,163,184,0.3)" pointer-events="none" />`);
    }
    if (xEnd && xEnd > (xStart || xSub) + 1.5) {
      const bx = xStart || xSub;
      parts.push(`<rect class="plot-point" data-idx="${idx}" x="${bx.toFixed(1)}" y="${(cy - 7).toFixed(1)}" width="${Math.max(3, xEnd - bx).toFixed(1)}" height="14" rx="3" fill="${col}" opacity="0.86" />`);
    } else {
      parts.push(`<circle class="plot-point" data-idx="${idx}" cx="${xSub.toFixed(1)}" cy="${cy.toFixed(1)}" r="${j.is_ensemble ? 5 : 3.4}" fill="${col}" opacity="0.86" />`);
    }
  });

  parts.push(`</svg>`);
  host.innerHTML = parts.join("");

  host.querySelectorAll(".plot-point").forEach((el) => {
    const j = dated[Number(el.getAttribute("data-idx"))];
    el.addEventListener("mouseenter", (ev) => positionTooltip(tooltipEl, ev, jobTooltipHtml(j, null, "speedup")));
    el.addEventListener("mouseleave", () => hideTooltip(tooltipEl));
    el.addEventListener("click", () => { hideTooltip(tooltipEl); onSelectJob?.(runId, j.id); });
  });
}
