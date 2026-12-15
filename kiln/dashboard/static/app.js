// Kiln Observatory — Main Application Controller

import {
  PALETTE,
  escHtml,
  fmtMetric,
  getEntityColor,
  hideTooltip,
  renderAgentActivityChart,
  renderBaselineStabilityChart,
  renderEvolutionChart,
  renderParetoChart,
  renderRegimeBucketsChart,
  renderSwimlanesChart,
} from "./charts.js";
import { renderLineageDag } from "./dag.js";
import { renderHardwareProfile, renderTopologyDiagram } from "./topology.js";

const API_BASE = "../api/dashboard";
const TOKEN_KEY = "kiln_dashboard_token";
const THEME_KEY = "kiln_dashboard_theme";

const PRIORITY_TAGS = [
  "moe", "mla", "kda", "humming", "fp8", "mxfp4", "pdl", "splitkv",
  "nextn", "dspark", "all_gather", "reduce_scatter", "all_to_all", "nvls",
  "attention", "lm_head", "verify", "decode", "prefill", "cuda", "triton",
  "autotune", "swapab", "fused", "overlap", "comm", "multistream",
];

const state = {
  runs: [],
  runCache: new Map(), // runId -> full run payload
  boardCache: new Map(), // runId -> board payload
  activeRunId: null,
  compareRunIds: new Set(),
  runFilter: "all",
  runSearch: "",
  activeTab: "curves",
  // Curves tab
  curveTier: "all",
  curveMetric: "speedup",
  curveXMode: "time",
  curveColorBy: "agent",
  showVariance: true,
  showFailedRail: true,
  zoomDomain: null,
  zoomHistory: [],
  hiddenSeries: new Set(),
  paretoX: "decode_tps",
  paretoY: "prefill_tps",
  // Shell & Linked Interaction
  sidebarCollapsed: false,
  hoveredJobId: null,
  lastFocusEl: null,
  // Process tab
  dagMode: "champion",
  dagExpandedNodes: new Set(),
  dagTransform: null,
  dagRunId: null,
  dagHandle: null,
  swimlaneGroup: "agent",
  boardAgent: "",
  boardSearch: "",
  // Archive & Leaderboard tab
  archiveTier: "fast",
  archiveTagSearch: "",
  hmScaleMode: "col", // "col" | "global"
  hmShowAllTags: false,
  lbTier: "all",
  lbStatus: "done",
  lbAgent: "",
  lbSearch: "",
  lbParetoOnly: false,
  lbCertifiedOnly: false,
  lbEnsembleOnly: false,
  lbSortKey: "speedup",
  lbSortDir: "desc",
  // Config tab
  configViewMode: "table", // "table" | "yaml"
  configSearch: "",
  configDiffOnly: false,
  // Drawer
  drawerOpen: false,
  drawerDocked: false,
  drawerNavList: [], // [{ runId, jobId }]
  drawerRunId: null,
  drawerJobId: null,
  drawerTab: "overview",
  drawerDetail: null,
  drawerDiffCache: new Map(),
  drawerDiffBase: "",
  drawerCodeMode: "diff", // "diff" | "source"
  // Async race guards & refresh lifecycle
  selectEpoch: 0,
  drawerEpoch: 0,
  diffEpoch: 0,
  pollActive: false,
  pollTimer: null,
};

const $ = (id) => document.getElementById(id);
const tooltipEl = $("chartTooltip");

function middleEllipsis(str, maxLen = 19) {
  const s = String(str || "");
  if (s.length <= maxLen) return s;
  const keepTail = Math.min(8, Math.floor((maxLen - 1) / 2));
  const keepHead = maxLen - keepTail - 1;
  return `${s.slice(0, keepHead)}…${s.slice(-keepTail)}`;
}

function setHoveredJob(jobId) {
  const next = jobId || null;
  if (state.hoveredJobId === next) return;
  state.hoveredJobId = next;
  const panels = document.querySelector(".tab-panels");
  if (!panels) return;
  panels.querySelectorAll(".plot-point[data-job-id]").forEach((el) => {
    const match = Boolean(next && el.getAttribute("data-job-id") === next);
    el.classList.toggle("linked-hover", match);
    el.classList.toggle("linked-dim", Boolean(next && !match));
  });
  panels.querySelectorAll("#leaderboardBody tr[data-job-id]").forEach((tr) => {
    tr.classList.toggle("linked-hover", Boolean(next && tr.getAttribute("data-job-id") === next));
  });
}

// ------------------------------------------------------------ Auth & Fetch
function getToken() {
  return sessionStorage.getItem(TOKEN_KEY) || "";
}

async function apiFetch(path) {
  const headers = {};
  const tok = getToken();
  if (tok) headers["Authorization"] = `Bearer ${tok}`;
  const resp = await fetch(`${API_BASE}${path}`, { headers });
  if (resp.status === 401) {
    showAuthModal("请输入有效的 KILN_TOKEN");
    throw new Error("401 Unauthorized");
  }
  if (!resp.ok) {
    const txt = await resp.text().catch(() => resp.statusText);
    throw new Error(`HTTP ${resp.status}: ${txt}`);
  }
  return resp.json();
}

function showAuthModal(msg = "") {
  const modal = $("authModal");
  const err = $("authModalError");
  modal.classList.remove("hidden");
  if (msg) {
    err.textContent = msg;
    err.classList.remove("hidden");
  } else {
    err.classList.add("hidden");
  }
  $("authTokenInput").focus();
}

// ------------------------------------------------------------ Theme
function initTheme() {
  const saved = localStorage.getItem(THEME_KEY) || "dark";
  document.documentElement.setAttribute("data-theme", saved);
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem(THEME_KEY, next);
  renderActiveTab();
}

// ------------------------------------------------------------ Data Loading
async function loadRunsList({ preserveSelection = true } = {}) {
  const data = await apiFetch("/runs");
  state.runs = data.runs || [];

  const anyLive = state.runs.some((r) => r.is_live);
  $("connectionBadge").innerHTML = anyLive
    ? `<span class="dot"></span><span>Live + ${state.runs.length} Runs</span>`
    : `<span class="dot" style="background:var(--accent-cyan);box-shadow:0 0 8px var(--accent-cyan)"></span><span>${state.runs.length} Runs Indexed</span>`;

  if (!preserveSelection || !state.activeRunId || !state.runs.some((r) => r.id === state.activeRunId)) {
    const hashRun = parseHash().run;
    if (hashRun && state.runs.some((r) => r.id === hashRun)) {
      state.activeRunId = hashRun;
    } else if (state.runs.length) {
      state.activeRunId = state.runs[0].id;
    }
  }

  renderSidebar();
  if (state.activeRunId) {
    await selectRun(state.activeRunId, { forceReload: !preserveSelection });
  }
}

async function ensureRunLoaded(runId, { force = false } = {}) {
  if (!force && state.runCache.has(runId)) return state.runCache.get(runId);
  const data = await apiFetch(`/runs/${encodeURIComponent(runId)}`);
  state.runCache.set(runId, data);
  return data;
}

async function ensureBoardLoaded(runId, { force = false } = {}) {
  if (!force && state.boardCache.has(runId)) return state.boardCache.get(runId);
  const data = await apiFetch(`/runs/${encodeURIComponent(runId)}/board?limit=600`);
  state.boardCache.set(runId, data);
  return data;
}

async function selectRun(runId, { forceReload = false, preserveFilters = false } = {}) {
  const epoch = ++state.selectEpoch;
  state.activeRunId = runId;
  if (!preserveFilters) {
    state.zoomDomain = null;
    state.zoomHistory = [];
    state.hiddenSeries.clear();
    syncZoomButtons();
    state.dagExpandedNodes.clear();
    state.dagTransform = null;
    state.dagRunId = null;
    state.hmShowAllTags = false;
  }
  updateHash();
  renderSidebar();

  const bundle = await ensureRunLoaded(runId, { force: forceReload });
  if (epoch !== state.selectEpoch || state.activeRunId !== runId) return;

  const tiers = getTierNames(bundle);
  const prevCurveTier = state.curveTier;
  const prevLbTier = state.lbTier;
  const prevArchTier = state.archiveTier;
  const prevLbAgent = state.lbAgent;

  // Sync tier selectors & metric defaults
  populateTierSelect($("curveTierSelect"), tiers, true);
  populateTierSelect($("lbTierFilter"), tiers, true);
  populateTierSelect($("archiveTierSelect"), tiers, false);

  state.curveTier = preserveFilters && (prevCurveTier === "all" || tiers.includes(prevCurveTier)) ? prevCurveTier : "all";
  state.lbTier = preserveFilters && (prevLbTier === "all" || tiers.includes(prevLbTier)) ? prevLbTier : "all";
  state.archiveTier = preserveFilters && tiers.includes(prevArchTier)
    ? prevArchTier
    : (tiers.includes("fast") ? "fast" : (tiers[0] || "all"));
  $("curveTierSelect").value = state.curveTier;
  $("lbTierFilter").value = state.lbTier;
  $("archiveTierSelect").value = state.archiveTier;

  // Populate leaderboard agent filter
  const agents = [...new Set((bundle.jobs || []).map((j) => j.agent))].sort();
  $("lbAgentFilter").innerHTML = `<option value="">全部 Agent</option>` +
    agents.map((a) => `<option value="${escHtml(a)}">${escHtml(a)}</option>`).join("");
  state.lbAgent = preserveFilters && agents.includes(prevLbAgent) ? prevLbAgent : "";
  $("lbAgentFilter").value = state.lbAgent;

  // Adapt metric selector if a Diffusion run is selected (graceful fallback)
  adaptMetricOptions(bundle);

  renderHeaderAndKpis(bundle);
  renderActiveTab();

  // Preload board asynchronously
  ensureBoardLoaded(runId, { force: forceReload }).then(() => {
    if (epoch === state.selectEpoch && state.activeRunId === runId && state.activeTab === "process") {
      renderBoardPanel(runId);
    }
  }).catch(() => {});
}

async function refreshWorkspace({ clearDiffCache = false } = {}) {
  const data = await apiFetch("/runs");
  state.runs = data.runs || [];
  const anyLive = state.runs.some((r) => r.is_live);
  $("connectionBadge").innerHTML = anyLive
    ? `<span class="dot"></span><span>Live + ${state.runs.length} Runs</span>`
    : `<span class="dot" style="background:var(--accent-cyan);box-shadow:0 0 8px var(--accent-cyan)"></span><span>${state.runs.length} Runs Indexed</span>`;

  if (clearDiffCache) state.drawerDiffCache.clear();
  const idsToRefresh = new Set();
  if (state.activeRunId) idsToRefresh.add(state.activeRunId);
  state.compareRunIds.forEach((id) => idsToRefresh.add(id));

  await Promise.all(
    [...idsToRefresh].map((id) => ensureRunLoaded(id, { force: true }).catch(() => null))
  );
  if (state.activeRunId) {
    await ensureBoardLoaded(state.activeRunId, { force: true }).catch(() => null);
  }

  renderSidebar();
  const activeBundle = state.runCache.get(state.activeRunId);
  if (activeBundle) {
    renderHeaderAndKpis(activeBundle);
    renderActiveTab();
  }
}

function getTierNames(bundle) {
  const set = new Set();
  (bundle.topology?.tiers || []).forEach((t) => t.name && set.add(t.name));
  (bundle.jobs || []).forEach((j) => j.tier && set.add(j.tier));
  return [...set];
}

function populateTierSelect(sel, tiers, includeAll) {
  const opts = [];
  if (includeAll) opts.push(`<option value="all">全部 Tier (${tiers.join(" / ") || "—"})</option>`);
  tiers.forEach((t) => opts.push(`<option value="${escHtml(t)}">Tier: ${escHtml(t)}</option>`));
  sel.innerHTML = opts.join("");
}

function adaptMetricOptions(bundle) {
  const isDiff = bundle.topology?.workload_kind === "diffusion";
  const sel = $("curveMetricSelect");
  const cur = state.curveMetric;
  const llmOpts = [
    ["speedup", "Speedup (×)"],
    ["steady_speedup", "Steady Speedup (×)"],
    ["decode_tps", "Decode TPS (tok/s)"],
    ["prefill_tps", "Prefill TPS (tok/s)"],
    ["output_tput", "Output Tput (tok/s)"],
    ["spec_accept_length", "Spec Accept τ (tok)"],
    ["t_step_wall_us", "Step Wall Time (μs ↓)"],
    ["itl_p90_ms", "ITL P90 (ms ↓)"],
  ];
  const diffOpts = [
    ["speedup", "Speedup (×)"],
    ["e2e_latency_s", "E2E Latency (s ↓)"],
    ["denoise_step_ms", "Denoise Step (ms ↓)"],
    ["fps", "Video FPS"],
    ["ssim", "Video SSIM"],
    ["latent_cosine", "Latent Cosine"],
  ];
  const opts = isDiff ? diffOpts : llmOpts;
  sel.innerHTML = opts.map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
  if (opts.some(([v]) => v === cur)) {
    sel.value = cur;
  } else {
    state.curveMetric = "speedup";
    sel.value = "speedup";
  }
}

// ------------------------------------------------------------ Sidebar
function renderSidebar() {
  const host = $("runsList");
  const q = state.runSearch.trim().toLowerCase();
  const filtered = state.runs.filter((r) => {
    if (state.runFilter === "pd" && !r.is_pd_disagg) return false;
    if (state.runFilter === "llm" && r.workload_kind !== "llm") return false;
    if (state.runFilter === "has_jobs" && r.loaded_jobs === 0) return false;
    if (q) {
      const hay = `${r.id} ${r.model_short || ""} ${r.chip || ""} ${r.pd_label || ""} ${r.engine_kind || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const cmpCount = state.compareRunIds.size;
  const cmpBar = $("compareStatusBar");
  const clearBtn = $("clearCompareBtn");
  if (cmpCount > 0) {
    cmpBar.querySelector(".compare-hint").textContent = `已选 ${cmpCount} 个对比 Run`;
    clearBtn.classList.remove("hidden");
  } else {
    cmpBar.querySelector(".compare-hint").textContent = "勾选多个 Run 叠加曲线与 Diff";
    clearBtn.classList.add("hidden");
  }

  if (!filtered.length) {
    host.innerHTML = `<div class="empty-state-sm">没有匹配的实验 Run。</div>`;
    return;
  }

  host.innerHTML = filtered.map((r) => {
    const isActive = r.id === state.activeRunId;
    const isChecked = state.compareRunIds.has(r.id);
    const swatchCol = getEntityColor("run", r.id);
    const spStr = r.best_speedup != null ? `${r.best_speedup.toFixed(3)}×` : "—";
    const spClass = r.best_speedup == null ? "muted" : (r.best_speedup >= 1.18 ? "gold" : "");
    return `
      <div class="run-card ${isActive ? "active" : ""}" data-run-id="${escHtml(r.id)}">
        <div class="run-card-top">
          <div class="run-card-check">
            <input type="checkbox" class="run-compare-chk" data-run-id="${escHtml(r.id)}" ${isChecked ? "checked" : ""} title="勾选叠加对比" />
            <span class="run-swatch" style="background:${swatchCol}"></span>
            <span class="run-card-name" title="${escHtml(r.id)}">${escHtml(middleEllipsis(r.id, 19))}</span>
          </div>
          <span class="run-speedup ${spClass}">${spStr}</span>
        </div>
        <div class="run-card-tags">
          ${r.is_live ? `<span class="micro-tag live">LIVE</span>` : ""}
          ${r.pd_label ? `<span class="micro-tag pd">${escHtml(r.pd_label)} PD</span>` : ""}
          ${r.chip ? `<span class="micro-tag">${escHtml(r.chip.replace("NVIDIA ", ""))}</span>` : ""}
          ${r.spec_method ? `<span class="micro-tag">${escHtml(r.spec_method)}</span>` : ""}
          ${r.engine_kind && r.engine_kind !== "unknown" ? `<span class="micro-tag">${escHtml(r.engine_kind.replace("_server", ""))}</span>` : ""}
        </div>
        <div class="run-card-foot">
          <span class="mono">${r.loaded_jobs}${r.total_jobs > r.loaded_jobs ? `/${r.total_jobs}` : ""} jobs · ${r.done_jobs} done</span>
          <span class="mono">${r.duration_hours > 0 ? `${r.duration_hours.toFixed(1)}h` : "snapshot"}</span>
        </div>
      </div>
    `;
  }).join("");

  host.querySelectorAll(".run-card").forEach((el) => {
    el.addEventListener("click", (ev) => {
      if (ev.target.classList.contains("run-compare-chk")) return;
      selectRun(el.getAttribute("data-run-id"));
    });
  });

  host.querySelectorAll(".run-compare-chk").forEach((chk) => {
    chk.addEventListener("change", async (ev) => {
      ev.stopPropagation();
      const id = chk.getAttribute("data-run-id");
      if (chk.checked) {
        state.compareRunIds.add(id);
        await ensureRunLoaded(id);
      } else {
        state.compareRunIds.delete(id);
      }
      updateHash();
      renderSidebar();
      if (state.activeTab === "curves" || state.activeTab === "config") {
        renderActiveTab();
      }
    });
  });
}

// ------------------------------------------------------------ Header & KPI Strip
function renderHeaderAndKpis(bundle) {
  const s = bundle.summary;
  const topo = bundle.topology || {};
  const jobs = bundle.jobs || [];

  $("activeRunTitle").textContent = s.name;
  const badges = [];
  if (s.is_live) badges.push(`<span class="badge emerald">● LIVE SERVER</span>`);
  if (topo.is_pd_disagg && topo.pd) {
    const lbl = topo.pd.target_label && topo.pd.eval_label && topo.pd.target_label !== topo.pd.eval_label
      ? `${topo.pd.target_label} (Eval ${topo.pd.eval_label})`
      : topo.pd.label;
    badges.push(`<span class="badge pd">PD ${escHtml(lbl)} · ${escHtml((topo.pd.transfer_backend || "mooncake").toUpperCase())}</span>`);
  }
  if (topo.chip) badges.push(`<span class="badge">${escHtml(topo.chip)}</span>`);
  if (topo.quantization) badges.push(`<span class="badge violet">${escHtml(topo.quantization)}</span>`);
  if (topo.speculative?.method) badges.push(`<span class="badge amber">${escHtml(topo.speculative.method)}</span>`);
  $("activeRunBadges").innerHTML = badges.join("");

  $("activeRunSubtitle").textContent = [
    topo.model_short ? `Model: ${topo.model_short}` : null,
    topo.engine_kind ? `Engine: ${topo.engine_kind}` : null,
    topo.attention_backend ? `Attn: ${topo.attention_backend}` : null,
    topo.moe_backend ? `MoE: ${topo.moe_backend}` : null,
    s.duration_hours > 0 ? `Span: ${s.duration_hours.toFixed(1)} hrs` : null,
  ].filter(Boolean).join("  ·  ");

  // Tier Health Strip
  const statusTiers = bundle.status?.tiers || topo.tiers || [];
  $("tierHealthStrip").innerHTML = statusTiers.map((t) => {
    const name = t.tier || t.name || "fast";
    const ready = t.ready !== false;
    const baseTps = t.baseline_decode_tps ? `Base ${fmtMetric("decode_tps", t.baseline_decode_tps)} tok/s` : "";
    const boot = t.boot_id ? `boot:${t.boot_id}` : "";
    const crash = t.crashes ? `<span style="color:var(--accent-rose)">${t.crashes} crashes</span>` : "";
    return `
      <div class="tier-pill-card">
        <span class="status-dot ${ready ? "ready" : "warn"}"></span>
        <strong class="mono">${escHtml(name)}</strong>
        <span style="color:var(--text-muted)">${escHtml(t.phase || "both")}</span>
        ${baseTps ? `<span class="mono" style="color:var(--accent-cyan)">${baseTps}</span>` : ""}
        ${boot ? `<span class="mono" style="color:var(--text-muted)">${escHtml(boot)}</span>` : ""}
        ${crash}
      </div>
    `;
  }).join("");

  // Compute KPI values with accurate denominators & job provenance
  const done = jobs.filter((j) => j.status === "done");
  const bestJob = done.filter((j) => j.speedup != null).sort((a, b) => b.speedup - a.speedup)[0] || null;
  const gainPct = bestJob?.speedup ? ((bestJob.speedup - 1) * 100).toFixed(1) : null;
  const baseTps = bestJob?.baseline_tps || statusTiers[0]?.baseline_decode_tps || null;

  const bestItl = done.filter((j) => j.itl_p90_ms != null).sort((a, b) => a.itl_p90_ms - b.itl_p90_ms)[0];
  const bestTtft = done.filter((j) => j.ttft_s != null).sort((a, b) => a.ttft_s - b.ttft_s)[0];
  const bestSpecJob = done.filter((j) => j.spec_accept_length != null).sort((a, b) => b.spec_accept_length - a.spec_accept_length)[0];
  const bestDecodeJob = done.filter((j) => j.decode_tps != null).sort((a, b) => b.decode_tps - a.decode_tps)[0];
  const bestPrefillJob = done.filter((j) => j.prefill_tps != null).sort((a, b) => b.prefill_tps - a.prefill_tps)[0];

  const isPartial = Boolean(s.is_partial_snapshot || (s.loaded_jobs < s.total_jobs));
  const covPct = s.coverage_pct != null ? s.coverage_pct : (s.total_jobs > 0 ? Number(((s.loaded_jobs / s.total_jobs) * 100).toFixed(1)) : 100);
  const terminalCnt = s.terminal_jobs != null ? s.terminal_jobs : jobs.filter((j) => !["queued", "running", "cancelled"].includes(j.status)).length;
  const passPct = s.loaded_pass_pct != null ? s.loaded_pass_pct : (terminalCnt > 0 ? Number(((s.done_jobs / terminalCnt) * 100).toFixed(0)) : 0);

  const recChip = (recJob, labelPrefix = "") => {
    if (!recJob || !bestJob || recJob.id === bestJob.id) return "";
    return `<button class="job-chip" data-open-job="${escHtml(recJob.id)}" title="极值来源 Job ${escHtml(recJob.id)}">${labelPrefix}${escHtml(recJob.id.slice(0, 6))}</button>`;
  };

  $("kpiGrid").innerHTML = `
    <div class="kpi-card champion">
      <div class="kpi-label"><span>Champion Speedup</span><span>${gainPct ? `+${gainPct}%` : ""}</span></div>
      <div class="kpi-value">${bestJob?.speedup != null ? `${bestJob.speedup.toFixed(3)}×` : "—"}</div>
      <div class="kpi-sub">
        ${bestJob ? `<button class="job-chip" data-open-job="${escHtml(bestJob.id)}">${escHtml(bestJob.id)}</button><span>${escHtml(bestJob.agent)} · ${escHtml(bestJob.tier)}</span>` : "暂无已完成候选"}
      </div>
    </div>

    <div class="kpi-card">
      <div class="kpi-label"><span>Peak Decode / Output</span><span>tok/s</span></div>
      <div class="kpi-value">${fmtMetric("decode_tps", s.best_decode_tps)}</div>
      <div class="kpi-sub">
        ${recChip(bestDecodeJob, "Peak ")}
        ${baseTps ? `<span>Base: <strong class="mono">${fmtMetric("baseline_tps", baseTps)}</strong></span>` : ""}
        ${bestJob?.steady_speedup ? `<span>Champ Steady: <strong class="mono">${bestJob.steady_speedup.toFixed(3)}×</strong></span>` : ""}
      </div>
    </div>

    <div class="kpi-card">
      <div class="kpi-label"><span>Peak Prefill &amp; Latency</span><span>${bestItl ? "ITL P90" : "Prefill"}</span></div>
      <div class="kpi-value">${fmtMetric("prefill_tps", s.best_prefill_tps)}</div>
      <div class="kpi-sub">
        ${recChip(bestPrefillJob, "P ")}
        ${bestItl ? `<span>ITL P90: <strong class="mono">${bestItl.itl_p90_ms.toFixed(1)}ms</strong></span>` : ""}
        ${bestTtft ? `<span>TTFT: <strong class="mono">${bestTtft.ttft_s.toFixed(2)}s</strong></span>` : ""}
        ${!bestItl && !bestTtft ? `<span>Prefill Throughput (tok/s)</span>` : ""}
      </div>
    </div>

    <div class="kpi-card">
      <div class="kpi-label"><span>Speculative Efficiency</span><span>${escHtml(topo.speculative?.method || "MTP / Spec")}</span></div>
      <div class="kpi-value">${bestSpecJob ? `τ = ${bestSpecJob.spec_accept_length.toFixed(2)}` : "—"}</div>
      <div class="kpi-sub">
        ${recChip(bestSpecJob, "τ ")}
        ${bestSpecJob?.spec_accept_rate != null ? `<span>Rate: <strong class="mono">${(bestSpecJob.spec_accept_rate * 100).toFixed(1)}%</strong></span>` : "<span>未检测到投机采样指标</span>"}
        ${bestSpecJob?.t_step_wall_us ? `<span>Step: <strong class="mono">${(bestSpecJob.t_step_wall_us / 1000).toFixed(1)}ms</strong></span>` : ""}
      </div>
    </div>

    <div class="kpi-card">
      <div class="kpi-label">
        <span>${isPartial ? "Archive Coverage" : "Search Pass Rate"}</span>
        <span>${isPartial ? `${covPct}% indexed` : `${passPct}% pass`}</span>
      </div>
      <div class="kpi-value">${isPartial ? s.loaded_jobs : s.done_jobs} <span style="font-size:13px;font-weight:500;color:var(--text-muted)">/ ${s.total_jobs}</span></div>
      <div class="kpi-sub">
        ${isPartial ? `<span>已归档 ${s.done_jobs} done</span>` : ""}
        <span style="color:var(--accent-cyan-text)">✓ ${s.certified_jobs} cert</span>
        <span style="color:var(--accent-amber-text)">★ ${s.ensemble_jobs} merge</span>
        ${s.crashed_jobs ? `<span style="color:var(--accent-rose-text)">△ ${s.crashed_jobs} crash</span>` : ""}
        ${s.pending_jobs ? `<span style="color:var(--accent-cyan-text)">○ ${s.pending_jobs} live</span>` : ""}
      </div>
    </div>
  `;

  const stickyCtx = $("stickyRunContext");
  if (stickyCtx) {
    stickyCtx.innerHTML = `
      <strong>${escHtml(middleEllipsis(s.name, 26))}</strong>
      <span>·</span>
      <span class="ctx-sp mono">${bestJob?.speedup != null ? `${bestJob.speedup.toFixed(3)}×` : "—"}</span>
    `;
  }

  $("kpiGrid").querySelectorAll("[data-open-job]").forEach((btn) => {
    btn.addEventListener("click", () => openJobDrawer(s.id, btn.getAttribute("data-open-job")));
  });
}

// ------------------------------------------------------------ Active Tab Dispatcher
function renderActiveTab() {
  const bundle = state.runCache.get(state.activeRunId);
  if (!bundle) return;

  if (state.activeTab === "curves") {
    renderCurvesTab(bundle);
  } else if (state.activeTab === "process") {
    renderProcessTab(bundle);
  } else if (state.activeTab === "archive") {
    renderArchiveTab(bundle);
  } else if (state.activeTab === "config") {
    renderConfigTab(bundle);
  }
}

// ------------------------------------------------------------ Tab 1: Performance Curves
function syncZoomButtons() {
  const hasZoom = Boolean(state.zoomDomain);
  $("resetZoomBtn")?.classList.toggle("hidden", !hasZoom);
  $("undoZoomBtn")?.classList.toggle("hidden", state.zoomHistory.length === 0);
}

function filterJobsByTier(jobs, tier) {
  if (!tier || tier === "all") return jobs;
  return jobs.filter((j) => j.tier === tier);
}

function renderCurvesTab(bundle) {
  const compareIds = [...state.compareRunIds].filter((id) => state.runCache.has(id));
  const seriesRunIds = compareIds.length >= 2
    ? compareIds
    : (compareIds.length === 1 && compareIds[0] !== bundle.summary.id
      ? [bundle.summary.id, compareIds[0]]
      : [bundle.summary.id]);

  const seriesList = seriesRunIds.map((rid) => {
    const b = state.runCache.get(rid);
    return {
      runId: rid,
      label: rid,
      color: getEntityColor("run", rid),
      jobs: filterJobsByTier(b.jobs || [], state.curveTier),
    };
  });

  // Sync color selector UI when multi-run comparison forces "run" coloring
  const colorSel = $("curveColorSelect");
  if (colorSel) {
    if (seriesList.length > 1) {
      colorSel.value = "run";
      colorSel.disabled = true;
      colorSel.title = "多 Run 对比模式下固定按 Run 着色";
    } else {
      colorSel.disabled = false;
      colorSel.value = state.curveColorBy;
      colorSel.title = "着色彩度";
    }
  }

  $("evolutionSubtitle").textContent = seriesList.length > 1
    ? `多实验叠加对比模式 (${seriesList.length} Runs) · 拖拽局部放大 · 点击图例可显隐系列 · 双击重置`
    : `点击任意试错点展开单 Job 深度归因与代码 Diff · 拖拽局部缩放 · 点击图例可显隐系列`;

  syncZoomButtons();
  renderEvolutionChart({
    host: $("evolutionChartHost"),
    legendHost: $("evolutionLegend"),
    tooltipEl,
    seriesList,
    metricKey: state.curveMetric,
    xMode: state.curveXMode,
    colorBy: state.curveColorBy,
    showVariance: state.showVariance,
    showFailedRail: state.showFailedRail,
    zoomDomain: state.zoomDomain,
    selectedJobId: state.drawerOpen && state.drawerRunId === bundle.summary.id ? state.drawerJobId : null,
    hiddenSeries: state.hiddenSeries,
    onToggleSeries: (key) => {
      if (state.hiddenSeries.has(key)) state.hiddenSeries.delete(key);
      else state.hiddenSeries.add(key);
      renderCurvesTab(bundle);
    },
    onZoomChange: (dom) => {
      if (dom === null) {
        state.zoomDomain = null;
        state.zoomHistory = [];
      } else {
        state.zoomHistory.push(state.zoomDomain);
        state.zoomDomain = dom;
      }
      syncZoomButtons();
      renderCurvesTab(bundle);
    },
    onSelectJob: (rid, jid) => openJobDrawer(rid, jid),
    onHoverJob: setHoveredJob,
  });

  const primaryJobs = filterJobsByTier(bundle.jobs || [], state.curveTier);
  renderParetoChart({
    host: $("paretoChartHost"),
    tooltipEl,
    runId: bundle.summary.id,
    jobs: primaryJobs,
    xKey: state.paretoX,
    yKey: state.paretoY,
    onSelectJob: (rid, jid) => openJobDrawer(rid, jid),
    onHoverJob: setHoveredJob,
  });

  renderRegimeBucketsChart({
    host: $("regimeBucketsChartHost"),
    tooltipEl,
    runId: bundle.summary.id,
    jobs: primaryJobs,
    onSelectJob: (rid, jid) => openJobDrawer(rid, jid),
    onHoverJob: setHoveredJob,
  });

  renderAgentActivityChart({
    host: $("agentActivityChartHost"),
    jobs: primaryJobs,
  });

  renderBaselineStabilityChart({
    host: $("baselineStabilityChartHost"),
    jobs: primaryJobs,
  });
}

// ------------------------------------------------------------ Tab 2: Process, Lineage & Board
function renderProcessTab(bundle) {
  const runId = bundle.summary.id;
  const preserveTransform = state.dagRunId === runId
    ? (state.dagHandle?.getTransform?.() || state.dagTransform)
    : null;
  state.dagRunId = runId;
  state.dagTransform = preserveTransform;

  state.dagHandle = renderLineageDag({
    host: $("lineageDagHost"),
    runId,
    jobs: bundle.jobs || [],
    mode: state.dagMode,
    expandedNodes: state.dagExpandedNodes,
    initialTransform: preserveTransform,
    selectedJobId: state.drawerOpen && state.drawerRunId === runId ? state.drawerJobId : null,
    onSelectJob: (rid, jid) => openJobDrawer(rid, jid),
    onToggleExpand: (nodeId) => {
      state.dagTransform = state.dagHandle?.getTransform?.() || null;
      state.dagExpandedNodes.add(nodeId);
      renderProcessTab(bundle);
    },
  });

  renderSwimlanesChart({
    host: $("swimlanesHost"),
    tooltipEl,
    runId: bundle.summary.id,
    jobs: bundle.jobs || [],
    groupBy: state.swimlaneGroup,
    onSelectJob: (rid, jid) => openJobDrawer(rid, jid),
  });

  // Micro sandbox section
  const microHost = $("microSection");
  const micro = bundle.micro || [];
  if (micro.length) {
    microHost.classList.remove("hidden");
    microHost.innerHTML = `
      <div class="divider-label" style="margin:10px 0 6px">Lock-Free Micro Kernel Pre-Screening (${micro.length})</div>
      <div class="table-scroll" style="max-height:170px">
        <table class="data-table">
          <thead><tr><th>Micro ID</th><th>Agent</th><th>Status</th><th class="num">Geomean</th><th class="num">Regs</th><th>Spills</th><th>Ready</th></tr></thead>
          <tbody>
            ${micro.slice(0, 20).map((m) => `
              <tr>
                <td class="mono">${escHtml(m.id)}</td>
                <td>${escHtml(m.agent)}</td>
                <td><span class="status-badge status-${escHtml(m.status)}">${escHtml(m.status)}</span></td>
                <td class="num mono">${m.geomean_speedup != null ? `${Number(m.geomean_speedup).toFixed(3)}×` : "—"}</td>
                <td class="num mono">${m.ptxas?.max_registers ?? "—"}</td>
                <td>${m.ptxas?.any_spills ? `<span class="badge rose">SPILL</span>` : `<span class="badge emerald">0</span>`}</td>
                <td>${m.ready_for_fast ? "✓" : "—"}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;
  } else {
    microHost.classList.add("hidden");
  }

  renderBoardPanel(bundle.summary.id);
}

function linkifyJobIds(text, bundle) {
  const jobs = bundle.jobs || [];
  const fullSet = new Set(jobs.map((j) => j.id));
  const prefixMap = new Map();
  jobs.forEach((j) => {
    const p = j.id.slice(0, 6);
    if (/^\d{6}$/.test(p) && !prefixMap.has(p)) prefixMap.set(p, j.id);
  });

  const escaped = escHtml(text);
  // Linkify full HHMMSS-xxxxxx first, then standalone 6-digit job prefixes that match a real job in this run.
  return escaped.replace(/\b(\d{6}-[0-9a-f]{6})\b|\b(\d{6})\b/g, (match, fullId, prefix6) => {
    const target = fullId
      ? (fullSet.has(fullId) ? fullId : null)
      : (prefixMap.get(prefix6) || null);
    if (!target) return match;
    return `<button class="job-chip" data-open-job="${escHtml(target)}" title="查看 Job ${escHtml(target)}">${match}</button>`;
  });
}

function renderBoardPanel(runId) {
  const bundle = state.runCache.get(runId);
  const board = state.boardCache.get(runId);
  const feed = $("boardFeed");
  if (!board) {
    feed.innerHTML = `<div class="empty-state-sm">正在加载协作板消息...</div>`;
    ensureBoardLoaded(runId).then(() => {
      if (state.activeRunId === runId && state.activeTab === "process") renderBoardPanel(runId);
    }).catch(() => {
      feed.innerHTML = `<div class="empty-state-sm">该实验未保存 Shared Board 消息。</div>`;
    });
    return;
  }

  // Populate agent dropdown once
  const sel = $("boardAgentFilter");
  const prevVal = state.boardAgent;
  sel.innerHTML = `<option value="">全部 Agent (${board.agents?.length || 0})</option>` +
    (board.agents || []).map((a) => `<option value="${escHtml(a)}">${escHtml(a)}</option>`).join("");
  sel.value = prevVal;

  const q = state.boardSearch.trim().toLowerCase();
  const msgs = (board.messages || []).filter((m) => {
    if (state.boardAgent && m.agent !== state.boardAgent) return false;
    if (q && !String(m.text || "").toLowerCase().includes(q) && !String(m.agent || "").toLowerCase().includes(q)) return false;
    return true;
  });

  $("boardMeta").textContent = `显示 ${Math.min(msgs.length, 200)} / ${board.total} 条协作消息 · Job ID 可直接点击跳转`;

  if (!msgs.length) {
    feed.innerHTML = `<div class="empty-state-sm">暂无匹配的协作板消息。</div>`;
    return;
  }

  const recent = msgs.slice(-200).reverse();
  feed.innerHTML = recent.map((m) => {
    const dt = m.ts ? new Date(m.ts * 1000).toTimeString().slice(0, 8) : "";
    const col = getEntityColor("agent", m.agent);
    return `
      <div class="board-msg">
        <div class="board-msg-head">
          <span class="board-agent mono" style="color:${col}">@${escHtml(m.agent || "agent")}</span>
          <span class="board-ts">${dt}</span>
        </div>
        <div class="board-text">${linkifyJobIds(m.text || "", bundle)}</div>
      </div>
    `;
  }).join("");

  feed.querySelectorAll("[data-open-job]").forEach((btn) => {
    btn.addEventListener("click", () => openJobDrawer(runId, btn.getAttribute("data-open-job")));
  });
}

// ------------------------------------------------------------ Tab 3: Archive Heatmap & Leaderboard
function heatColorDiverging(speedup, colMin, colMax, globalMax, mode = "col") {
  if (!speedup || speedup <= 0) return "transparent";
  if (speedup < 0.998) {
    const loss = Math.min(1, (1.0 - speedup) / 0.12);
    return `rgba(244, 63, 94, ${(0.14 + loss * 0.34).toFixed(2)})`;
  }
  if (Math.abs(speedup - 1.0) <= 0.002) {
    return "rgba(148, 163, 184, 0.14)";
  }
  const hi = mode === "col" ? Math.max(1.04, colMax || 1.08) : Math.max(1.08, globalMax || 1.2);
  const lo = mode === "col" ? Math.min(hi - 0.01, Math.max(1.0, colMin || 1.0)) : 1.0;
  const ratio = Math.min(1, Math.max(0, (speedup - lo) / Math.max(0.01, hi - lo)));
  // Perceptual emerald -> teal -> cyan ramp (column champion gets crisp gold outline via .col-leader)
  if (ratio > 0.78) return `rgba(6, 182, 212, ${(0.24 + ratio * 0.28).toFixed(2)})`;
  return `rgba(16, 185, 129, ${(0.12 + ratio * 0.36).toFixed(2)})`;
}

function renderArchiveTab(bundle) {
  const archives = bundle.archives || {};
  const tier = state.archiveTier;
  const arch = archives[tier] || Object.values(archives)[0] || null;
  const runId = bundle.summary.id;

  // Regime Champion Cards
  const cardsHost = $("regimeChampionsRow");
  const hmHost = $("archiveHeatmapHost");
  const sugHost = $("archiveSuggestionsHost");

  if (!arch) {
    cardsHost.innerHTML = "";
    hmHost.innerHTML = `<div class="empty-state-sm">该 Tier 暂无归档数据。</div>`;
    sugHost.innerHTML = "";
  } else {
    const regimes = arch.regimes || {};
    const overallTop = (arch.overall || [])[0];
    const cards = [
      { key: "overall", title: "Overall Champion", sub: `Total Done: ${arch.total_done || 0}`, job: overallTop, score: overallTop?.speedup },
      ...Object.entries(regimes).map(([rk, rv]) => {
        const top = (rv.top || [])[0];
        const bs = top?.bucket_speedups?.[rk];
        return { key: rk, title: `${rk}`, sub: rv.label || rk, job: bs != null ? top : null, score: bs ?? null };
      }),
    ];

    cardsHost.innerHTML = cards.map((c) => `
      <div class="island-card" ${c.job ? `data-open-job="${escHtml(c.job.id)}"` : ""}>
        <div class="island-label">${escHtml(c.title)} · <span class="mono">${escHtml(c.sub)}</span></div>
        <div class="island-val mono">${c.score != null ? `${Number(c.score).toFixed(3)}×` : "—"}</div>
        <div class="island-meta mono">${c.job ? `${escHtml(c.job.id)} · ${escHtml(c.job.agent)}` : "未采集该分桶"}</div>
      </div>
    `).join("");

    // Submodule × Regime Heatmap Matrix (reads full-pool `tag_regime_matrix`, never truncated to top-3)
    const subs = arch.submodules || {};
    const matrix = arch.tag_regime_matrix || null;
    const regimeKeys = Object.keys(regimes);
    const qTag = state.archiveTagSearch.trim().toLowerCase();
    const tagSourceKeys = matrix ? Object.keys(matrix) : Object.keys(subs);
    const allTagKeys = tagSourceKeys.filter((t) => !qTag || t.toLowerCase().includes(qTag));

    // Sort priority canonical LLM/PD tags first, then by best speedup
    allTagKeys.sort((a, b) => {
      const pa = PRIORITY_TAGS.indexOf(a);
      const pb = PRIORITY_TAGS.indexOf(b);
      if (pa !== -1 && pb !== -1) return pa - pb;
      if (pa !== -1) return -1;
      if (pb !== -1) return 1;
      const sa = matrix ? (matrix[a]?.overall?.speedup || 0) : (subs[a]?.[0]?.speedup || 0);
      const sb = matrix ? (matrix[b]?.overall?.speedup || 0) : (subs[b]?.[0]?.speedup || 0);
      return sb - sa;
    });
    const defaultCap = 22;
    const shownTags = state.hmShowAllTags ? allTagKeys : allTagKeys.slice(0, defaultCap);

    if (shownTags.length) {
      const colKeys = ["__overall__", ...regimeKeys];
      const colTitles = ["Overall", ...regimeKeys.map((rk) => `${rk} (${regimes[rk].label || ""})`)];

      // Pre-extract structured cell data for column-wise & global normalization
      const rowData = shownTags.map((tag) => {
        const rowMeta = matrix?.[tag] || null;
        const pool = subs[tag] || [];
        const bestOverall = rowMeta ? rowMeta.overall : pool[0];
        const elig = rowMeta?.eligible_jobs ?? pool.length;
        const cells = {
          __overall__: bestOverall?.speedup != null
            ? { id: bestOverall.id, val: Number(bestOverall.speedup), agent: bestOverall.agent || "", measured: elig }
            : null,
        };
        regimeKeys.forEach((rk) => {
          let cell = null;
          if (rowMeta && rowMeta.regimes && rk in rowMeta.regimes) {
            const entry = rowMeta.regimes[rk];
            if (entry && entry.speedup != null) {
              cell = { id: entry.id, val: Number(entry.speedup), agent: entry.agent || "", measured: entry.measured_jobs || 1 };
            }
          } else {
            let bestV = null;
            let bestId = null;
            let bestAgent = "";
            let measured = 0;
            for (const j of pool) {
              const bv = j.bucket_speedups?.[rk];
              if (bv != null) {
                measured++;
                if (bestV === null || bv > bestV) {
                  bestV = Number(bv);
                  bestId = j.id;
                  bestAgent = j.agent || "";
                }
              }
            }
            if (bestId && bestV != null) cell = { id: bestId, val: bestV, agent: bestAgent, measured };
          }
          cells[rk] = cell;
        });
        return { tag, elig, cells };
      });

      const colStats = {};
      let globalMax = 1.08;
      colKeys.forEach((ck) => {
        const vals = rowData.map((r) => r.cells[ck]?.val).filter((v) => v != null && Number.isFinite(v));
        const posVals = vals.filter((v) => v >= 1.0);
        const cMin = posVals.length ? Math.min(...posVals) : 1.0;
        const cMax = vals.length ? Math.max(...vals) : 1.08;
        colStats[ck] = { min: cMin, max: cMax };
        if (cMax > globalMax) globalMax = cMax;
      });

      const scaleMode = state.hmScaleMode;
      const expandBtnHtml = allTagKeys.length > defaultCap
        ? `<div class="hm-expand-row"><button class="btn-ghost" id="hmExpandTagsBtn">${state.hmShowAllTags ? `收起（仅显示前 ${defaultCap} 个 Tag）` : `展开全部 ${allTagKeys.length} 个 Tag`}</button></div>`
        : "";

      hmHost.innerHTML = `
        <div class="hm-legend-bar">
          <div class="hm-legend-scale">
            <span class="mono">&lt;1.0× 退化</span>
            <span class="hm-legend-grad"></span>
            <span class="mono">高提速</span>
            <span style="margin-left:6px;color:var(--accent-amber-text, var(--accent-amber));font-weight:600">★ 列冠军</span>
          </div>
          <span class="mono" style="color:var(--text-muted)">${scaleMode === "col" ? "色阶：按各列 [min, max] 独立归一化" : `色阶：全局统一 [1.00×, ${globalMax.toFixed(2)}×]`} · 悬停高亮同 Job ID 单元格</span>
        </div>
        <table class="heatmap-table">
          <thead>
            <tr><th>Submodule / Tag (${shownTags.length}/${allTagKeys.length})</th>${colTitles.map((c) => `<th>${escHtml(c)}</th>`).join("")}</tr>
          </thead>
          <tbody>
            ${rowData.map((r) => {
              const tds = colKeys.map((ck) => {
                const cell = r.cells[ck];
                if (!cell) return `<td class="hm-cell empty">—</td>`;
                const st = colStats[ck];
                const isLeader = st.max > 1.0 && cell.val >= st.max - 1e-4;
                const bg = heatColorDiverging(cell.val, st.min, st.max, globalMax, scaleMode);
                const colLbl = ck === "__overall__" ? "Overall" : ck;
                return `<td class="hm-cell ${isLeader ? "col-leader" : ""}" data-open-job="${escHtml(cell.id)}" data-job-id="${escHtml(cell.id)}" style="background:${bg}" title="包含 ${escHtml(r.tag)} 的最高加速候选：${escHtml(cell.id)} (${escHtml(cell.agent)}) · ${colLbl}=${cell.val.toFixed(3)}× (${cell.measured} measured)">${cell.val.toFixed(3)}×${isLeader ? " ★" : ""}</td>`;
              });
              return `<tr><td class="hm-tag-cell">${escHtml(r.tag)} <span style="color:var(--text-muted);font-weight:400;font-size:10px">(${r.elig})</span></td>${tds.join("")}</tr>`;
            }).join("")}
          </tbody>
        </table>
        ${expandBtnHtml}
      `;

      // Highlight all cells won by the exact same Job ID on hover
      const hmCells = [...hmHost.querySelectorAll(".hm-cell[data-job-id]")];
      hmCells.forEach((cellEl) => {
        const jid = cellEl.getAttribute("data-job-id");
        cellEl.addEventListener("mouseenter", () => {
          hmCells.forEach((other) => other.classList.toggle("same-winner", other.getAttribute("data-job-id") === jid));
        });
        cellEl.addEventListener("mouseleave", () => {
          hmCells.forEach((other) => other.classList.remove("same-winner"));
        });
      });

      hmHost.querySelector("#hmExpandTagsBtn")?.addEventListener("click", () => {
        state.hmShowAllTags = !state.hmShowAllTags;
        renderArchiveTab(bundle);
      });
    } else {
      hmHost.innerHTML = `<div class="empty-state-sm">未找到匹配的 Submodule Tag。</div>`;
    }

    // Merge & PD Pair suggestions + Stepping Stones
    const mergeSugs = arch.merge_suggestions || [];
    const pdSugs = arch.pd_pair_suggestions || [];
    const stones = (arch.stepping_stones || []).slice(0, 6);
    const sugCards = [];

    if (mergeSugs.length) {
      sugCards.push(`
        <div class="suggestion-card">
          <div style="font-weight:700;font-size:12px;margin-bottom:6px;color:var(--accent-amber)">🧩 正交合并建议 (Orthogonal Merge Suggestions)</div>
          ${mergeSugs.map((m) => `
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;padding:4px 0;border-bottom:1px solid var(--border);font-size:11.5px;">
              <div>${(m.job_ids || []).map((id) => `<button class="job-chip" data-open-job="${escHtml(id)}">${escHtml(id)}</button>`).join(" + ")}</div>
              <span class="mono" style="color:var(--accent-emerald);font-weight:700">est ${Number(m.est_combined_speedup || 1).toFixed(3)}×</span>
            </div>
          `).join("")}
        </div>
      `);
    }
    if (pdSugs.length) {
      sugCards.push(`
        <div class="suggestion-card">
          <div style="font-weight:700;font-size:12px;margin-bottom:6px;color:var(--accent-cyan)">⚡ PD 异构配对建议 (Prefill + Decode Pairs)</div>
          ${pdSugs.map((p) => `
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;padding:4px 0;border-bottom:1px solid var(--border);font-size:11.5px;">
              <span>P: <button class="job-chip" data-open-job="${escHtml(p.prefill_job_id)}">${escHtml(p.prefill_job_id)}</button> (${p.prefill_speedup}×)</span>
              <span>D: <button class="job-chip" data-open-job="${escHtml(p.decode_job_id)}">${escHtml(p.decode_job_id)}</button> (${p.decode_speedup}×)</span>
            </div>
          `).join("")}
        </div>
      `);
    }
    if (stones.length) {
      sugCards.push(`
        <div class="suggestion-card">
          <div style="font-weight:700;font-size:12px;margin-bottom:6px;color:var(--accent-emerald)">🪨 核心跳板候选 (Stepping Stones)</div>
          ${stones.map((st) => `
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:4px 0;border-bottom:1px solid var(--border);font-size:11.5px;">
              <button class="job-chip" data-open-job="${escHtml(st.id)}">${escHtml(st.id)}</button>
              <span style="color:var(--text-muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1">${escHtml((st.islands || []).slice(0, 3).join(", "))}</span>
              <strong class="mono" style="color:var(--accent-amber)">${st.speedup != null ? `${Number(st.speedup).toFixed(3)}×` : "—"}</strong>
            </div>
          `).join("")}
        </div>
      `);
    }
    sugHost.innerHTML = sugCards.join("");

    [cardsHost, hmHost, sugHost].forEach((container) => {
      container.querySelectorAll("[data-open-job]").forEach((el) => {
        el.addEventListener("click", () => openJobDrawer(runId, el.getAttribute("data-open-job")));
      });
    });
  }

  renderLeaderboardTable(bundle);
}

function renderLeaderboardTable(bundle) {
  const runId = bundle.summary.id;
  const paretoSet = new Set(
    state.lbTier === "all"
      ? Object.values(bundle.pareto_ids || {}).flat()
      : (bundle.pareto_ids?.[state.lbTier] || [])
  );

  const q = state.lbSearch.trim().toLowerCase();
  let rows = (bundle.jobs || []).filter((j) => {
    if (state.lbTier !== "all" && j.tier !== state.lbTier) return false;
    if (state.lbStatus === "done" && j.status !== "done") return false;
    if (state.lbStatus === "failed" && !["incorrect", "crashed", "invalid", "invalidated"].includes(j.status)) return false;
    if (state.lbStatus === "pending" && !["queued", "running"].includes(j.status)) return false;
    if (state.lbAgent && j.agent !== state.lbAgent) return false;
    if (state.lbParetoOnly && !paretoSet.has(j.id)) return false;
    if (state.lbCertifiedOnly && !j.certified) return false;
    if (state.lbEnsembleOnly && !j.is_ensemble) return false;
    if (q) {
      const hay = `${j.id} ${j.note || ""} ${(j.tags || []).join(" ")} ${j.agent}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const sk = state.lbSortKey;
  const dir = state.lbSortDir === "asc" ? 1 : -1;
  rows.sort((a, b) => {
    const va = a[sk];
    const vb = b[sk];
    if (va == null && vb == null) return 0;
    if (va == null) return 1;
    if (vb == null) return -1;
    if (typeof va === "string") return va.localeCompare(String(vb)) * dir;
    return (Number(va) - Number(vb)) * dir;
  });

  state.drawerNavList = rows.map((j) => ({ runId, jobId: j.id }));
  $("leaderboardCount").textContent = `显示 ${rows.length} / ${(bundle.jobs || []).length} 个候选 · 点击列头排序 · 点击行展开详情`;

  const tbody = $("leaderboardBody");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="13" class="empty-state-sm">没有符合筛选条件的 Job。</td></tr>`;
    return;
  }

  tbody.innerHTML = rows.slice(0, 250).map((j, idx) => {
    const isPareto = paretoSet.has(j.id);
    const flags = [
      j.is_ensemble ? `<span title="Ensemble (${j.parent_ids.length} parents)" style="color:var(--accent-amber-text)">★</span>` : "",
      j.certified ? `<span title="Verifier Certified ×${j.certified_count}" style="color:var(--accent-cyan-text)">✓</span>` : "",
      isPareto ? `<span class="micro-tag pd" style="margin-left:3px">P</span>` : "",
    ].join("");
    const tagPills = (j.tags || []).slice(0, 3).map((t) => `<span class="micro-tag">${escHtml(t)}</span>`).join(" ");
    return `
      <tr tabindex="0" data-open-job="${escHtml(j.id)}" data-job-id="${escHtml(j.id)}">
        <td class="mono" style="color:var(--text-muted)">${idx + 1}</td>
        <td class="mono"><strong>${escHtml(j.id)}</strong> ${flags}</td>
        <td><span class="status-badge status-${escHtml(j.status)}">${escHtml(j.status)}</span></td>
        <td class="mono">${escHtml(j.tier)}</td>
        <td class="mono">${escHtml(j.agent)}</td>
        <td class="num mono" style="font-weight:700;color:${j.speedup >= 1.1 ? "var(--accent-amber-text)" : "var(--text-primary)"}">${fmtMetric("speedup", j.speedup)}</td>
        <td class="num mono">${fmtMetric("steady_speedup", j.steady_speedup)}</td>
        <td class="num mono">${fmtMetric("decode_tps", j.decode_tps)}</td>
        <td class="num mono">${fmtMetric("prefill_tps", j.prefill_tps)}</td>
        <td class="num mono">${j.spec_accept_length != null ? j.spec_accept_length.toFixed(2) : "—"}</td>
        <td class="num mono">${j.variance_pct != null ? `${j.variance_pct.toFixed(1)}%` : "—"}</td>
        <td class="num mono">${j.max_logit_abs_diff != null ? j.max_logit_abs_diff.toFixed(3) : "—"}</td>
        <td class="note-cell" title="${escHtml(j.note || j.error || "")}">${tagPills} ${escHtml(j.note || j.error || "")}</td>
      </tr>
    `;
  }).join("");

  const trList = [...tbody.querySelectorAll("tr[data-open-job]")];
  trList.forEach((tr, rowIdx) => {
    const jid = tr.getAttribute("data-open-job");
    tr.addEventListener("click", () => openJobDrawer(runId, jid));
    tr.addEventListener("mouseenter", () => setHoveredJob(jid));
    tr.addEventListener("mouseleave", () => setHoveredJob(null));
    tr.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        openJobDrawer(runId, jid);
      } else if (ev.key === "ArrowDown" && rowIdx + 1 < trList.length) {
        ev.preventDefault();
        trList[rowIdx + 1].focus();
      } else if (ev.key === "ArrowUp" && rowIdx > 0) {
        ev.preventDefault();
        trList[rowIdx - 1].focus();
      }
    });
  });
}

// ------------------------------------------------------------ Tab 4: Config, PD Topology & Multi-Run Diff
function flattenConfig(obj, prefix = "", out = {}) {
  if (!obj || typeof obj !== "object") return out;
  if (Array.isArray(obj)) {
    if (obj.length && typeof obj[0] === "object") {
      obj.forEach((item, idx) => {
        const key = item && item.name ? `${prefix}[${item.name}]` : `${prefix}[${idx}]`;
        flattenConfig(item, key, out);
      });
    } else {
      out[prefix] = JSON.stringify(obj);
    }
    return out;
  }
  for (const [k, v] of Object.entries(obj)) {
    const p = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === "object" && !Array.isArray(v)) {
      flattenConfig(v, p, out);
    } else if (Array.isArray(v)) {
      flattenConfig(v, p, out);
    } else {
      out[p] = v === null || v === undefined ? "null" : String(v);
    }
  }
  return out;
}

function renderConfigTab(bundle) {
  renderTopologyDiagram($("topologyDiagramHost"), bundle.topology);
  renderHardwareProfile($("hardwareProfileHost"), bundle.hardware);

  const compareIds = [...state.compareRunIds].filter((id) => state.runCache.has(id));
  const cols = compareIds.length >= 2
    ? compareIds
    : (compareIds.length === 1 && compareIds[0] !== bundle.summary.id
      ? [bundle.summary.id, compareIds[0]]
      : [bundle.summary.id]);

  $("configDiffSubtitle").textContent = cols.length > 1
    ? `并排对比 ${cols.length} 个 Run 配置（${cols.join(" vs ")}）`
    : `当前展示 ${bundle.summary.id} 配置${bundle.config_path ? ` (${bundle.config_path})` : ""} · 在左侧勾选其他 Run 即可开启多实验 Diff`;

  const diffOnlyWrap = $("configDiffOnlyWrap");
  if (diffOnlyWrap) diffOnlyWrap.classList.toggle("hidden", state.configViewMode === "yaml");

  const host = $("configDiffHost");
  if (state.configViewMode === "yaml") {
    const rawText = (bundle.config_yaml && bundle.config_yaml.trim())
      ? bundle.config_yaml
      : (bundle.config && Object.keys(bundle.config).length ? JSON.stringify(bundle.config, null, 2) : "");
    if (!rawText) {
      host.innerHTML = `<div class="empty-state-sm">未找到可解析的 YAML 配置文件。</div>`;
      return;
    }
    const q = state.configSearch.trim().toLowerCase();
    const allLines = rawText.split("\n");
    const entries = allLines
      .map((ln, idx) => ({ ln, num: idx + 1 }))
      .filter(({ ln }) => !q || ln.toLowerCase().includes(q));
    host.innerHTML = `
      <div class="diff-toolbar" style="margin-top:2px;">
        <span class="mono" style="font-size:11.5px;color:var(--text-secondary)">${escHtml(bundle.config_path || `${bundle.summary.id}.yaml`)} · ${entries.length} / ${allLines.length} lines</span>
        <button class="btn-ghost" id="copyConfigYamlBtn">复制配置</button>
      </div>
      <div class="diff-viewer" style="max-height:460px;">
        ${entries.length
          ? entries.map(({ ln, num }) => `<div class="diff-line"><span class="diff-ln">${num}</span><span>${escHtml(ln)}</span></div>`).join("")
          : `<div class="empty-state-sm">没有匹配的 YAML 配置行。</div>`}
      </div>
    `;
    host.querySelector("#copyConfigYamlBtn")?.addEventListener("click", (ev) => {
      const btn = ev.currentTarget;
      if (navigator.clipboard) {
        navigator.clipboard.writeText(rawText).catch(() => {});
        btn.textContent = "已复制 ✓";
        setTimeout(() => { btn.textContent = "复制配置"; }, 1200);
      }
    });
    return;
  }

  const flatByRun = cols.map((rid) => flattenConfig(state.runCache.get(rid)?.config || {}));
  const allKeys = [...new Set(flatByRun.flatMap((m) => Object.keys(m)))].sort();
  const q = state.configSearch.trim().toLowerCase();

  const rows = allKeys.filter((k) => {
    if (q && !k.toLowerCase().includes(q) && !flatByRun.some((m) => String(m[k] ?? "").toLowerCase().includes(q))) {
      return false;
    }
    if (state.configDiffOnly && cols.length > 1) {
      const vals = new Set(flatByRun.map((m) => m[k] ?? "—"));
      if (vals.size <= 1) return false;
    }
    return true;
  });

  if (!rows.length) {
    host.innerHTML = `<div class="empty-state-sm">${allKeys.length ? "没有匹配的配置差异项。" : "未找到可解析的 YAML 配置文件。"}</div>`;
    return;
  }

  const keyColPct = cols.length === 1 ? 38 : Math.max(24, 34 - cols.length * 2);
  const valColPct = ((100 - keyColPct) / Math.max(1, cols.length)).toFixed(1);
  host.innerHTML = `
    <table class="data-table config-diff-table">
      <thead>
        <tr>
          <th style="width:${keyColPct}%">Config Key (${rows.length})</th>
          ${cols.map((rid) => `<th class="mono" style="width:${valColPct}%">${escHtml(rid)}</th>`).join("")}
        </tr>
      </thead>
      <tbody>
        ${rows.map((k) => {
          const vals = flatByRun.map((m) => m[k] ?? "—");
          const isDiff = cols.length > 1 && new Set(vals).size > 1;
          return `
            <tr class="${isDiff ? "diff-row-changed" : ""}">
              <td class="mono" style="color:var(--text-secondary)">${escHtml(k)}</td>
              ${vals.map((v) => `<td class="mono ${isDiff ? "diff-val-changed" : ""}" style="word-break:break-all">${escHtml(v)}</td>`).join("")}
            </tr>
          `;
        }).join("")}
      </tbody>
    </table>
  `;
}

// ------------------------------------------------------------ Slide-Over / Dockable Job Inspector Drawer
function getActiveNavList(runId) {
  if (state.drawerNavList.length && state.drawerNavList.some((x) => x.runId === runId && x.jobId === state.drawerJobId)) {
    return state.drawerNavList;
  }
  const bundle = state.runCache.get(runId);
  if (!bundle) return [];
  return [...(bundle.jobs || [])]
    .sort((a, b) => (Number(b.speedup ?? -1) - Number(a.speedup ?? -1)) || a.id.localeCompare(b.id))
    .map((j) => ({ runId, jobId: j.id }));
}

function updateDrawerStepperButtons() {
  const prevBtn = $("drawerPrevBtn");
  const nextBtn = $("drawerNextBtn");
  if (!prevBtn || !nextBtn || !state.drawerOpen || !state.drawerJobId) return;
  const list = getActiveNavList(state.drawerRunId);
  const idx = list.findIndex((x) => x.runId === state.drawerRunId && x.jobId === state.drawerJobId);
  prevBtn.disabled = idx <= 0;
  nextBtn.disabled = idx < 0 || idx >= list.length - 1;
  prevBtn.style.opacity = prevBtn.disabled ? "0.35" : "1";
  nextBtn.style.opacity = nextBtn.disabled ? "0.35" : "1";
}

function stepDrawerJob(delta) {
  if (!state.drawerOpen || !state.drawerJobId) return;
  const list = getActiveNavList(state.drawerRunId);
  const idx = list.findIndex((x) => x.runId === state.drawerRunId && x.jobId === state.drawerJobId);
  if (idx < 0) return;
  const next = list[idx + delta];
  if (next) openJobDrawer(next.runId, next.jobId);
}

function syncDrawerDockLayout({ redraw = true } = {}) {
  const shell = document.querySelector(".app-shell");
  const drawer = $("inspectorDrawer");
  const backdrop = $("drawerBackdrop");
  const dockBtn = $("drawerDockBtn");
  const canDock = state.drawerDocked && state.drawerOpen && window.innerWidth >= 1200;

  shell?.classList.toggle("inspector-docked", canDock);
  drawer?.classList.toggle("docked", canDock);
  if (dockBtn) {
    dockBtn.classList.toggle("active", state.drawerDocked);
    dockBtn.textContent = state.drawerDocked ? "取消停靠" : "停靠对照";
  }
  if (state.drawerOpen) {
    backdrop?.classList.toggle("hidden", canDock);
  } else {
    backdrop?.classList.add("hidden");
  }
  if (redraw) {
    requestAnimationFrame(() => renderActiveTab());
  }
}

async function openJobDrawer(runId, jobId) {
  const epoch = ++state.drawerEpoch;
  state.diffEpoch++;
  const wasOpen = state.drawerOpen;
  if (!wasOpen) state.lastFocusEl = document.activeElement;
  state.drawerOpen = true;
  state.drawerRunId = runId;
  state.drawerJobId = jobId;
  state.drawerDetail = null;
  state.drawerDiffBase = "";
  state.drawerCodeMode = "diff";
  updateHash();

  $("inspectorDrawer").classList.add("open");
  $("inspectorDrawer").setAttribute("aria-hidden", "false");
  syncDrawerDockLayout({ redraw: !wasOpen || state.drawerDocked });
  updateDrawerStepperButtons();
  if (!wasOpen) $("drawerCloseBtn")?.focus({ preventScroll: true });

  $("drawerJobId").textContent = jobId;
  $("drawerBadges").innerHTML = `<span class="badge">Loading...</span>`;
  $("drawerMeta").textContent = `Run: ${runId}`;
  $("drawerBody").innerHTML = `
    <div class="drawer-section skeleton-card">
      <div class="skeleton-line w60"></div>
      <div class="skeleton-line lg w80"></div>
      <div class="skeleton-line w50"></div>
    </div>
    <div class="drawer-section skeleton-card">
      <div class="skeleton-line w50"></div>
      <div class="skeleton-line w80"></div>
      <div class="skeleton-line w60"></div>
    </div>
  `;

  try {
    const detail = await apiFetch(`/runs/${encodeURIComponent(runId)}/jobs/${encodeURIComponent(jobId)}`);
    if (epoch !== state.drawerEpoch || !state.drawerOpen || state.drawerJobId !== jobId || state.drawerRunId !== runId) return;
    state.drawerDetail = detail;
    renderDrawerHeader(detail);
    renderDrawerBody();
    updateDrawerStepperButtons();
  } catch (err) {
    if (epoch !== state.drawerEpoch || !state.drawerOpen) return;
    $("drawerBody").innerHTML = `<div class="error-box">加载失败: ${escHtml(err.message)}</div>`;
  }
}

function closeJobDrawer() {
  const wasDocked = state.drawerDocked && state.drawerOpen;
  state.drawerEpoch++;
  state.diffEpoch++;
  state.drawerOpen = false;
  state.drawerJobId = null;
  state.drawerRunId = null;
  $("inspectorDrawer").classList.remove("open");
  $("inspectorDrawer").setAttribute("aria-hidden", "true");
  syncDrawerDockLayout({ redraw: wasDocked });
  updateHash();
  if (state.lastFocusEl && typeof state.lastFocusEl.focus === "function") {
    state.lastFocusEl.focus({ preventScroll: true });
  }
  state.lastFocusEl = null;
}

function renderDrawerHeader(detail) {
  const j = detail.job;
  $("drawerJobId").textContent = j.id;
  const badges = [
    `<span class="status-badge status-${escHtml(j.status)}">${escHtml(j.status)}</span>`,
    `<span class="badge">${escHtml(j.tier)}</span>`,
    `<span class="badge">${escHtml(j.agent)}</span>`,
    j.is_ensemble ? `<span class="badge amber">★ Ensemble (${j.parent_ids.length}P)</span>` : "",
    j.certified ? `<span class="badge pd">✓ Certified ×${j.certified_count}</span>` : "",
  ].filter(Boolean);
  $("drawerBadges").innerHTML = badges.join("");

  const dur = j.started_at && j.finished_at ? `${(j.finished_at - j.started_at).toFixed(1)}s eval` : "";
  const qwait = j.submitted_at && j.started_at ? `${(j.started_at - j.submitted_at).toFixed(1)}s wait` : "";
  const pre = j.prebuild_s ? `${j.prebuild_s.toFixed(1)}s prebuild` : "";
  const srcKb = detail.source_bytes ? `${(detail.source_bytes / 1024).toFixed(1)} KB src` : "no local src";
  $("drawerMeta").textContent = [state.drawerRunId, qwait, pre, dur, srcKb].filter(Boolean).join("  ·  ");
}

function renderDrawerBody() {
  const detail = state.drawerDetail;
  if (!detail) return;
  const body = $("drawerBody");

  if (state.drawerTab === "overview") {
    renderDrawerOverview(body, detail);
  } else if (state.drawerTab === "profiler") {
    renderDrawerProfiler(body, detail);
  } else if (state.drawerTab === "patches") {
    renderDrawerPatches(body, detail);
  } else if (state.drawerTab === "diff") {
    renderDrawerDiff(body, detail).catch((err) => {
      if (state.drawerOpen && state.drawerTab === "diff") {
        body.innerHTML = `<div class="error-box">加载 Diff 失败: ${escHtml(err.message)}</div>`;
      }
    });
  }
}

function renderDrawerOverview(body, detail) {
  const j = detail.job;
  const ex = j.extra || {};
  const gate = ex.spec_acceptance_gate || null;
  const bs = j.bucket_speedups || ex.bucket_speedups || null;
  const lin = detail.lineage || {};

  const kpis = [
    { k: "Speedup", v: fmtMetric("speedup", j.speedup), accent: "var(--accent-amber)" },
    { k: "Steady Speedup", v: fmtMetric("steady_speedup", j.steady_speedup) },
    { k: "Decode TPS", v: fmtMetric("decode_tps", j.decode_tps) },
    { k: "Prefill TPS", v: fmtMetric("prefill_tps", j.prefill_tps) },
    { k: "Baseline TPS", v: fmtMetric("baseline_tps", j.baseline_tps) },
    { k: "Variance %", v: fmtMetric("variance_pct", j.variance_pct) },
    { k: "Token Match", v: j.token_match != null ? `${(j.token_match * 100).toFixed(2)}%` : "—" },
    { k: "Max Logit Δ", v: fmtMetric("max_logit_abs_diff", j.max_logit_abs_diff) },
  ];

  // Bucket speedups diverging bars
  let bucketsHtml = "";
  if (bs && Object.keys(bs).length) {
    bucketsHtml = `
      <div class="drawer-section">
        <h4>M-Regime 分桶加速比 (vs 1.00×)</h4>
        <div style="display:flex;flex-direction:column;gap:8px;">
          ${Object.entries(bs).map(([k, v]) => {
            const num = Number(v);
            const pct = Math.min(100, Math.max(4, Math.abs(num - 1.0) * 240));
            const col = num >= 1.0 ? "var(--accent-emerald)" : "var(--accent-rose)";
            return `
              <div style="display:grid;grid-template-columns:150px minmax(0,1fr) 64px;gap:10px;align-items:center;font-size:12px;">
                <span class="mono">${escHtml(k)}</span>
                <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${col}"></div></div>
                <strong class="mono num" style="text-align:right;color:${col}">${num.toFixed(4)}×</strong>
              </div>
            `;
          }).join("")}
        </div>
      </div>
    `;
  }

  // Speculative decoding gate
  let specHtml = "";
  if (j.spec_accept_length != null || gate) {
    specHtml = `
      <div class="drawer-section">
        <h4>Speculative Decoding 验收 (NEXTN / DSpark)</h4>
        <div class="metric-grid-4">
          <div class="mini-metric"><div class="mini-metric-k">Accept Len τ</div><div class="mini-metric-v mono">${j.spec_accept_length != null ? j.spec_accept_length.toFixed(3) : "—"}</div></div>
          <div class="mini-metric"><div class="mini-metric-k">Accept Rate</div><div class="mini-metric-v mono">${j.spec_accept_rate != null ? `${(j.spec_accept_rate * 100).toFixed(2)}%` : "—"}</div></div>
          <div class="mini-metric"><div class="mini-metric-k">vs Baseline τ</div><div class="mini-metric-v mono">${gate?.baseline_accept_length != null ? gate.baseline_accept_length.toFixed(3) : "—"}</div></div>
          <div class="mini-metric"><div class="mini-metric-k">Gate Ratio</div><div class="mini-metric-v mono" style="color:${gate?.ok === false ? "var(--accent-rose)" : "var(--accent-emerald)"}">${j.spec_accept_ratio != null ? `${j.spec_accept_ratio.toFixed(3)}×` : (gate?.ok ? "PASS" : "—")}</div></div>
        </div>
        ${gate?.detail ? `<div style="margin-top:8px;font-size:11.5px;color:var(--text-secondary)">${escHtml(gate.detail)}</div>` : ""}
      </div>
    `;
  }

  // Lineage links
  const anc = lin.ancestors || [];
  const ch = lin.children || [];
  const lineageHtml = `
    <div class="drawer-section">
      <h4>谱系关系 (Depth ${lin.depth || 0})</h4>
      <div style="margin-bottom:8px;font-size:11.5px;color:var(--text-secondary)">
        <strong>Parents / Ancestors (${anc.length}):</strong>
        <div style="display:flex;gap:5px;flex-wrap:wrap;margin-top:5px;">
          ${anc.length ? anc.map((a) => a.missing
            ? `<span class="micro-tag">${escHtml(a.id)} (missing)</span>`
            : `<button class="job-chip" data-open-job="${escHtml(a.id)}">${escHtml(a.id)} ${a.speedup != null ? `${Number(a.speedup).toFixed(3)}×` : ""}</button>`
          ).join("") : `<span style="color:var(--text-muted)">Root (Baseline)</span>`}
        </div>
      </div>
      <div style="font-size:11.5px;color:var(--text-secondary)">
        <strong>Direct Children (${ch.length}):</strong>
        <div style="display:flex;gap:5px;flex-wrap:wrap;margin-top:5px;">
          ${ch.length ? ch.map((c) => `<button class="job-chip" data-open-job="${escHtml(c.id)}">${escHtml(c.id)} ${c.speedup != null ? `${Number(c.speedup).toFixed(3)}×` : ""}</button>`).join("") : `<span style="color:var(--text-muted)">Leaf node</span>`}
        </div>
      </div>
    </div>
  `;

  // Certificates
  const certs = j.certificates || [];
  const certsHtml = certs.length ? `
    <div class="drawer-section">
      <h4>Verifier 审计证书 (${certs.length})</h4>
      ${certs.map((c) => `
        <div style="padding:7px 9px;border-radius:7px;background:var(--bg-elevated);border:1px solid var(--border);margin-bottom:6px;font-size:11.5px;">
          <div style="display:flex;justify-content:space-between;">
            <strong class="mono" style="color:var(--accent-cyan)">${escHtml(c.patch || c.func || "verified")}</strong>
            <span class="mono" style="color:var(--text-muted)">by ${escHtml(c.agent || "verifier")}</span>
          </div>
          ${c.scope ? `<div style="margin-top:3px;color:var(--text-secondary)">Scope: ${escHtml(c.scope)}</div>` : ""}
          ${c.note ? `<div style="margin-top:2px;color:var(--text-muted)">${escHtml(c.note)}</div>` : ""}
        </div>
      `).join("")}
    </div>
  ` : "";

  body.innerHTML = `
    <div class="drawer-section">
      <h4>核心指标记分卡</h4>
      <div class="metric-grid-4">
        ${kpis.map((m) => `
          <div class="mini-metric">
            <div class="mini-metric-k">${m.k}</div>
            <div class="mini-metric-v mono" ${m.accent ? `style="color:${m.accent}"` : ""}>${escHtml(m.v)}</div>
          </div>
        `).join("")}
      </div>
    </div>
    ${j.note ? `<div class="drawer-section"><h4>实验备注 (Note)</h4><div style="font-size:12.5px;color:var(--text-primary);white-space:pre-wrap;word-break:break-word;">${escHtml(j.note)}</div></div>` : ""}
    ${j.error ? `<div class="drawer-section"><h4>错误信息 (Error)</h4><div class="error-box">${escHtml(j.error)}</div></div>` : ""}
    ${bucketsHtml}
    ${specHtml}
    ${certsHtml}
    ${lineageHtml}
    ${(j.tags || []).length ? `<div class="drawer-section"><h4>优化标签 (${j.tags.length})</h4><div style="display:flex;gap:5px;flex-wrap:wrap;">${j.tags.map((t) => `<span class="micro-tag">${escHtml(t)}</span>`).join("")}</div></div>` : ""}
  `;

  body.querySelectorAll("[data-open-job]").forEach((btn) => {
    btn.addEventListener("click", () => openJobDrawer(state.drawerRunId, btn.getAttribute("data-open-job")));
  });
}

function renderDrawerProfiler(body, detail) {
  const j = detail.job;
  const rf = j.extra?.roofline || null;
  const pkr = detail.parsed_kernel_report || null;
  const rg = pkr?.roofline_gap || null;
  const sc = rf?.spec_ceiling || pkr?.spec_ceiling || null;

  if (!rf && !pkr) {
    body.innerHTML = `<div class="empty-state">该 Job 未采集 Roofline 或 CUPTI Kernel Trace 报表（通常仅在 <code>trace_kernels: true</code> 或提升候选上触发）。</div>`;
    return;
  }

  const parts = [];

  // Roofline & HBM Gauge
  const achHbm = rf?.achieved_decode_hbm_gbps ?? rg?.achieved_hbm_gbps;
  const peakHbm = rf?.hbm_peak_gbps ?? rg?.peak_hbm_gbps;
  const hbmPct = rf?.hbm_roofline_pct ?? rg?.hbm_pct;
  const flags = [...new Set([...(rf?.bottleneck_flags || []), ...(rg?.flags || [])])];
  const hints = [...new Set([...(rf?.hints || []), ...(pkr?.hints || [])])];

  parts.push(`
    <div class="drawer-section">
      <h4>Roofline &amp; HBM 带宽诊断 <span class="micro-tag" style="margin-left:6px;text-transform:none">模型活跃权重估算</span></h4>
      <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:5px;">
        <span>Decode 有效 HBM 带宽利用率</span>
        <strong class="mono">${achHbm != null ? `${achHbm.toFixed(0)} / ${peakHbm?.toFixed(0) || "?"} GB/s (${hbmPct?.toFixed(1) || "?"}%)` : `Peak ${peakHbm?.toFixed(0) || "—"} GB/s`}</strong>
      </div>
      <div class="bar-track" style="height:10px;margin-bottom:8px;">
        <div class="bar-fill" style="width:${Math.min(100, hbmPct || 0)}%;background:linear-gradient(90deg,#06b6d4,#10b981)"></div>
      </div>
      <div style="font-size:11px;color:var(--text-muted);margin-bottom:8px;">依据：每 Rank 活跃权重字节 × Decode Step/s（非 NCU 硬件 DRAM 计数器实测）</div>
      ${flags.length ? `<div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:8px;">${flags.map((f) => `<span class="badge rose">${escHtml(f)}</span>`).join("")}</div>` : ""}
      ${hints.length ? `<ul style="margin:0;padding-left:18px;font-size:12px;color:var(--text-secondary)">${hints.map((h) => `<li>${escHtml(h)}</li>`).join("")}</ul>` : ""}
    </div>
  `);

  // Speculative Ceiling Decomposition
  if (sc) {
    const fCeil = sc.f_ceiling;
    const fTau = sc.f_tau;
    const fKern = sc.f_kernel;
    const fEng = sc.f_engine;
    const focus = sc.primary_direction || sc.focus;
    const tauInfo = sc.tau != null && sc.tau_best != null ? ` (${Number(sc.tau).toFixed(2)}→${Number(sc.tau_best).toFixed(1)})` : "";
    parts.push(`
      <div class="drawer-section">
        <h4>Speculative Ceiling 理论加速上限分解 ${focus ? `<span class="badge amber" style="margin-left:6px">Focus: ${escHtml(focus)}</span>` : ""}</h4>
        <div class="mono" style="font-size:11px;color:var(--text-secondary);margin-bottom:8px;">
          F_ceiling = F_τ × F_kernel × F_engine · 基于当前 Batch 与 90% HBM 峰值假设（非单轮直接兑现收益）
        </div>
        <div class="metric-grid-4">
          <div class="mini-metric"><div class="mini-metric-k">F_ceiling (理论上限)</div><div class="mini-metric-v mono" style="color:var(--accent-amber)">${fCeil != null ? `${Number(fCeil).toFixed(2)}×` : "—"}</div></div>
          <div class="mini-metric"><div class="mini-metric-k">F_τ (每步接受长度${escHtml(tauInfo)})</div><div class="mini-metric-v mono">${fTau != null ? `${Number(fTau).toFixed(2)}×` : "—"}</div></div>
          <div class="mini-metric"><div class="mini-metric-k">F_kernel (算子带宽空间)</div><div class="mini-metric-v mono">${fKern != null ? `${Number(fKern).toFixed(2)}×` : "—"}</div></div>
          <div class="mini-metric"><div class="mini-metric-k">F_engine (气泡/框架空间)</div><div class="mini-metric-v mono">${fEng != null ? `${Number(fEng).toFixed(2)}×` : "—"}</div></div>
        </div>
      </div>
    `);
  }

  // Streams, Bubbles & Spec Stages
  if (pkr?.streams_bubbles || pkr?.spec_stages) {
    const sb = pkr.streams_bubbles || {};
    const ss = pkr.spec_stages || {};
    parts.push(`
      <div class="drawer-section">
        <h4>GPU 并发流、气泡与 Verify/Draft 占比</h4>
        <div class="metric-grid-4" style="margin-bottom:8px;">
          <div class="mini-metric"><div class="mini-metric-k">Streams / Span</div><div class="mini-metric-v mono">${sb.streams ?? "—"} · ${sb.span_ms != null ? `${sb.span_ms}ms` : "—"}</div></div>
          <div class="mini-metric"><div class="mini-metric-k">GPU Idle Bubble</div><div class="mini-metric-v mono" style="color:${(sb.bubble_pct || 0) > 20 ? "var(--accent-rose)" : "var(--accent-emerald)"}">${sb.bubble_pct != null ? `${sb.bubble_pct}%` : "—"}</div></div>
          <div class="mini-metric"><div class="mini-metric-k">Multi-Stream Overlap</div><div class="mini-metric-v mono">${sb.overlap_pct != null ? `${sb.overlap_pct}%` : "—"}</div></div>
          <div class="mini-metric"><div class="mini-metric-k">Verify / Draft</div><div class="mini-metric-v mono">${ss.verify_pct != null ? `${ss.verify_pct}% / ${ss.draft_pct ?? "—"}%` : "—"}</div></div>
        </div>
      </div>
    `);
  }

  // Top Kernels Table (with click-to-copy full template kernel name)
  if (pkr?.kernels?.length) {
    const catColors = { moe: "#f59e0b", attention_mla: "#06b6d4", gemm_gemv: "#10b981", comm: "#a855f7", other: "#64748b" };
    parts.push(`
      <div class="drawer-section">
        <h4>Top CUDA Kernels (${pkr.kernels.length}) <span style="font-weight:400;text-transform:none;color:var(--text-muted)">· 点击算子名复制</span></h4>
        ${pkr.kernels.map((k) => {
          const col = catColors[k.category] || "#64748b";
          return `
            <div class="kernel-row">
              <strong class="mono" style="color:${col}">${k.pct.toFixed(1)}%</strong>
              <span class="mono">${k.ms.toFixed(2)}ms</span>
              <span class="micro-tag" style="border-color:${col};color:${col}">${escHtml(k.category)}</span>
              <span class="kernel-name copyable-kernel" data-copy="${escHtml(k.name)}" title="点击复制完整名称：${escHtml(k.name)} (×${k.launches})" style="cursor:pointer">${escHtml(k.name)} <span style="color:var(--text-muted)">×${k.launches}</span></span>
            </div>
          `;
        }).join("")}
      </div>
    `);
  }

  // Trace Diff vs Baseline
  if (pkr?.trace_diff?.deltas?.length) {
    parts.push(`
      <div class="drawer-section">
        <h4>Trace Diff vs Baseline <span style="font-weight:400;text-transform:none;color:var(--text-muted)">· 并发流下耗时不可直接线性相加</span></h4>
        <div class="mono" style="font-size:11px;color:var(--text-secondary);margin-bottom:8px;">${escHtml(pkr.trace_diff.header || "")}</div>
        ${pkr.trace_diff.deltas.map((d) => {
          const good = d.delta_ms < 0;
          const neutral = Math.abs(d.delta_ms) < 0.005;
          const col = neutral ? "var(--text-secondary)" : (good ? "var(--accent-emerald)" : "var(--accent-rose)");
          const lDelta = d.delta_launches ? `${d.delta_launches > 0 ? "+" : ""}${d.delta_launches}` : "0";
          return `
            <div style="display:grid;grid-template-columns:76px 66px 76px minmax(0,1fr);gap:8px;padding:4px 0;border-bottom:1px solid var(--border);font-size:11.5px;align-items:center;">
              <strong class="mono" style="color:${col}">${d.delta_ms > 0 ? "+" : ""}${d.delta_ms.toFixed(2)}ms</strong>
              <span class="mono" style="color:var(--text-muted);font-size:10.5px" title="Launch 次数变化">${lDelta}x</span>
              <span class="micro-tag" style="color:${col}">${escHtml(d.kind)}</span>
              <span class="kernel-name copyable-kernel" data-copy="${escHtml(d.name)}" title="点击复制：${escHtml(d.name)}" style="cursor:pointer">${escHtml(d.name)}</span>
            </div>
          `;
        }).join("")}
      </div>
    `);
  }

  if (detail.kernel_report) {
    parts.push(`
      <details class="drawer-section">
        <summary style="cursor:pointer;font-weight:700;font-size:12px;color:var(--text-secondary)">查看原始 Kernel Report 文本</summary>
        <pre style="margin:8px 0 0;font-size:11px;overflow:auto;max-height:260px;color:var(--text-secondary)">${escHtml(detail.kernel_report)}</pre>
      </details>
    `);
  }

  body.innerHTML = parts.join("");
  body.querySelectorAll(".copyable-kernel").forEach((el) => {
    el.addEventListener("click", () => {
      const txt = el.getAttribute("data-copy") || "";
      if (navigator.clipboard && txt) {
        navigator.clipboard.writeText(txt).catch(() => {});
        const old = el.style.color;
        el.style.color = "var(--accent-cyan)";
        setTimeout(() => { el.style.color = old; }, 450);
      }
    });
  });
}

function renderDrawerPatches(body, detail) {
  const pi = detail.patch_inspection;
  if (!pi) {
    body.innerHTML = `<div class="empty-state">该候选未在本地归档 <code>.py</code> 源码文件，无法执行 <code>@kiln_patch</code> 静态解析。</div>`;
    return;
  }

  const patches = pi.patches || [];
  body.innerHTML = `
    <div class="drawer-section">
      <h4>AST 模块概览 ${pi.shallow ? `<span class="badge amber">Fast Shallow Scan (>450KB)</span>` : `<span class="badge emerald">Full AST</span>`}</h4>
      <div class="metric-grid-4">
        <div class="mini-metric"><div class="mini-metric-k">@kiln_patch 数</div><div class="mini-metric-v mono">${patches.length}</div></div>
        <div class="mini-metric"><div class="mini-metric-k">Target 符号数</div><div class="mini-metric-v mono">${(pi.targets || []).length}</div></div>
        <div class="mini-metric"><div class="mini-metric-k">Effective Phase</div><div class="mini-metric-v mono">${escHtml(pi.effective_phase || "all")}</div></div>
        <div class="mini-metric"><div class="mini-metric-k">C++/CUDA Build</div><div class="mini-metric-v mono">${(pi.build_triggers || []).length ? pi.build_triggers.join(" · ") : "pure py"}</div></div>
      </div>
    </div>
    ${(pi.warnings || []).length ? `
      <div class="drawer-section">
        <h4>静态风险提示 (Triton / PDL Hazards)</h4>
        <div class="error-box">${pi.warnings.map(escHtml).join("\n")}</div>
      </div>
    ` : ""}
    <div class="drawer-section">
      <h4>Patch 清单 (${patches.length})</h4>
      ${patches.length ? `
        <div class="table-scroll" style="max-height:420px">
          <table class="data-table config-diff-table">
            <thead><tr><th style="width:32%">Patch Name</th><th style="width:16%">Phase</th><th style="width:52%">Targets</th></tr></thead>
            <tbody>
              ${patches.map((p) => `
                <tr>
                  <td class="mono"><strong>${escHtml(p.name || "—")}</strong></td>
                  <td><span class="micro-tag pd">${escHtml(p.phase || "all")}</span></td>
                  <td class="mono" style="font-size:11px;color:var(--text-secondary)">${escHtml((p.targets || []).join(", ") || "—")}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      ` : `<div class="empty-state-sm">该候选采用自定义 <code>make_forward(model)</code>（未使用 <code>@kiln_patch</code> 装饰器）。</div>`}
    </div>
  `;
}

async function renderDrawerDiff(body, detail, { full = false } = {}) {
  if (!detail.has_source) {
    body.innerHTML = `<div class="empty-state">该候选未在本地归档 <code>.py</code> 源码文件。</div>`;
    return;
  }

  const bases = detail.diff_bases || [];
  if (!state.drawerDiffBase) {
    const firstWithSrc = bases.find((b) => b.has_source);
    state.drawerDiffBase = firstWithSrc ? firstWithSrc.id : "baseline";
  }

  const ctx = {
    epoch: ++state.diffEpoch,
    runId: state.drawerRunId,
    jobId: state.drawerJobId,
    baseId: state.drawerDiffBase,
    full,
  };
  const isStillValid = () =>
    state.drawerOpen &&
    state.drawerTab === "diff" &&
    state.drawerRunId === ctx.runId &&
    state.drawerJobId === ctx.jobId &&
    state.diffEpoch === ctx.epoch;

  const cacheKey = `${ctx.runId}:${ctx.jobId}:${ctx.baseId}:${ctx.full ? "full" : "trim"}`;
  body.innerHTML = `<div class="empty-state">正在计算 Unified Diff...</div>`;

  let payload = state.drawerDiffCache.get(cacheKey);
  if (!payload) {
    payload = await apiFetch(
      `/runs/${encodeURIComponent(ctx.runId)}/jobs/${encodeURIComponent(ctx.jobId)}/diff?base_id=${encodeURIComponent(ctx.baseId)}&full=${ctx.full}`
    );
    state.drawerDiffCache.set(cacheKey, payload);
  }
  if (!isStillValid()) return;

  const toolbar = `
    <div class="diff-toolbar">
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
        <select id="drawerBaseSelect" class="ctrl-select sm">
          ${bases.map((b) => `<option value="${escHtml(b.id)}" ${b.id === ctx.baseId ? "selected" : ""}>${escHtml(b.label)}${b.has_source ? "" : " (无本地源码)"}</option>`).join("")}
        </select>
        <div class="seg-control" id="drawerCodeModeToggle">
          <button class="seg-btn ${state.drawerCodeMode === "diff" ? "active" : ""}" data-cmode="diff">Unified Diff</button>
          <button class="seg-btn ${state.drawerCodeMode === "source" ? "active" : ""}" data-cmode="source">完整源码</button>
        </div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        ${payload.has_base_source ? `<span class="mono" style="font-size:11.5px"><span style="color:var(--accent-emerald)">+${payload.added_lines}</span> / <span style="color:var(--accent-rose)">-${payload.removed_lines}</span></span>` : ""}
        <span class="mono" style="font-size:11px;color:var(--text-muted)">${(payload.total_source_bytes / 1024).toFixed(1)} KB</span>
      </div>
    </div>
  `;

  let viewerHtml = "";
  if (state.drawerCodeMode === "diff") {
    if (!payload.has_base_source) {
      viewerHtml = `<div class="empty-state-sm">所选基线 (${escHtml(payload.base_label)}) 本地无源码文件，请切换其他基线或切到「完整源码」查看。</div>`;
    } else if (!payload.diff_lines.length) {
      if (payload.source_equal === false || payload.comparison_complete === false) {
        const cmpN = payload.compared_lines || 20000;
        viewerHtml = `
          <div class="empty-state-sm">
            <div>前 <strong>${cmpN.toLocaleString()}</strong> 行与 ${escHtml(payload.base_label)} 相同，但<strong>全文存在改动</strong>（大文件快速预览仅比对前缀）。</div>
            <div style="margin-top:10px;"><button class="btn-ghost" id="loadFullDiffBtn">计算完整 Diff</button></div>
          </div>
        `;
      } else {
        viewerHtml = `<div class="empty-state-sm">与基线 ${escHtml(payload.base_label)} 源码完全一致（0 差异）。</div>`;
      }
    } else {
      const partialNote = payload.comparison_complete === false
        ? `（仅比对前 ${(payload.compared_lines || 20000).toLocaleString()} 行）`
        : "";
      viewerHtml = `
        <div class="diff-viewer">
          ${payload.diff_lines.map((ln, idx) => {
            const cls = ln.startsWith("@@") ? "hunk" : (ln.startsWith("+") && !ln.startsWith("+++") ? "add" : (ln.startsWith("-") && !ln.startsWith("---") ? "del" : ""));
            return `<div class="diff-line ${cls}"><span class="diff-ln">${idx + 1}</span><span>${escHtml(ln)}</span></div>`;
          }).join("")}
        </div>
        ${(payload.diff_truncated || payload.comparison_complete === false) ? `<div style="margin-top:8px;display:flex;justify-content:space-between;align-items:center;font-size:11.5px;color:var(--text-muted)"><span>已显示 ${payload.diff_lines.length} / ${payload.total_diff_lines} 行 ${partialNote}</span><button class="btn-ghost" id="loadFullDiffBtn">加载完整 Diff</button></div>` : ""}
      `;
    }
  } else {
    const lines = (payload.source || "").split("\n");
    viewerHtml = `
      <div class="diff-viewer">
        ${lines.map((ln, idx) => `<div class="diff-line"><span class="diff-ln">${idx + 1}</span><span>${escHtml(ln)}</span></div>`).join("")}
      </div>
      ${payload.source_truncated ? `<div style="margin-top:8px;display:flex;justify-content:space-between;align-items:center;font-size:11.5px;color:var(--text-muted)"><span>Mega-Ensemble 文件较大（${(payload.total_source_bytes / 1024).toFixed(0)} KB），已预览前 250 KB</span><button class="btn-ghost" id="loadFullDiffBtn">加载完整文件</button></div>` : ""}
    `;
  }

  body.innerHTML = `<div class="drawer-section">${toolbar}${viewerHtml}</div>`;

  body.querySelector("#drawerBaseSelect")?.addEventListener("change", (ev) => {
    state.drawerDiffBase = ev.target.value;
    renderDrawerDiff(body, detail).catch(() => {});
  });
  body.querySelectorAll("[data-cmode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.drawerCodeMode = btn.getAttribute("data-cmode");
      renderDrawerDiff(body, detail, { full }).catch(() => {});
    });
  });
  body.querySelector("#loadFullDiffBtn")?.addEventListener("click", () => {
    renderDrawerDiff(body, detail, { full: true }).catch(() => {});
  });
}

// ------------------------------------------------------------ URL Hash State
function parseHash() {
  const out = {};
  const raw = (location.hash || "").replace(/^#/, "");
  if (!raw) return out;
  raw.split("&").forEach((kv) => {
    const [k, v] = kv.split("=");
    if (k && v !== undefined) out[decodeURIComponent(k)] = decodeURIComponent(v);
  });
  return out;
}

function updateHash() {
  const parts = [];
  if (state.activeRunId) parts.push(`run=${encodeURIComponent(state.activeRunId)}`);
  if (state.compareRunIds.size > 0) {
    parts.push(`compare=${encodeURIComponent([...state.compareRunIds].join(","))}`);
  }
  if (state.activeTab) parts.push(`tab=${encodeURIComponent(state.activeTab)}`);
  if (state.drawerOpen && state.drawerJobId) {
    if (state.drawerRunId && state.drawerRunId !== state.activeRunId) {
      parts.push(`jobRun=${encodeURIComponent(state.drawerRunId)}`);
    }
    parts.push(`job=${encodeURIComponent(state.drawerJobId)}`);
    if (state.drawerTab && state.drawerTab !== "overview") {
      parts.push(`dtab=${encodeURIComponent(state.drawerTab)}`);
    }
  }
  const next = `#${parts.join("&")}`;
  if (location.hash !== next) history.replaceState(null, "", next);
}

// ------------------------------------------------------------ Event Wiring
function scheduleNextPoll() {
  if (!state.pollActive) return;
  state.pollTimer = setTimeout(async () => {
    if (!state.pollActive) return;
    try {
      await refreshWorkspace({ clearDiffCache: false });
    } catch {
      // Keep current rendered data on transient poll failure.
    }
    scheduleNextPoll();
  }, 5000);
}

function bindEvents() {
  $("themeToggleBtn").addEventListener("click", toggleTheme);
  $("refreshBtn").addEventListener("click", () => {
    refreshWorkspace({ clearDiffCache: true }).catch(() => {});
  });

  // Collapsible Sidebar
  const setSidebarCollapsed = (collapsed) => {
    state.sidebarCollapsed = collapsed;
    document.querySelector(".app-shell")?.classList.toggle("sidebar-collapsed", collapsed);
    $("sidebarExpandBtn")?.classList.toggle("hidden", !collapsed);
    setTimeout(() => renderActiveTab(), 210);
  };
  $("sidebarCollapseBtn")?.addEventListener("click", () => setSidebarCollapsed(true));
  $("sidebarExpandBtn")?.addEventListener("click", () => setSidebarCollapsed(false));

  // Sticky Run Context Bar via IntersectionObserver
  const topHeader = $("topHeader");
  const mainArea = document.querySelector(".main-area");
  const stickyCtx = $("stickyRunContext");
  if (topHeader && mainArea && stickyCtx && typeof IntersectionObserver !== "undefined") {
    const obs = new IntersectionObserver(
      (entries) => {
        const visible = entries[0]?.isIntersecting ?? true;
        stickyCtx.classList.toggle("hidden", visible);
      },
      { root: mainArea, threshold: 0.05 }
    );
    obs.observe(topHeader);
  }

  // Stage Maximize Toggles (Hero Chart & DAG)
  const toggleStageMaximize = (btnId) => {
    const btn = $(btnId);
    const card = btn?.closest(".panel-card");
    if (!card) return;
    const willMax = !card.classList.contains("stage-maximized");
    document.querySelectorAll(".panel-card.stage-maximized").forEach((c) => c.classList.remove("stage-maximized"));
    if (willMax) card.classList.add("stage-maximized");
    requestAnimationFrame(() => renderActiveTab());
  };
  $("heroMaximizeBtn")?.addEventListener("click", () => toggleStageMaximize("heroMaximizeBtn"));
  $("dagMaximizeBtn")?.addEventListener("click", () => toggleStageMaximize("dagMaximizeBtn"));

  $("runSearchInput").addEventListener("input", (ev) => {
    state.runSearch = ev.target.value;
    renderSidebar();
  });

  $("runFilterPills").querySelectorAll(".pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("runFilterPills").querySelectorAll(".pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.runFilter = btn.getAttribute("data-filter");
      renderSidebar();
    });
  });

  $("clearCompareBtn").addEventListener("click", () => {
    state.compareRunIds.clear();
    updateHash();
    renderSidebar();
    renderActiveTab();
  });

  $("autoPollToggle").addEventListener("change", (ev) => {
    state.pollActive = ev.target.checked;
    if (state.pollTimer) { clearTimeout(state.pollTimer); state.pollTimer = null; }
    if (state.pollActive) scheduleNextPoll();
  });

  // Main Tabs + ARIA + ArrowLeft/ArrowRight keyboard navigation
  const tabBtns = [...$("mainTabBar").querySelectorAll(".tab-btn")];
  const activateTab = (btn) => {
    const tab = btn.getAttribute("data-tab");
    state.activeTab = tab;
    tabBtns.forEach((b) => {
      const active = b === btn;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${tab}`));
    updateHash();
    renderActiveTab();
  };
  tabBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn));
    btn.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight") {
        ev.preventDefault();
        const next = tabBtns[(idx + 1) % tabBtns.length];
        next.focus();
        activateTab(next);
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        const prev = tabBtns[(idx - 1 + tabBtns.length) % tabBtns.length];
        prev.focus();
        activateTab(prev);
      }
    });
  });

  // Curves controls
  $("curveTierSelect").addEventListener("change", (ev) => { state.curveTier = ev.target.value; state.zoomDomain = null; state.zoomHistory = []; syncZoomButtons(); renderActiveTab(); });
  $("curveMetricSelect").addEventListener("change", (ev) => { state.curveMetric = ev.target.value; renderActiveTab(); });
  $("curveColorSelect").addEventListener("change", (ev) => { state.curveColorBy = ev.target.value; state.hiddenSeries.clear(); renderActiveTab(); });
  $("chkVariance").addEventListener("change", (ev) => { state.showVariance = ev.target.checked; renderActiveTab(); });
  $("chkFailedRail").addEventListener("change", (ev) => { state.showFailedRail = ev.target.checked; renderActiveTab(); });
  $("undoZoomBtn").addEventListener("click", () => {
    state.zoomDomain = state.zoomHistory.length ? state.zoomHistory.pop() : null;
    syncZoomButtons();
    renderActiveTab();
  });
  $("resetZoomBtn").addEventListener("click", () => { state.zoomDomain = null; state.zoomHistory = []; syncZoomButtons(); renderActiveTab(); });
  $("curveXMode").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("curveXMode").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.curveXMode = btn.getAttribute("data-x");
      state.zoomDomain = null;
      state.zoomHistory = [];
      syncZoomButtons();
      renderActiveTab();
    });
  });
  $("paretoXSelect").addEventListener("change", (ev) => { state.paretoX = ev.target.value; renderActiveTab(); });
  $("paretoYSelect").addEventListener("change", (ev) => { state.paretoY = ev.target.value; renderActiveTab(); });

  // Process controls
  $("dagModeToggle").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("dagModeToggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.dagMode = btn.getAttribute("data-mode");
      state.dagTransform = null;
      state.dagHandle = null;
      renderActiveTab();
    });
  });
  $("dagZoomInBtn").addEventListener("click", () => state.dagHandle?.zoomIn?.());
  $("dagZoomOutBtn").addEventListener("click", () => state.dagHandle?.zoomOut?.());
  $("dagFitBtn").addEventListener("click", () => { state.dagTransform = null; state.dagHandle?.fit?.(); });
  $("swimlaneGroupToggle").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("swimlaneGroupToggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.swimlaneGroup = btn.getAttribute("data-group");
      renderActiveTab();
    });
  });
  $("boardAgentFilter").addEventListener("change", (ev) => { state.boardAgent = ev.target.value; renderBoardPanel(state.activeRunId); });
  $("boardSearchInput").addEventListener("input", (ev) => { state.boardSearch = ev.target.value; renderBoardPanel(state.activeRunId); });

  // Archive & Leaderboard controls
  $("archiveTierSelect").addEventListener("change", (ev) => { state.archiveTier = ev.target.value; renderActiveTab(); });
  $("hmScaleToggle").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("hmScaleToggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.hmScaleMode = btn.getAttribute("data-scale");
      renderActiveTab();
    });
  });
  $("archiveTagSearch").addEventListener("input", (ev) => { state.archiveTagSearch = ev.target.value; renderActiveTab(); });
  $("lbTierFilter").addEventListener("change", (ev) => { state.lbTier = ev.target.value; renderLeaderboardTable(state.runCache.get(state.activeRunId)); });
  $("lbStatusFilter").addEventListener("change", (ev) => { state.lbStatus = ev.target.value; renderLeaderboardTable(state.runCache.get(state.activeRunId)); });
  $("lbAgentFilter").addEventListener("change", (ev) => { state.lbAgent = ev.target.value; renderLeaderboardTable(state.runCache.get(state.activeRunId)); });
  $("lbSearchInput").addEventListener("input", (ev) => { state.lbSearch = ev.target.value; renderLeaderboardTable(state.runCache.get(state.activeRunId)); });
  $("lbParetoOnly").addEventListener("change", (ev) => { state.lbParetoOnly = ev.target.checked; renderLeaderboardTable(state.runCache.get(state.activeRunId)); });
  $("lbCertifiedOnly").addEventListener("change", (ev) => { state.lbCertifiedOnly = ev.target.checked; renderLeaderboardTable(state.runCache.get(state.activeRunId)); });
  $("lbEnsembleOnly").addEventListener("change", (ev) => { state.lbEnsembleOnly = ev.target.checked; renderLeaderboardTable(state.runCache.get(state.activeRunId)); });

  $("leaderboardTable").querySelectorAll("th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.getAttribute("data-sort");
      if (k === "rank") return;
      if (state.lbSortKey === k) {
        state.lbSortDir = state.lbSortDir === "desc" ? "asc" : "desc";
      } else {
        state.lbSortKey = k;
        state.lbSortDir = k === "id" || k === "agent" ? "asc" : "desc";
      }
      $("leaderboardTable").querySelectorAll("th").forEach((h) => h.classList.remove("sorted-asc", "sorted-desc"));
      th.classList.add(state.lbSortDir === "asc" ? "sorted-asc" : "sorted-desc");
      renderLeaderboardTable(state.runCache.get(state.activeRunId));
    });
  });

  // Config Diff controls
  $("configViewToggle")?.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("configViewToggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.configViewMode = btn.getAttribute("data-cfgview");
      renderActiveTab();
    });
  });
  $("configSearchInput").addEventListener("input", (ev) => { state.configSearch = ev.target.value; renderActiveTab(); });
  $("configDiffOnlyChk").addEventListener("change", (ev) => { state.configDiffOnly = ev.target.checked; renderActiveTab(); });

  // Drawer controls
  $("drawerCloseBtn").addEventListener("click", closeJobDrawer);
  $("drawerBackdrop").addEventListener("click", closeJobDrawer);
  $("drawerPrevBtn").addEventListener("click", () => stepDrawerJob(-1));
  $("drawerNextBtn").addEventListener("click", () => stepDrawerJob(1));
  $("drawerDockBtn").addEventListener("click", () => {
    state.drawerDocked = !state.drawerDocked;
    syncDrawerDockLayout({ redraw: true });
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      const maxCard = document.querySelector(".panel-card.stage-maximized");
      if (maxCard && !state.drawerOpen) {
        maxCard.classList.remove("stage-maximized");
        requestAnimationFrame(() => renderActiveTab());
        return;
      }
      if (state.drawerOpen) closeJobDrawer();
      return;
    }
    if (!state.drawerOpen) return;
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    const typing = tag === "input" || tag === "textarea" || tag === "select";
    if (!typing && ev.key === "[") stepDrawerJob(-1);
    else if (!typing && ev.key === "]") stepDrawerJob(1);
  });
  $("drawerTabs").querySelectorAll(".dtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.drawerTab = btn.getAttribute("data-dtab");
      $("drawerTabs").querySelectorAll(".dtab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      updateHash();
      renderDrawerBody();
    });
  });

  // Auth modal submit
  $("authSubmitBtn").addEventListener("click", async () => {
    const val = $("authTokenInput").value.trim();
    if (!val) return;
    sessionStorage.setItem(TOKEN_KEY, val);
    $("authModal").classList.add("hidden");
    try {
      await loadRunsList({ preserveSelection: false });
    } catch {
      sessionStorage.removeItem(TOKEN_KEY);
      showAuthModal("令牌无效，请重试。");
    }
  });
  $("authTokenInput").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") $("authSubmitBtn").click();
  });

  // Responsive redraw on resize
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      syncDrawerDockLayout({ redraw: false });
      renderActiveTab();
    }, 120);
  });
}

// ------------------------------------------------------------ Bootstrap
async function boot() {
  initTheme();
  bindEvents();

  const h = parseHash();
  if (h.tab && ["curves", "process", "archive", "config"].includes(h.tab)) {
    state.activeTab = h.tab;
    $("mainTabBar").querySelectorAll(".tab-btn").forEach((b) => {
      const active = b.getAttribute("data-tab") === h.tab;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${h.tab}`));
  }
  if (h.dtab && ["overview", "profiler", "patches", "diff"].includes(h.dtab)) {
    state.drawerTab = h.dtab;
    $("drawerTabs").querySelectorAll(".dtab-btn").forEach((b) => b.classList.toggle("active", b.getAttribute("data-dtab") === h.dtab));
  }

  try {
    await loadRunsList({ preserveSelection: false });
    if (h.compare) {
      const ids = h.compare.split(",").filter((id) => state.runs.some((r) => r.id === id));
      for (const id of ids) {
        state.compareRunIds.add(id);
        await ensureRunLoaded(id).catch(() => null);
      }
      if (ids.length) {
        renderSidebar();
        renderActiveTab();
      }
    }
    if (h.job && (h.jobRun || state.activeRunId)) {
      openJobDrawer(h.jobRun || state.activeRunId, h.job);
    }
  } catch (err) {
    if (!String(err.message).includes("401")) {
      $("runsList").innerHTML = `<div class="error-box" style="margin:8px">无法加载看板数据: ${escHtml(err.message)}</div>`;
    }
  }
}

boot();
