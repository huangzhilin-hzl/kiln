// Bespoke PD Disaggregation (`xPyD`) & Hardware Roofline Visualizer

import { escHtml } from "./charts.js";

export function renderTopologyDiagram(host, topology) {
  if (!topology) {
    host.innerHTML = `<div class="empty-state-sm">未找到实验配置与拓扑信息。</div>`;
    return;
  }

  const spec = topology.speculative;
  const specBadge = spec && spec.method
    ? `<span class="badge amber">Spec: ${escHtml(spec.method)}${spec.num_steps ? ` ${spec.num_steps} steps` : ""}${spec.num_draft_tokens ? ` / ${spec.num_draft_tokens} draft` : ""}</span>`
    : "";

  const stackBadges = [
    topology.engine_kind ? `<span class="badge">${escHtml(topology.engine_kind)}</span>` : "",
    topology.quantization ? `<span class="badge violet">Quant: ${escHtml(topology.quantization)}</span>` : "",
    topology.attention_backend ? `<span class="badge pd">Attn: ${escHtml(topology.attention_backend)}</span>` : "",
    topology.moe_backend ? `<span class="badge">MoE: ${escHtml(topology.moe_backend)}</span>` : "",
    topology.kv_cache_dtype ? `<span class="badge">KV: ${escHtml(topology.kv_cache_dtype)}</span>` : "",
    specBadge,
  ].filter(Boolean).join("");

  let diagramHtml = "";
  if (topology.is_pd_disagg && topology.pd) {
    const pd = topology.pd;
    const evalNote = pd.eval_label && pd.target_label && pd.eval_label !== pd.target_label
      ? `<span class="badge pd">Target ${escHtml(pd.target_label)} · Eval Slice ${escHtml(pd.eval_label)}</span>`
      : `<span class="badge pd">${escHtml(pd.label)} Disaggregated</span>`;

    diagramHtml = `
      <div class="pd-stage-flow">
        <div class="pd-node-box router">
          <div class="pd-box-title">
            <span>SGLang Router</span>
            <span class="micro-tag">${escHtml(pd.router_policy || "round_robin")}</span>
          </div>
          <div class="pd-kv-line"><span>集群拓扑</span><strong>${escHtml(pd.target_label || pd.label)}</strong></div>
          <div class="pd-kv-line"><span>评测规模</span><strong>${escHtml(pd.eval_label || pd.label)} (${pd.total_gpus} GPUs)</strong></div>
          <div class="pd-kv-line"><span>Context Cap</span><strong>${topology.max_model_len ? `${Math.round(topology.max_model_len / 1024)}K` : "—"}</strong></div>
        </div>

        <div class="pd-arrow">
          <span>Prompt →</span>
          <span style="font-size:16px">⟶</span>
        </div>

        <div class="pd-node-box prefill">
          <div class="pd-box-title">
            <span>Prefill Pool (${pd.prefill_nodes}P)</span>
            <span class="micro-tag pd">${pd.prefill_total_gpus} GPUs</span>
          </div>
          <div class="pd-kv-line"><span>并行策略</span><strong>TP${pd.prefill_tp}${pd.prefill_cp > 1 ? ` / CP${pd.prefill_cp}` : ""}</strong></div>
          <div class="pd-kv-line"><span>Chunked Prefill</span><strong>${pd.chunked_prefill_size || "default"}</strong></div>
          <div class="pd-kv-line"><span>HiCache / KV Shard</span><strong>${pd.hicache_enabled ? "HiCache ✓" : "Off"} · ${pd.kv_sharding ? "Sharded" : "Local"}</strong></div>
          ${pd.max_running_prefill ? `<div class="pd-kv-line"><span>Max Running</span><strong>${pd.max_running_prefill}</strong></div>` : ""}
        </div>

        <div class="pd-arrow">
          <span class="micro-tag pd">${escHtml((pd.transfer_backend || "mooncake").toUpperCase())}</span>
          <span style="font-size:16px">⇄</span>
          <span>KV Transfer</span>
        </div>

        <div class="pd-node-box decode">
          <div class="pd-box-title">
            <span>Decode Pool (${pd.decode_nodes}D)</span>
            <span class="micro-tag">${pd.decode_total_gpus} GPUs</span>
          </div>
          <div class="pd-kv-line"><span>并行策略</span><strong>TP${pd.decode_tp}${pd.decode_dp > 1 ? ` / DP${pd.decode_dp}` : ""}${pd.decode_ep > 1 ? ` / EP${pd.decode_ep}` : ""}</strong></div>
          <div class="pd-kv-line"><span>CUDA Graph BS</span><strong>${pd.cuda_graph_max_bs || "auto"}</strong></div>
          <div class="pd-kv-line"><span>DP LM Head</span><strong>${pd.dp_lm_head ? "Enabled ✓" : "Standard"}</strong></div>
          <div class="pd-kv-line"><span>Spec Decode</span><strong>${spec?.method ? escHtml(spec.method) : "None"}</strong></div>
        </div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">${evalNote}${stackBadges}</div>
    `;
  } else {
    // Colocated / Shared-Engine / Concurrent Multi-Tier Topology
    const tierBoxes = (topology.tiers || []).map((t) => `
      <div class="pd-node-box ${t.name.includes("slow") ? "decode" : "prefill"}">
        <div class="pd-box-title">
          <span>${escHtml(t.name)} Tier</span>
          <span class="micro-tag">${escHtml(t.phase)}</span>
        </div>
        <div class="pd-kv-line"><span>Engine</span><strong>${escHtml(t.engine_kind)}</strong></div>
        <div class="pd-kv-line"><span>GPU 绑定</span><strong>${t.gpus?.length ? `[${t.gpus.join(",")}]` : (t.share_engine ? `共享 ${t.share_engine}` : `TP${topology.tensor_parallel_size || "?"}`)}</strong></div>
        <div class="pd-kv-line"><span>Repeats / Screen</span><strong>${t.repeats ?? "—"} / ${t.screen_repeats ?? "full"}</strong></div>
        <div class="pd-kv-line"><span>Workload</span><strong>${t.has_agentx ? `AgentX (c=${t.agentx_concurrency || "?"}, ${t.agentx_duration_s || "?"}s)` : `Replay (${t.max_requests || "all"} reqs)`}</strong></div>
      </div>
    `).join("");

    diagramHtml = `
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;">
        ${tierBoxes || `<div class="empty-state-sm">未配置 Tier 列表</div>`}
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:4px;">${stackBadges}</div>
    `;
  }

  // Tier Evaluation Funnel Table
  const tiersRows = (topology.tiers || []).map((t) => `
    <tr>
      <td class="mono"><strong>${escHtml(t.name)}</strong></td>
      <td>${escHtml(t.phase)}</td>
      <td class="mono">${escHtml(t.metric || "decode_tps")}</td>
      <td class="mono">${t.share_engine ? `share:${escHtml(t.share_engine)}` : (t.gpus?.length ? `[${t.gpus.join(",")}]` : "auto")}</td>
      <td class="num mono">${t.max_requests ?? "—"}</td>
      <td class="num mono">${t.screen_repeats ? `${t.screen_repeats}→${t.repeats}` : (t.repeats ?? "—")}</td>
      <td>${t.trace_kernels ? `<span class="badge emerald">CUPTI ✓</span>` : `<span style="color:var(--text-muted)">off</span>`}</td>
      <td class="num mono">${t.timeout_s ? `${t.timeout_s}s` : "—"}</td>
    </tr>
  `).join("");

  const corr = topology.correctness || {};
  const corrLine = Object.keys(corr).length
    ? `<div style="font-size:11.5px;color:var(--text-secondary);padding:8px 10px;border-radius:8px;background:var(--bg-input);border:1px solid var(--border);display:flex;gap:14px;flex-wrap:wrap;">
        <span><strong style="color:var(--text-primary)">Correctness 门控:</strong></span>
        ${Object.entries(corr).map(([k, v]) => `<span>${escHtml(k)}=<strong class="mono" style="color:var(--accent-cyan-text, var(--accent-cyan))">${escHtml(JSON.stringify(v))}</strong></span>`).join("")}
      </div>`
    : "";

  host.innerHTML = `
    <div class="pd-arch-wrap">
      ${diagramHtml}
      ${tiersRows ? `
        <div class="table-scroll" style="max-height:200px">
          <table class="data-table">
            <thead>
              <tr><th>Tier</th><th>Phase</th><th>Metric</th><th>GPUs</th><th class="num">Reqs</th><th class="num">Repeats</th><th>Profiler</th><th class="num">Timeout</th></tr>
            </thead>
            <tbody>${tiersRows}</tbody>
          </table>
        </div>
      ` : ""}
      ${corrLine}
    </div>
  `;
}

export function renderHardwareProfile(host, hw) {
  if (!hw || typeof hw !== "object") {
    host.innerHTML = `<div class="empty-state-sm">该 Run 未关联 <code>hw_profile.json</code> 硬件标定文件。</div>`;
    return;
  }

  const topo = hw.topology || {};
  const bw = hw.bandwidth || {};
  const gemm = hw.gemm?.dtypes || {};

  const specs = [
    { k: "GPU 型号", v: topo.device_name || "Unknown" },
    { k: "架构 / SMs", v: `${topo.arch || "—"} · ${topo.sm_count || "?"} SMs` },
    { k: "HBM 容量 / 带宽", v: `${topo.hbm_gb ? topo.hbm_gb.toFixed(0) + " GB" : "—"} · ${bw.hbm_peak_achieved_gbps ? (bw.hbm_peak_achieved_gbps / 1000).toFixed(2) + " TB/s" : "—"}` },
    { k: "L2 Cache / 带宽", v: `${topo.l2_cache_mib ? topo.l2_cache_mib.toFixed(0) + " MiB" : "—"} · ${bw.l2_gbps ? (bw.l2_gbps / 1000).toFixed(2) + " TB/s" : "—"}` },
    { k: "互联拓扑", v: `${topo.interconnect || "—"} (×${topo.num_gpus || "?"})` },
    { k: "频率 / 功耗上限", v: `${topo.sm_max_clock_mhz || "?"} MHz · ${topo.power_limit_w || "?"} W` },
  ];

  // Build GEMM TFLOPS vs M curve (BF16 vs FP8)
  const bf16 = (gemm.bf16?.by_m || []).filter((r) => r.m && r.tflops);
  const fp8 = (gemm.fp8_e4m3?.by_m || gemm.fp8?.by_m || []).filter((r) => r.m && r.tflops);

  let curveHtml = "";
  if (bf16.length || fp8.length) {
    const allPts = [...bf16, ...fp8];
    const w = 440;
    const h = 156;
    const pad = { top: 14, right: 16, bottom: 26, left: 46 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const ms = [...new Set(allPts.map((p) => p.m))].sort((a, b) => a - b);
    const minLog = Math.log2(Math.max(1, ms[0]));
    const maxLog = Math.log2(Math.max(2, ms[ms.length - 1]));
    const maxTf = Math.max(...allPts.map((p) => p.tflops), 10) * 1.1;

    const sx = (m) => pad.left + ((Math.log2(Math.max(1, m)) - minLog) / Math.max(1e-6, maxLog - minLog)) * pw;
    const sy = (tf) => pad.top + (1 - tf / maxTf) * ph;

    const pathOf = (arr) => arr.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.m).toFixed(1)},${sy(p.tflops).toFixed(1)}`).join(" ");
    const xLabels = [1, 8, 64, 512, 4096].filter((m) => m >= ms[0] && m <= ms[ms.length - 1]);
    const fmtM = (m) => (m >= 1024 ? `${m / 1024}K` : String(m));

    curveHtml = `
      <div style="margin-top:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;color:var(--text-secondary);margin-bottom:4px;">
          <span>GEMM Roofline TFLOPS vs Batch M (Log₂)</span>
          <span style="display:flex;gap:10px;">
            ${fp8.length ? `<span style="color:var(--accent-amber-text, var(--accent-amber))">● FP8 (${gemm.fp8_e4m3?.peak_tflops?.toFixed(0) || ""} TF)</span>` : ""}
            ${bf16.length ? `<span style="color:var(--accent-cyan-text, var(--accent-cyan))">● BF16 (${gemm.bf16?.peak_tflops?.toFixed(0) || ""} TF)</span>` : ""}
          </span>
        </div>
        <svg class="kiln-svg" style="height:156px" viewBox="0 0 ${w} ${h}">
          <line class="grid-line" x1="${pad.left}" y1="${pad.top}" x2="${pad.left + pw}" y2="${pad.top}" />
          <line class="grid-line" x1="${pad.left}" y1="${pad.top + ph / 2}" x2="${pad.left + pw}" y2="${pad.top + ph / 2}" />
          <line class="grid-line" x1="${pad.left}" y1="${pad.top + ph}" x2="${pad.left + pw}" y2="${pad.top + ph}" />
          <text class="axis-text" x="${pad.left - 6}" y="${pad.top + 4}" text-anchor="end">${maxTf.toFixed(0)}</text>
          <text class="axis-text" x="${pad.left - 6}" y="${pad.top + ph / 2 + 3}" text-anchor="end">${(maxTf / 2).toFixed(0)}</text>
          <text class="axis-text" x="${pad.left - 6}" y="${pad.top + ph + 3}" text-anchor="end">0</text>
          ${xLabels.map((m) => `<text class="axis-text" x="${sx(m).toFixed(1)}" y="${h - 6}" text-anchor="middle">M=${fmtM(m)}</text>`).join("")}
          ${bf16.length ? `<path d="${pathOf(bf16)}" fill="none" stroke="#06b6d4" stroke-width="2" />` : ""}
          ${fp8.length ? `<path d="${pathOf(fp8)}" fill="none" stroke="#f59e0b" stroke-width="2.2" />` : ""}
          ${bf16.map((p) => `<circle cx="${sx(p.m).toFixed(1)}" cy="${sy(p.tflops).toFixed(1)}" r="2.6" fill="#06b6d4" />`).join("")}
          ${fp8.map((p) => `<circle cx="${sx(p.m).toFixed(1)}" cy="${sy(p.tflops).toFixed(1)}" r="2.8" fill="#f59e0b" />`).join("")}
        </svg>
      </div>
    `;
  }

  host.innerHTML = `
    <div class="hw-spec-grid">
      ${specs.map((s) => `<div class="hw-spec-item"><div class="hw-spec-k">${escHtml(s.k)}</div><div class="hw-spec-v mono">${escHtml(s.v)}</div></div>`).join("")}
    </div>
    ${curveHtml}
  `;
}
