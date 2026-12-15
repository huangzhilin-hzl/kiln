// Interactive SVG Lineage & Ensemble DAG renderer with pan/zoom and path highlighting

import { escHtml } from "./charts.js";

function nodeAccent(job) {
  if (!job || job.id === "__baseline__") return { border: "#64748b", fill: "rgba(100,116,139,0.16)", text: "#94a3b8" };
  if (job.status !== "done") return { border: "#f43f5e", fill: "rgba(244,63,94,0.14)", text: "#fda4af" };
  const sp = Number(job.speedup || 1.0);
  if (job.is_ensemble && sp >= 1.12) return { border: "#f59e0b", fill: "rgba(245,158,11,0.18)", text: "#fbbf24" };
  if (sp >= 1.15) return { border: "#f59e0b", fill: "rgba(245,158,11,0.15)", text: "#fbbf24" };
  if (sp >= 1.05) return { border: "#10b981", fill: "rgba(16,185,129,0.15)", text: "#34d399" };
  if (sp >= 1.0) return { border: "#06b6d4", fill: "rgba(6,182,212,0.13)", text: "#22d3ee" };
  return { border: "#64748b", fill: "rgba(100,116,139,0.12)", text: "#94a3b8" };
}

export function renderLineageDag({
  host,
  runId,
  jobs,
  mode = "critical", // "critical" | "all"
  onSelectJob = null,
}) {
  // Abort previous pan/zoom global listeners cleanly on re-render.
  host._kilnAbort?.abort();
  host._kilnAbort = new AbortController();
  const { signal } = host._kilnAbort;

  if (!jobs || !jobs.length) {
    host.innerHTML = `<div class="empty-state">当前 Run 暂无候选谱系数据。</div>`;
    return { fit: () => {}, destroy: () => host._kilnAbort?.abort() };
  }

  const byId = new Map(jobs.map((j) => [j.id, j]));

  // Select nodes based on mode.
  let activeSet = new Set();
  if (mode === "critical" && jobs.length > 36) {
    // Keep top 12 champions, top 10 ensembles, certified leaders, and all their ancestors.
    const done = jobs.filter((j) => j.status === "done" && j.speedup != null);
    const seeds = new Set();
    done.sort((a, b) => b.speedup - a.speedup).slice(0, 12).forEach((j) => seeds.add(j.id));
    done.filter((j) => j.is_ensemble).sort((a, b) => b.speedup - a.speedup).slice(0, 10).forEach((j) => seeds.add(j.id));
    done.filter((j) => j.certified).sort((a, b) => b.speedup - a.speedup).slice(0, 8).forEach((j) => seeds.add(j.id));

    const queue = [...seeds];
    while (queue.length) {
      const id = queue.shift();
      if (activeSet.has(id)) continue;
      activeSet.add(id);
      const j = byId.get(id);
      if (j && j.parent_ids) {
        for (const pid of j.parent_ids) {
          if (byId.has(pid) && !activeSet.has(pid)) queue.push(pid);
        }
      }
    }
    if (activeSet.size < 8) {
      jobs.slice(-24).forEach((j) => activeSet.add(j.id));
    }
  } else {
    jobs.slice(0, 180).forEach((j) => activeSet.add(j.id));
  }

  // Build adjacency & virtual baseline root.
  const nodes = new Map();
  const baselineNode = {
    id: "__baseline__",
    agent: "baseline",
    speedup: 1.0,
    status: "done",
    is_ensemble: false,
    certified: false,
    parent_ids: [],
    note: "Base Model (1.000×)",
  };
  nodes.set("__baseline__", baselineNode);
  activeSet.forEach((id) => {
    const j = byId.get(id);
    if (j) nodes.set(id, j);
  });

  const parentsOf = new Map();
  const childrenOf = new Map();
  nodes.forEach((_, id) => {
    parentsOf.set(id, []);
    childrenOf.set(id, []);
  });

  const edges = [];
  nodes.forEach((job, id) => {
    if (id === "__baseline__") return;
    const validParents = (job.parent_ids || []).filter((pid) => nodes.has(pid) && pid !== id);
    const effectiveParents = validParents.length ? validParents : ["__baseline__"];
    effectiveParents.forEach((pid) => {
      parentsOf.get(id).push(pid);
      childrenOf.get(pid).push(id);
      edges.push({ from: pid, to: id, isMerge: validParents.length > 1 });
    });
  });

  // Compute topological depth (longest path from root, cycle-safe).
  const depth = new Map([["__baseline__", 0]]);
  const visiting = new Set();
  function getDepth(id) {
    if (depth.has(id)) return depth.get(id);
    if (visiting.has(id)) return 1;
    visiting.add(id);
    const ps = parentsOf.get(id) || [];
    let d = 1;
    for (const p of ps) {
      d = Math.max(d, getDepth(p) + 1);
    }
    visiting.delete(id);
    depth.set(id, d);
    return d;
  }
  nodes.forEach((_, id) => getDepth(id));

  // Group into layers & minimize crossings via barycenter ordering.
  const layers = new Map();
  nodes.forEach((_, id) => {
    const d = depth.get(id) || 0;
    if (!layers.has(d)) layers.set(d, []);
    layers.get(d).push(id);
  });
  const sortedDepths = [...layers.keys()].sort((a, b) => a - b);

  const yOrder = new Map([["__baseline__", 0]]);
  sortedDepths.forEach((d) => {
    const ids = layers.get(d);
    if (d > 0) {
      ids.sort((a, b) => {
        const pa = parentsOf.get(a) || [];
        const pb = parentsOf.get(b) || [];
        const avgA = pa.length ? pa.reduce((s, p) => s + (yOrder.get(p) ?? 0), 0) / pa.length : 0;
        const avgB = pb.length ? pb.reduce((s, p) => s + (yOrder.get(p) ?? 0), 0) / pb.length : 0;
        if (Math.abs(avgA - avgB) > 0.01) return avgA - avgB;
        return (Number(nodes.get(b)?.speedup || 0)) - (Number(nodes.get(a)?.speedup || 0));
      });
    }
    ids.forEach((id, idx) => yOrder.set(id, idx));
  });

  // Assign coordinates
  const nodeW = 148;
  const nodeH = 54;
  const colGap = 210;
  const rowGap = 72;
  const pos = new Map();

  let maxCols = sortedDepths.length;
  let maxRows = 1;
  sortedDepths.forEach((d, cIdx) => {
    const ids = layers.get(d);
    maxRows = Math.max(maxRows, ids.length);
    const colH = ids.length * rowGap;
    ids.forEach((id, rIdx) => {
      pos.set(id, {
        x: 44 + cIdx * colGap,
        y: 44 + rIdx * rowGap - colH / 2,
      });
    });
  });

  // Shift all Y into positive coordinates
  const minY = Math.min(...[...pos.values()].map((p) => p.y));
  pos.forEach((p) => { p.y = p.y - minY + 36; });
  const graphW = Math.max(600, 90 + maxCols * colGap);
  const graphH = Math.max(320, Math.max(...[...pos.values()].map((p) => p.y)) + nodeH + 44);

  // Build SVG
  const edgeEls = edges.map((e, i) => {
    const a = pos.get(e.from);
    const b = pos.get(e.to);
    const x1 = a.x + nodeW;
    const y1 = a.y + nodeH / 2;
    const x2 = b.x;
    const y2 = b.y + nodeH / 2;
    const dx = Math.max(40, (x2 - x1) * 0.48);
    const stroke = e.isMerge ? "#f59e0b" : "rgba(148,163,184,0.38)";
    return `<path class="dag-edge" data-from="${escHtml(e.from)}" data-to="${escHtml(e.to)}" d="M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}" stroke="${stroke}" stroke-width="${e.isMerge ? 1.8 : 1.3}" opacity="${e.isMerge ? 0.78 : 0.6}" />`;
  }).join("");

  const nodeEls = [...nodes.entries()].map(([id, job]) => {
    const p = pos.get(id);
    const acc = nodeAccent(job);
    const spText = id === "__baseline__" ? "1.000×" : (job.speedup != null ? `${Number(job.speedup).toFixed(3)}×` : job.status);
    const title = id === "__baseline__" ? "Baseline" : id.slice(0, 13);
    const sub = id === "__baseline__" ? "Reference" : `${job.agent} · ${job.tier}`;
    const flags = `${job.is_ensemble ? "★" : ""}${job.certified ? "✓" : ""}`;
    return `
      <g class="dag-node" data-id="${escHtml(id)}" transform="translate(${p.x},${p.y})">
        <rect width="${nodeW}" height="${nodeH}" rx="9" fill="var(--bg-panel)" stroke="${acc.border}" stroke-width="${job.is_ensemble ? 2 : 1.4}" />
        <rect width="${nodeW}" height="${nodeH}" rx="9" fill="${acc.fill}" />
        <text x="10" y="19" fill="var(--text-primary)" font-family="JetBrains Mono, monospace" font-size="11" font-weight="700">${escHtml(title)}</text>
        <text x="${nodeW - 10}" y="19" text-anchor="end" fill="${acc.text}" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700">${escHtml(spText)}</text>
        <text x="10" y="38" fill="var(--text-secondary)" font-size="10.5">${escHtml(sub.slice(0, 18))}</text>
        ${flags ? `<text x="${nodeW - 10}" y="38" text-anchor="end" fill="#fbbf24" font-size="11">${flags}</text>` : ""}
      </g>
    `;
  }).join("");

  host.innerHTML = `
    <svg class="kiln-svg" id="lineageSvg" xmlns="http://www.w3.org/2000/svg">
      <g id="dagViewport">${edgeEls}${nodeEls}</g>
    </svg>
    <div style="position:absolute;bottom:10px;right:12px;font-size:11px;color:var(--text-muted);background:var(--bg-panel);padding:3px 8px;border-radius:6px;border:1px solid var(--border);pointer-events:none;">
      ${nodes.size - 1} nodes · ${edges.length} edges (${edges.filter((e) => e.isMerge).length} merge links)
    </div>
  `;

  const svg = host.querySelector("#lineageSvg");
  const vp = host.querySelector("#dagViewport");

  // Pan & Zoom state
  let scale = 1;
  let tx = 0;
  let ty = 0;
  const applyTransform = () => {
    vp.setAttribute("transform", `translate(${tx.toFixed(1)},${ty.toFixed(1)}) scale(${scale.toFixed(3)})`);
  };
  const fit = () => {
    const cw = host.clientWidth || 720;
    const ch = host.clientHeight || 400;
    scale = Math.min(1.1, Math.max(0.25, Math.min((cw - 24) / graphW, (ch - 24) / graphH)));
    tx = (cw - graphW * scale) / 2;
    ty = (ch - graphH * scale) / 2;
    applyTransform();
  };
  fit();

  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  svg.addEventListener("mousedown", (ev) => {
    if (ev.target.closest(".dag-node")) return;
    dragging = true;
    lastX = ev.clientX;
    lastY = ev.clientY;
  });
  window.addEventListener("mousemove", (ev) => {
    if (!dragging) return;
    tx += ev.clientX - lastX;
    ty += ev.clientY - lastY;
    lastX = ev.clientX;
    lastY = ev.clientY;
    applyTransform();
  }, { signal });
  window.addEventListener("mouseup", () => { dragging = false; }, { signal });
  svg.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const factor = ev.deltaY < 0 ? 1.12 : 0.89;
    const rect = svg.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    const newScale = Math.min(2.4, Math.max(0.2, scale * factor));
    tx = mx - (mx - tx) * (newScale / scale);
    ty = my - (my - ty) * (newScale / scale);
    scale = newScale;
    applyTransform();
  }, { passive: false });

  // Highlight ancestor + descendant subgraph on hover
  function collectSubgraph(rootId) {
    const set = new Set([rootId]);
    const qUp = [rootId];
    while (qUp.length) {
      const cur = qUp.shift();
      for (const p of (parentsOf.get(cur) || [])) {
        if (!set.has(p)) { set.add(p); qUp.push(p); }
      }
    }
    const qDn = [rootId];
    while (qDn.length) {
      const cur = qDn.shift();
      for (const c of (childrenOf.get(cur) || [])) {
        if (!set.has(c)) { set.add(c); qDn.push(c); }
      }
    }
    return set;
  }

  const allNodeEls = [...svg.querySelectorAll(".dag-node")];
  const allEdgeEls = [...svg.querySelectorAll(".dag-edge")];

  allNodeEls.forEach((el) => {
    const id = el.getAttribute("data-id");
    el.addEventListener("mouseenter", () => {
      const sub = collectSubgraph(id);
      allNodeEls.forEach((n) => n.classList.toggle("dimmed", !sub.has(n.getAttribute("data-id"))));
      allEdgeEls.forEach((e) => {
        const hit = sub.has(e.getAttribute("data-from")) && sub.has(e.getAttribute("data-to"));
        e.classList.toggle("dimmed", !hit);
        e.classList.toggle("highlighted", hit);
      });
    });
    el.addEventListener("mouseleave", () => {
      allNodeEls.forEach((n) => n.classList.remove("dimmed"));
      allEdgeEls.forEach((e) => { e.classList.remove("dimmed"); e.classList.remove("highlighted"); });
    });
    el.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (id !== "__baseline__") onSelectJob?.(runId, id);
    });
  });

  return { fit, destroy: () => host._kilnAbort?.abort() };
}
