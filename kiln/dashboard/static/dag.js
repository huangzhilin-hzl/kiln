// Interactive SVG Lineage & Ensemble DAG renderer with Champion Focus, Semantic Zoom, Ghost Parents & Scroll Guard

import { escHtml } from "./charts.js";

function recoveryLabel(job, outsideView) {
  const fromLog = job.recovery_type === "log_summary";
  const source = fromLog ? "日志摘要" : "任务文件";
  const upstream = job.parent_ids_known === false ? "上游未知" : `父节点 ${job.parent_ids?.length || 0} 个`;
  const status = { invalidated: "已失效", incorrect: "结果错误", crashed: "已崩溃", cancelled: "已取消" };
  // A historical speedup can still be present after invalidation.
  const value = job.status === "done" && job.speedup != null
    ? `${job.speedup_rounded ? "≈" : ""}${Number(job.speedup).toFixed(3)}×`
    : (status[job.status] || "无成绩");
  let sub = `${job.agent} · ${fromLog ? "日志摘要" : "已恢复"}`;
  if (job.parent_ids_known === false) sub = `${source} · 上游未知`;
  if (outsideView) sub = `视角外 · ${source}`;
  const tooltip = `${job.id} · ${job.agent} · 从${source}恢复 · ${upstream} · ${value} (${job.status}) · 仅用于谱系`;
  return { value, sub, tooltip };
}

function nodeAccent(job) {
  if (!job || job.id === "__baseline__") {
    return { border: "var(--text-muted)", fill: "rgba(100,116,139,0.14)", text: "var(--text-secondary)" };
  }
  if (job._ghost) {
    return { border: "var(--border-strong)", fill: "rgba(148,163,184,0.08)", text: "var(--text-muted)", dashed: true };
  }
  if (job._folded) {
    return { border: "var(--accent-cyan)", fill: "var(--accent-cyan-soft)", text: "var(--accent-cyan)", dashed: true };
  }
  if (job.status !== "done") {
    return { border: "var(--accent-rose)", fill: "var(--accent-rose-soft)", text: "var(--accent-rose)" };
  }
  const sp = Number(job.speedup || 1.0);
  if (job.is_ensemble && sp >= 1.12) {
    return { border: "var(--accent-amber)", fill: "var(--accent-amber-soft)", text: "var(--accent-amber-text, var(--accent-amber))" };
  }
  if (sp >= 1.15) {
    return { border: "var(--accent-amber)", fill: "var(--accent-amber-soft)", text: "var(--accent-amber-text, var(--accent-amber))" };
  }
  if (sp >= 1.05) {
    return { border: "var(--accent-emerald)", fill: "var(--accent-emerald-soft)", text: "var(--accent-emerald-text, var(--accent-emerald))" };
  }
  if (sp >= 1.0) {
    return { border: "var(--accent-cyan)", fill: "var(--accent-cyan-soft)", text: "var(--accent-cyan-text, var(--accent-cyan))" };
  }
  return { border: "var(--text-muted)", fill: "rgba(100,116,139,0.12)", text: "var(--text-secondary)" };
}

export function renderLineageDag({
  host,
  runId,
  jobs,
  lineageJobs = [],
  mode = "champion", // "champion" | "critical" | "all"
  expandedNodes = new Set(), // node IDs whose folded ensemble parents were expanded
  initialTransform = null, // { scale, tx, ty } | null
  selectedJobId = null,
  focusJobId = null,
  onSelectJob = null,
  onToggleExpand = null,
}) {
  host._kilnAbort?.abort();
  host._kilnAbort = new AbortController();
  const { signal } = host._kilnAbort;

  if (!jobs || !jobs.length) {
    host.innerHTML = `<div class="empty-state">当前 Run 暂无候选谱系数据。</div>`;
    return {
      fit: () => {},
      focusJob: () => false,
      zoomIn: () => {},
      zoomOut: () => {},
      getTransform: () => null,
      destroy: () => host._kilnAbort?.abort(),
    };
  }

  const byId = new Map(jobs.map((j) => [j.id, j]));
  const totalJobs = jobs.length;
  // Only traversal uses the expanded index. Rankings and the recent-job cap use jobs.
  const recoveredIds = new Set();
  for (const j of lineageJobs) {
    if (byId.has(j.id)) continue;
    byId.set(j.id, j);
    recoveredIds.add(j.id);
  }
  const focusIds = [];
  if (focusJobId && byId.has(focusJobId)) {
    focusIds.push(focusJobId);
    // Widely reused parents can have dozens of children. Keep focused views compact.
    for (const j of byId.values()) {
      if (j.parent_ids?.includes(focusJobId)) focusIds.push(j.id);
      if (mode !== "all" && focusIds.length === 5) break;
    }
  }

  // Determine active real job IDs based on mode.
  const activeSet = new Set();
  const foldedParentsByNode = new Map(); // childId -> hidden parentIds[]
  let truncatedAll = false;

  if (mode === "champion") {
    const done = jobs.filter((j) => j.status === "done" && j.speedup != null).sort((a, b) => b.speedup - a.speedup);
    const roots = [...focusIds];
    if (selectedJobId && byId.has(selectedJobId) && !roots.includes(selectedJobId)) roots.push(selectedJobId);
    done.slice(0, 3).forEach((j) => {
      if (!roots.includes(j.id)) roots.push(j.id);
    });
    if (!roots.length) jobs.slice(-5).forEach((j) => roots.push(j.id));

    // BFS up to 3 hops, collapsing ensembles with > 4 parents unless explicitly expanded.
    const queue = roots.map((id) => ({ id, hop: 0 }));
    while (queue.length) {
      const { id, hop } = queue.shift();
      if (activeSet.has(id)) continue;
      activeSet.add(id);
      if (hop >= 3) continue;
      const j = byId.get(id);
      const pids = (j?.parent_ids || []).filter((p) => p !== id);
      if (!pids.length) continue;
      const expanded = expandedNodes.has(id);
      const keepCount = expanded ? pids.length : 4;
      const kept = pids.slice(0, keepCount);
      // The focus is already a root. Keep its link visible even beyond the first four.
      const hidden = pids.slice(keepCount).filter((pid) => pid !== focusJobId);
      if (hidden.length) foldedParentsByNode.set(id, hidden);
      kept.forEach((pid) => {
        if (byId.has(pid) && !activeSet.has(pid)) queue.push({ id: pid, hop: hop + 1 });
      });
    }
  } else if (mode === "critical" && jobs.length > 36) {
    const done = jobs.filter((j) => j.status === "done" && j.speedup != null);
    const seeds = new Set(focusIds);
    if (selectedJobId && byId.has(selectedJobId)) seeds.add(selectedJobId);
    done.sort((a, b) => b.speedup - a.speedup).slice(0, 10).forEach((j) => seeds.add(j.id));
    done.filter((j) => j.is_ensemble).sort((a, b) => b.speedup - a.speedup).slice(0, 8).forEach((j) => seeds.add(j.id));
    done.filter((j) => j.certified).sort((a, b) => b.speedup - a.speedup).slice(0, 6).forEach((j) => seeds.add(j.id));

    const queue = [...seeds];
    while (queue.length) {
      const id = queue.shift();
      if (activeSet.has(id)) continue;
      activeSet.add(id);
      const j = byId.get(id);
      for (const pid of (j?.parent_ids || [])) {
        if (byId.has(pid) && !activeSet.has(pid)) queue.push(pid);
      }
    }
    if (jobs.filter((j) => activeSet.has(j.id)).length < 8) jobs.slice(-24).forEach((j) => activeSet.add(j.id));
  } else {
    const cap = 180;
    truncatedAll = jobs.length > cap;
    jobs.slice(-cap).forEach((j) => activeSet.add(j.id));
    // A recovered branch may only be referenced by jobs older than the recent slice.
    if (truncatedAll && recoveredIds.size) {
      for (const job of jobs.slice(0, -cap)) {
        if (job.parent_ids?.some(pid => recoveredIds.has(pid))) activeSet.add(job.id);
      }
    }
    focusIds.forEach((id) => activeSet.add(id));
  }

  // The recent slice and critical fallback can introduce additional parent chains.
  // Set iteration visits newly added IDs and terminates even on cyclic references.
  if (mode !== "champion" && recoveredIds.size) {
    for (const id of activeSet) {
      for (const pid of byId.get(id).parent_ids || []) {
        if (recoveredIds.has(pid)) activeSet.add(pid);
      }
    }
  }

  // Build nodes map with honest root / ghost / folded-parent semantics (NEVER falsely connect to Baseline).
  const nodes = new Map();
  let needsBaseline = false;
  activeSet.forEach((id) => {
    const j = byId.get(id);
    if (j) nodes.set(id, j);
  });

  const parentsOf = new Map();
  const childrenOf = new Map();
  const ensureAdj = (id) => {
    if (!parentsOf.has(id)) parentsOf.set(id, []);
    if (!childrenOf.has(id)) childrenOf.set(id, []);
  };
  nodes.forEach((_, id) => ensureAdj(id));

  const edges = [];
  const realIds = [...nodes.keys()];

  realIds.forEach((id) => {
    const job = nodes.get(id);
    const rawParents = (job.parent_ids || []).filter((pid) => pid && pid !== id);
    const folded = foldedParentsByNode.get(id) || [];
    const foldedSet = new Set(folded);

    if (!rawParents.length) {
      if (job.parent_ids_known === false) return;
      // Genuine root candidate with no declared parents -> connect to Baseline.
      needsBaseline = true;
      ensureAdj("__baseline__");
      parentsOf.get(id).push("__baseline__");
      childrenOf.get("__baseline__").push(id);
      edges.push({ from: "__baseline__", to: id, isMerge: false, ghost: false });
      return;
    }

    const visibleParents = rawParents.filter((pid) => !foldedSet.has(pid));
    const isMerge = rawParents.length > 1;

    visibleParents.forEach((pid) => {
      if (nodes.has(pid)) {
        parentsOf.get(id).push(pid);
        childrenOf.get(pid).push(id);
        edges.push({ from: pid, to: id, isMerge, ghost: false });
      } else {
        // Parent declared but missing/truncated from current view -> honest dashed ghost node!
        const ghostId = `__ghost_${pid}`;
        if (!nodes.has(ghostId)) {
          nodes.set(ghostId, {
            id: ghostId,
            _ghost: true,
            _refId: pid,
            agent: byId.has(pid) ? "未在当前视角" : "未归档父节点",
            tier: "",
            speedup: byId.get(pid)?.speedup ?? null,
            status: "ghost",
            parent_ids: [],
          });
          ensureAdj(ghostId);
        }
        parentsOf.get(id).push(ghostId);
        childrenOf.get(ghostId).push(id);
        edges.push({ from: ghostId, to: id, isMerge, ghost: true });
      }
    });

    if (folded.length) {
      const foldId = `__fold_${id}`;
      nodes.set(foldId, {
        id: foldId,
        _folded: true,
        _targetChild: id,
        _count: folded.length,
        agent: "点击展开合流父节点",
        tier: "",
        speedup: null,
        status: "folded",
        parent_ids: [],
      });
      ensureAdj(foldId);
      parentsOf.get(id).push(foldId);
      childrenOf.get(foldId).push(id);
      edges.push({ from: foldId, to: id, isMerge: true, ghost: true });
    }
  });

  if (needsBaseline) {
    nodes.set("__baseline__", {
      id: "__baseline__",
      agent: "Reference",
      speedup: 1.0,
      status: "done",
      is_ensemble: false,
      certified: false,
      parent_ids: [],
    });
  }

  // Compute topological depth (longest path from roots, cycle-safe).
  const depth = new Map();
  const visiting = new Set();
  function getDepth(id) {
    if (depth.has(id)) return depth.get(id);
    if (visiting.has(id)) return 1;
    visiting.add(id);
    const ps = parentsOf.get(id) || [];
    let d = 0;
    for (const p of ps) {
      d = Math.max(d, getDepth(p) + 1);
    }
    visiting.delete(id);
    depth.set(id, d);
    return d;
  }
  nodes.forEach((_, id) => getDepth(id));

  // A parent used in an ensemble can sit many columns away from every child.
  // On explicit navigation only, place it just before its nearest child.
  const focusChild = [...(childrenOf.get(focusJobId) || [])].sort((a, b) => depth.get(a) - depth.get(b))[0];
  if (focusChild) depth.set(focusJobId, Math.max(depth.get(focusJobId), depth.get(focusChild) - 1));

  // Group into layers & minimize crossings via barycenter ordering.
  const layers = new Map();
  nodes.forEach((_, id) => {
    const d = depth.get(id) || 0;
    if (!layers.has(d)) layers.set(d, []);
    layers.get(d).push(id);
  });
  const sortedDepths = [...layers.keys()].sort((a, b) => a - b);

  const yOrder = new Map();
  sortedDepths.forEach((d) => {
    const ids = layers.get(d);
    if (d > 0) {
      ids.sort((a, b) => {
        const pa = parentsOf.get(a) || [];
        const pb = parentsOf.get(b) || [];
        const avgA = pa.length ? pa.reduce((s, p) => s + (yOrder.get(p) ?? 0), 0) / pa.length : 0;
        const avgB = pb.length ? pb.reduce((s, p) => s + (yOrder.get(p) ?? 0), 0) / pb.length : 0;
        if (Math.abs(avgA - avgB) > 0.01) return avgA - avgB;
        return Number(nodes.get(b)?.speedup || 0) - Number(nodes.get(a)?.speedup || 0);
      });
    }
    if (focusChild) {
      const anchor = ids.findIndex((id) => id === focusJobId || id === focusChild);
      if (anchor >= 0) {
        const [id] = ids.splice(anchor, 1);
        ids.splice(Math.ceil(ids.length / 2), 0, id);
      }
    }
    ids.forEach((id, idx) => yOrder.set(id, idx));
  });

  // Assign coordinates
  const nodeW = recoveredIds.size ? 168 : 156;
  const nodeH = 56;
  const colGap = 218;
  const rowGap = 72;
  const pos = new Map();

  sortedDepths.forEach((d, cIdx) => {
    const ids = layers.get(d);
    const colH = ids.length * rowGap;
    ids.forEach((id, rIdx) => {
      pos.set(id, {
        x: 40 + cIdx * colGap,
        y: 40 + rIdx * rowGap - colH / 2,
      });
    });
  });

  const minY = Math.min(...[...pos.values()].map((p) => p.y));
  pos.forEach((p) => { p.y = p.y - minY + 34; });
  const graphW = Math.max(580, 90 + sortedDepths.length * colGap);
  const graphH = Math.max(300, Math.max(...[...pos.values()].map((p) => p.y)) + nodeH + 40);

  // Build SVG elements
  const edgeEls = edges.map((e) => {
    const a = pos.get(e.from);
    const b = pos.get(e.to);
    const x1 = a.x + nodeW;
    const y1 = a.y + nodeH / 2;
    const x2 = b.x;
    const y2 = b.y + nodeH / 2;
    const dx = Math.max(40, (x2 - x1) * 0.48);
    const stroke = e.ghost ? "var(--text-muted)" : (e.isMerge ? "var(--accent-amber)" : "var(--border-strong)");
    const dash = e.ghost ? `stroke-dasharray="4 4"` : "";
    return `<path class="dag-edge ${e.isMerge ? "is-merge" : ""}" data-from="${escHtml(e.from)}" data-to="${escHtml(e.to)}" d="M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}" stroke="${stroke}" ${dash} stroke-width="${e.isMerge ? 1.7 : 1.3}" opacity="${e.ghost ? 0.55 : (e.isMerge ? 0.72 : 0.65)}" />`;
  }).join("");

  const nodeEls = [...nodes.entries()].map(([id, job]) => {
    const p = pos.get(id);
    const acc = nodeAccent(job);
    const isSel = selectedJobId && id === selectedJobId;
    const refId = job._ghost ? job._refId : id;
    const recovered = recoveredIds.has(refId) ? recoveryLabel(byId.get(refId), job._ghost) : null;
    const title = id === "__baseline__"
      ? "Baseline"
      : (job._ghost ? job._refId.slice(0, 13) : (job._folded ? `+${job._count} parents` : id.slice(0, 13)));
    const spText = recovered?.value ?? (job._folded ? "展开" : (job.speedup != null ? `${Number(job.speedup).toFixed(3)}×` : (job._ghost ? "missing" : job.status)));
    const sub = recovered?.sub ?? (id === "__baseline__" || job._ghost || job._folded ? job.agent : `${job.agent} · ${job.tier}`);
    const flags = `${job.is_ensemble ? "★" : ""}${job.certified && (!recovered || job.status === "done") ? "✓" : ""}`;
    const dashAttr = acc.dashed ? `stroke-dasharray="4 3"` : "";
    const strokeW = isSel ? 2.6 : (job.is_ensemble ? 2 : 1.4);
    const strokeCol = isSel ? "var(--accent-cyan)" : acc.border;
    return `
      <g class="dag-node ${isSel ? "selected" : ""}${recovered ? " recovered" : ""}" data-id="${escHtml(id)}" transform="translate(${p.x},${p.y})">
        <rect width="${nodeW}" height="${nodeH}" rx="9" fill="var(--bg-panel)" stroke="${strokeCol}" stroke-width="${strokeW}" ${dashAttr} />
        <rect width="${nodeW}" height="${nodeH}" rx="9" fill="${acc.fill}" />
        ${recovered ? `<title>${escHtml(recovered.tooltip)}</title>
          <rect x="3" y="7" width="3" height="${nodeH - 14}" rx="1.5" fill="var(--accent-violet-text)" />` : ""}
        <text class="dag-lbl-id" x="10" y="21" fill="var(--text-primary)" font-family="JetBrains Mono, monospace" font-size="11" font-weight="700">${escHtml(title)}</text>
        <text class="dag-lbl-sp" x="${nodeW - 10}" y="21" text-anchor="end" fill="${acc.text}" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700">${escHtml(spText)}</text>
        <text class="dag-lbl-sub" x="10" y="40" fill="var(--text-secondary)" font-size="10.5">${escHtml(sub.slice(0, 19))}</text>
        ${flags ? `<text class="dag-lbl-flag" x="${nodeW - 10}" y="40" text-anchor="end" fill="var(--accent-amber-text, var(--accent-amber))" font-size="11">${flags}</text>` : ""}
      </g>
    `;
  }).join("");

  const recoveredDisplayed = realIds.filter((id) => recoveredIds.has(id)).length;
  const realDisplayed = realIds.length - recoveredDisplayed;
  const shownNote = recoveredDisplayed
    ? `快照 ${realDisplayed} / ${totalJobs} · 恢复 ${recoveredDisplayed} 个父节点 · ${edges.length} 条连线`
    : truncatedAll
      ? `已展示最近 ${realDisplayed} / ${totalJobs} 个候选`
      : `${realDisplayed} / ${totalJobs} jobs · ${edges.length} edges (${edges.filter((e) => e.isMerge).length} merge)`;

  host.innerHTML = `
    <svg class="kiln-svg" id="lineageSvg" xmlns="http://www.w3.org/2000/svg">
      <g id="dagViewport" data-lod="detail">${edgeEls}${nodeEls}</g>
    </svg>
    <div class="dag-hud-left" id="dagWheelHint">拖拽平移 · Ctrl/⌘+滚轮或点击画布激活缩放</div>
    <div class="dag-hud-right">${escHtml(shownNote)}</div>
  `;

  const svg = host.querySelector("#lineageSvg");
  const vp = host.querySelector("#dagViewport");
  const wheelHint = host.querySelector("#dagWheelHint");

  let scale = 1;
  let tx = 0;
  let ty = 0;
  let wheelArmed = false;

  const updateLod = () => {
    const lod = scale < 0.48 ? "macro" : (scale < 0.78 ? "mid" : "detail");
    vp.setAttribute("data-lod", lod);
  };
  const applyTransform = () => {
    vp.setAttribute("transform", `translate(${tx.toFixed(1)},${ty.toFixed(1)}) scale(${scale.toFixed(3)})`);
    updateLod();
  };
  const fit = () => {
    const cw = host.clientWidth || 720;
    const ch = host.clientHeight || 420;
    scale = Math.min(1.15, Math.max(0.28, Math.min((cw - 32) / graphW, (ch - 32) / graphH)));
    tx = (cw - graphW * scale) / 2;
    ty = (ch - graphH * scale) / 2;
    applyTransform();
  };
  const focusJob = (id) => {
    const point = pos.get(id);
    if (!point) return false;
    scale = Math.max(1.1, scale);
    tx = (host.clientWidth || 720) / 2 - (point.x + nodeW / 2) * scale;
    ty = (host.clientHeight || 420) / 2 - (point.y + nodeH / 2) * scale;
    applyTransform();
    return true;
  };

  if (initialTransform && Number.isFinite(initialTransform.scale)) {
    scale = initialTransform.scale;
    tx = initialTransform.tx;
    ty = initialTransform.ty;
    applyTransform();
  } else {
    fit();
  }

  const zoomAtCenter = (factor) => {
    const cw = host.clientWidth || 720;
    const ch = host.clientHeight || 420;
    const mx = cw / 2;
    const my = ch / 2;
    const newScale = Math.min(2.4, Math.max(0.22, scale * factor));
    tx = mx - (mx - tx) * (newScale / scale);
    ty = my - (my - ty) * (newScale / scale);
    scale = newScale;
    applyTransform();
  };

  // Drag pan + scroll-guard activation
  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  svg.addEventListener("mousedown", (ev) => {
    wheelArmed = true;
    if (wheelHint) wheelHint.textContent = "滚轮缩放已激活（移出画布自动释放页面滚动）";
    if (ev.target.closest(".dag-node")) return;
    dragging = true;
    lastX = ev.clientX;
    lastY = ev.clientY;
  });
  host.addEventListener("mouseleave", () => {
    wheelArmed = false;
    if (wheelHint) wheelHint.textContent = "拖拽平移 · Ctrl/⌘+滚轮或点击画布激活缩放";
  }, { signal });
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
    if (!wheelArmed && !ev.ctrlKey && !ev.metaKey) return; // Never hijack normal page scroll!
    ev.preventDefault();
    const factor = ev.deltaY < 0 ? 1.14 : 0.88;
    const rect = svg.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    const newScale = Math.min(2.4, Math.max(0.22, scale * factor));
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
    const job = nodes.get(id);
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
      if (job?._folded) {
        onToggleExpand?.(job._targetChild);
      } else if (job?._ghost) {
        if (byId.has(job._refId)) onSelectJob?.(runId, job._refId);
      } else if (id !== "__baseline__") {
        onSelectJob?.(runId, id);
      }
    });
  });

  return {
    fit,
    focusJob,
    zoomIn: () => zoomAtCenter(1.22),
    zoomOut: () => zoomAtCenter(0.82),
    getTransform: () => ({ scale, tx, ty }),
    destroy: () => host._kilnAbort?.abort(),
  };
}
