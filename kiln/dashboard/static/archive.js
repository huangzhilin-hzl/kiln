// MAP-Elites archive, one result per tag and measured batch bucket.
import { escHtml, fmtMetric } from "./charts.js";
import { jobCaption, jobLabel } from "./job-labels.js";

const PRIORITY_TAGS = [
  "moe", "mla", "kda", "humming", "fp8", "mxfp4", "pdl", "splitkv",
  "nextn", "dspark", "all_gather", "reduce_scatter", "all_to_all", "nvls",
  "attention", "lm_head", "verify", "decode", "prefill", "cuda", "triton",
  "autotune", "swapab", "fused", "overlap", "comm", "multistream",
];

const BUCKET_NAMES = {
  decode_small: "Decode Small",
  decode_mid: "Decode Mid",
  decode_verify_65_128: "Decode Verify",
  prefill_large: "Prefill Large",
};

const score = (value) => fmtMetric("speedup", value);

function result(job, value, count) {
  if (!job?.id || value == null || !Number.isFinite(Number(value))) return null;
  const { id, title, subject, base_version, experiment_type, agent } = job;
  return { id, title, subject, base_version, experiment_type, agent, value: Number(value), count };
}

function bucketResult(key, row, pool) {
  // An explicit null in the full-pool matrix means no measurements. Only
  // older snapshots without the entry need the submodule top-k fallback.
  if (row?.regimes && Object.hasOwn(row.regimes, key)) {
    const entry = row.regimes[key];
    return result(entry, entry?.speedup, entry?.measured_jobs);
  }
  const measured = pool.filter(job => job.bucket_speedups?.[key] != null);
  const best = measured.reduce((prev, job) =>
    !prev || Number(job.bucket_speedups[key]) > Number(prev.bucket_speedups[key]) ? job : prev, null);
  return result(best, best?.bucket_speedups[key], measured.length);
}

function buildMatrix(archive) {
  const matrix = archive?.tag_regime_matrix;
  const pools = archive?.submodules || {};
  const overall = archive?.overall?.[0];
  const keys = new Set(Object.keys(archive?.regimes || {}));
  // A snapshot may include measured custom buckets only in the tag matrix.
  for (const row of Object.values(matrix || {})) {
    for (const [key, entry] of Object.entries(row.regimes || {})) {
      if (entry?.speedup != null) keys.add(key);
    }
  }
  const columns = [
    { label: "综合", range: "Overall", best: result(overall, overall?.speedup) },
    ...Array.from(keys, key => {
      const regime = archive.regimes?.[key] || {};
      const top = regime.top?.[0];
      const range = regime.label && regime.label !== key ? regime.label : "";
      return {
        key,
        label: BUCKET_NAMES[key] || key,
        range: range.replace("<=", " ≤ ").replace(">", " > ").replace("=", " = ").replace("..", "–"),
        best: result(top, top?.bucket_speedups?.[key]),
      };
    }),
  ];
  const rows = Object.keys(matrix ?? pools).map(tag => {
    const row = matrix?.[tag];
    const pool = pools[tag] || [];
    const top = row ? row.overall : pool[0];
    const count = row?.eligible_jobs ?? pool.length;
    const cells = columns.map(col => col.key
      ? bucketResult(col.key, row, pool)
      : result(top, top?.speedup, count));
    // Group by the API values before rounding to three decimals for display.
    const key = cells.some(Boolean) ? JSON.stringify(cells.map(c => c && [c.id, c.value])) : null;
    return { tag, count, cells, key };
  });
  const priority = (tag) => {
    const index = PRIORITY_TAGS.indexOf(tag);
    return index < 0 ? PRIORITY_TAGS.length : index;
  };
  rows.sort((a, b) => priority(a.tag) - priority(b.tag) || (b.cells[0]?.value ?? 0) - (a.cells[0]?.value ?? 0));

  // Keep scales and column summaries stable while searching or expanding groups.
  columns.forEach((col, index) => {
    col.index = index;
    const samples = rows.map(row => row.cells[index]).filter(Boolean);
    col.values = samples.map(c => c.value);
    col.best ??= samples.reduce((best, c) => !best || c.value > best.value ? c : best, null);
    col.min = Math.min(1, ...col.values);
    col.max = Math.max(1, ...col.values);
  });
  return {
    columns, rows,
    min: Math.min(...columns.map(c => c.min)),
    max: Math.max(...columns.map(c => c.max)),
  };
}

function groupRows(rows, merge) {
  if (!merge) return rows.map(row => [row]);
  const groups = new Map();
  for (const row of rows) {
    const key = row.key ?? row;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  return [...groups.values()];
}

function distribution(values, { min, max }) {
  if (values.length < 2 || min === max) return "";
  const bins = Array(24).fill(0);
  // Anchor a bin edge at 1× so slowdowns and gains never share a bar.
  const step = (max - min) / (bins.length - 1);
  const baseline = Math.ceil((1 - min) / step);
  for (const v of values) {
    const index = baseline + Math.floor((v - 1) / step);
    bins[Math.min(bins.length - 1, Math.max(0, index))]++;
  }
  const peak = Math.max(...bins);
  const label = `标签最高加速比分布，${score(min)} 至 ${score(max)}，共 ${values.length} 个标签`;
  return `<svg class="hm-distribution" role="img" aria-label="${label}" viewBox="0 0 96 30" preserveAspectRatio="none">
    <title>${label}</title>
    ${bins.map((n, i) => {
      const h = n ? Math.max(2, 30 * n / peak) : 1;
      const lo = 1 + (i - baseline) * step;
      return `<rect x="${i * 4}" y="${30 - h}" width="3" height="${h}" rx="1" class="${!n ? "zero" : i < baseline ? "loss" : "gain"}">
        <title>${score(lo)} – ${score(lo + step)} · ${n} 个标签</title></rect>`;
    }).join("")}
  </svg>`;
}

function columnHeader(col, matrix, jobs) {
  const best = col.best;
  const winner = best && (jobs.get(best.id) || best);
  const title = col.key ? `${col.key} ${col.range}` : "Overall";
  return `<th scope="col" title="${escHtml(title)}"><div class="hm-column">
    <div class="hm-heading">${escHtml(col.label)} <span>${escHtml(col.range)}</span></div>
    ${best ? `<div class="hm-peak">
      <button class="hm-peak-value" data-open-job="${escHtml(best.id)}" title="${escHtml(jobCaption(winner))} · ${escHtml(best.agent)}">
        ${score(best.value)}
        <span class="hm-job">
          ${winner.base_version ? `<span class="job-version">${escHtml(winner.base_version)}</span>` : ""}
          <span class="job-name">${escHtml(jobLabel(winner))}</span>
          <svg aria-hidden="true" width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M4 12 12 4M4 4h8v8"/></svg>
        </span>
        <small class="hm-job-meta mono">${escHtml([winner.title && best.id, best.agent].filter(Boolean).join(" · "))}</small>
      </button>
      ${distribution(col.values, matrix)}
    </div>` : '<div class="hm-missing">未采样</div>'}
  </div></th>`;
}

function valueCell(col, scale, group, jobs) {
  const cell = group[0].cells[col.index];
  if (!cell) return '<td class="hm-missing" title="未采样">—</td>';
  const delta = cell.value - 1;
  const intensity = Math.abs(delta) / Math.max(0.01, 1 - scale.min, scale.max - 1);
  const tone = Math.abs(delta) < 0.002 ? "flat" : delta < 0 ? "loss" : "gain";
  const detail = group.length > 1 ? `${group.length} 个标签` : `${group[0].tag} · ${cell.count ?? "—"} 个候选`;
  const title = `${jobCaption(jobs.get(cell.id) || cell)} · ${cell.agent || ""} · ${detail} · ${col.label} ${score(cell.value)}`;
  return `<td><button class="hm-cell ${tone}" data-open-job="${escHtml(cell.id)}"
    style="--strength:${intensity.toFixed(3)}" title="${escHtml(title)}" aria-label="${escHtml(title)}">
    <span class="hm-bar" aria-hidden="true"></span>${score(cell.value)}
  </button></td>`;
}

function rowLabel(group, index, expanded) {
  const { tag, count } = group[0];
  if (group.length === 1) {
    return `<div class="hm-label"><span class="mono" title="${escHtml(tag)}">${escHtml(tag)}</span>
      <span class="hm-count">${escHtml(count)} 个候选</span></div>`;
  }
  const preview = group.slice(0, 3).map(r => r.tag);
  return `<button class="hm-label" data-group="${index}" aria-expanded="${expanded}">
    <svg aria-hidden="true" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="m6 3 5 5-5 5"/></svg>
    <span class="mono hm-preview" title="${escHtml(preview.join(" · "))}">${preview.map(t => `<span>${escHtml(t)}</span>`).join("")}</span>
    <span class="hm-count">${group.length} 个标签</span>
  </button>`;
}

export function createArchiveMatrix(host, openJob) {
  const search = document.getElementById("archiveTagSearch");
  const scales = document.querySelectorAll("#hmScaleToggle button");
  const status = document.getElementById("hmStatus");
  const expanded = new Set();
  let matrix, archive, runId, tier, groups, jobs;
  let merge = true, showEmpty = false, globalScale = false;

  function draw() {
    if (!matrix) return;
    const query = search.value.trim().toLowerCase();
    const rows = matrix.rows.filter(row => row.tag.toLowerCase().includes(query));
    groups = groupRows(rows, merge);
    const empty = matrix.columns.filter(col => col.key && !col.best);
    const columns = matrix.columns.filter(col => !col.key || col.best || showEmpty);
    const emptyNames = empty.map(col => `${col.label} ${col.range}`).join("、");
    const rowHtml = (group, i, child = false) => `<tr${child ? ' class="hm-child"' : ""}>
      <th scope="row">${rowLabel(group, i, expanded.has(group[0].key))}</th>
      ${columns.map(col => valueCell(col, globalScale ? matrix : col, group, jobs)).join("")}
    </tr>`;
    const message = !archive ? "该 Tier 暂无归档数据" : query ? "没有匹配的标签" : "该 Tier 暂无子模块标签";
    host.innerHTML = `
      <table class="heatmap-table" aria-label="各标签下的候选最高加速比" style="--metrics:${columns.length}">
        <thead><tr>
          <th scope="col" class="hm-corner">
            <div class="hm-heading">子模块标签 <span>${rows.length}</span></div>
            <label title="把各列最优任务和加速比都相同的标签合并为一组">
              <input type="checkbox" role="switch" data-toggle="merge" ${merge ? "checked" : ""}>合并相同结果
            </label>
            ${empty.length ? `<label title="${escHtml(emptyNames)}">
              <input type="checkbox" role="switch" data-toggle="empty" ${showEmpty ? "checked" : ""}>显示 ${empty.length} 个空分桶
            </label>` : ""}
          </th>
          ${columns.map(col => columnHeader(col, matrix, jobs)).join("")}
        </tr></thead>
        <tbody>${groups.length ? groups.map((group, i) => {
          const children = group.length > 1 && expanded.has(group[0].key)
            ? group.map(row => rowHtml([row], i, true)).join("") : "";
          return rowHtml(group, i) + children;
        }).join("") : `<tr><td colspan="${columns.length + 1}" class="empty-state-sm">${message}</td></tr>`}</tbody>
      </table>`;
    const counts = `${rows.length} 个标签${merge ? ` · ${groups.length} 组结果` : ""}`;
    status.textContent = rows.length ? `${counts} · 按标签统计候选任务的最高加速比` : "";
  }

  function resetRows() {
    expanded.clear();
    host.scrollTop = 0;
    draw();
  }
  search.addEventListener("input", resetRows);
  scales.forEach(btn => btn.addEventListener("click", () => {
    globalScale = btn.dataset.scale === "global";
    scales.forEach(el => {
      el.classList.toggle("active", el === btn);
      el.setAttribute("aria-pressed", String(el === btn));
    });
    draw();
  }));
  host.addEventListener("change", ({ target }) => {
    if (target.dataset.toggle === "merge") {
      merge = target.checked;
      resetRows();
    } else {
      showEmpty = target.checked;
      draw();
    }
    host.querySelector(`[data-toggle="${target.dataset.toggle}"]`)?.focus({ preventScroll: true });
  });
  host.addEventListener("click", event => {
    const btn = event.target.closest("button");
    if (!btn) return;
    if (btn.dataset.openJob) return openJob(runId, btn.dataset.openJob);
    const index = btn.dataset.group;
    const key = groups[index][0].key;
    if (expanded.has(key)) expanded.delete(key);
    else expanded.add(key);
    draw();
    host.querySelector(`[data-group="${index}"]`).focus({ preventScroll: true });
  });

  // Link all the cells won by one job without shifting or resizing the grid.
  function highlight(event) {
    const id = event.target.closest("[data-open-job]")?.dataset.openJob;
    if (!id) return;
    const active = event.type === "mouseover" || event.type === "focusin";
    host.querySelectorAll(`[data-open-job="${CSS.escape(id)}"]`).forEach(el => {
      el.classList.toggle("same-winner", active);
    });
  }
  ["mouseover", "mouseout", "focusin", "focusout"].forEach(type => host.addEventListener(type, highlight));

  return {
    render(next, nextRun, nextTier, jobIndex = new Map()) {
      const changed = runId !== nextRun || tier !== nextTier;
      if (!changed && archive === next) return;
      runId = nextRun;
      tier = nextTier;
      archive = next;
      jobs = jobIndex;
      matrix = buildMatrix(archive);
      document.getElementById("archiveSummary").textContent = archive?.total_done != null ? `已完成 ${archive.total_done} 个任务` : "";
      if (changed) {
        host.scrollLeft = 0;
        resetRows();
      } else draw();
    },
  };
}
