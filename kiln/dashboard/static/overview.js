// Job inspector. Keep the agent's intent separate from the measured outcome.
import { escHtml, fmtMetric } from "./charts.js";
import { indexJobs, jobCaption, jobChip, jobLabel, jobReferences } from "./job-labels.js";

const metricNames = {
  decode_tps: "Decode 吞吐", steady_decode_tps: "稳态 Decode", prefill_tps: "Prefill 吞吐",
  active_decode_tps: "活跃 Decode", output_tput: "输出吞吐", spec_accept_length: "平均接受长度",
  t_step_wall_us: "单步耗时", ttft_s: "首字延迟", e2e_latency_s: "端到端延迟",
  denoise_step_ms: "单步去噪耗时", fps: "帧率", throughput_rps: "请求吞吐",
};
const sourceNames = {
  job: "本次评测记录的基线", tier_status: "同一 Tier 的服务基线", tier_jobs: "同一 Tier 的评测基线",
  baseline_file: "实验基线文件", spec_gate: "验收基线", parent: "父任务实测",
  bucket_ratio: "由本次分桶加速比换算", derived: "由本次加速比换算",
};

function nameOf(row) {
  return row.label.includes("GPU") ? row.label : metricNames[row.key] || row.label;
}

function number(value, unit) {
  if (value == null) return "—";
  const digits = unit === "tok/s" ? 2 : Math.abs(value) < 0.1 ? 4 : 3;
  return value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function changeClass(row) {
  return row.improved == null ? "" : row.improved ? "is-better" : "is-worse";
}

function comparisonHtml(detail, parent) {
  const { job, comparison } = detail;
  if (job.status !== "done") {
    const pending = ["queued", "running"].includes(job.status);
    return `<p class="review-muted">${pending ? "评测还未完成。" : "本次评测没有有效的对比结果。"}</p>`;
  }
  const rows = (parent || comparison.vs_baseline).rows;
  const comparable = rows.filter(r => r.before != null && r.after != null);
  const primary = comparable.find(r => r.primary);
  const derived = r => ["derived", "bucket_ratio"].includes(r.source);
  let summary = "";
  if (primary?.pct_change != null) {
    const pct = primary.pct_change;
    const direction = pct === 0 ? "持平" : `${pct > 0 ? "上升" : "下降"} ${Math.abs(pct).toFixed(2)}%`;
    const ratio = primary.ratio;
    summary = `<div class="result-line">
      <strong class="${changeClass(primary)}">${escHtml(nameOf(primary))}${direction}</strong>
      ${ratio != null ? `<span class="mono">${ratio.toFixed(4)}×</span>` : ""}
    </div>`;
  } else if (!parent && job.speedup > 0) {
    summary = `<div class="result-line">相对基线加速比 <strong class="mono">${job.speedup.toFixed(4)}×</strong></div>`;
  }
  const notes = [];
  if (comparable.some(derived)) notes.push("≈ 表示根据加速比换算的基线值");
  if (parent?.parent_engine_boot_id && job.engine_boot_id && parent.parent_engine_boot_id !== job.engine_boot_id) {
    notes.push("两次评测使用了不同的引擎实例");
  }
  if (!comparable.length) notes.push(rows.length ? "缺少可比的优化前数据，仅展示已记录的结果" : "本次评测没有记录可对比的指标");
  const shown = comparable.length ? comparable : rows.filter(r => r.after != null);
  return `${summary}
    ${shown.length ? `<table class="result-table">
      <thead><tr><th scope="col">指标</th><th scope="col">优化前</th><th scope="col">优化后</th><th scope="col">变化</th></tr></thead>
      <tbody>${shown.map(r => `<tr class="${r.primary ? "main-result" : ""}">
        <th scope="row">${escHtml(nameOf(r))} <small>${escHtml(r.unit)}</small></th>
        <td title="${escHtml(sourceNames[r.source] || "")}">${derived(r) ? "≈" : ""}${number(r.before, r.unit)}</td>
        <td>${number(r.after, r.unit)}</td>
        <td class="${changeClass(r)}">${r.pct_change == null ? "—" : `${r.pct_change > 0 ? "+" : ""}${r.pct_change.toFixed(2)}%`}</td>
      </tr>`).join("")}</tbody>
    </table>` : ""}
    ${notes.length ? `<p class="review-footnote">${notes.join(" · ")}</p>` : ""}`;
}

function fold(label, content) {
  return content ? `<details class="review-fold"><summary>${escHtml(label)}</summary>${content}</details>` : "";
}

function prose(text, fallback, render = escHtml) {
  if (!text) return `<p class="review-muted">${escHtml(fallback)}</p>`;
  if (text.length <= 320) return `<p class="review-text">${render(text)}</p>`;
  return `<p class="review-text">${render(text.slice(0, 300))}…</p>
    <details class="review-long"><summary>完整内容</summary><p class="review-text">${render(text)}</p></details>`;
}

function localTime(ts) {
  if (!ts) return "";
  const date = new Date(ts * 1000);
  return `<time title="${escHtml(date.toLocaleString("zh-CN"))}">${date.toLocaleTimeString("zh-CN", { hour12: false })}</time>`;
}

function evidenceRow(label, item, summary, source) {
  const caption = `${escHtml(source)} · ${escHtml(item.agent || "Agent")} ${localTime(item.ts)}`;
  const trace = source && item.text && summary !== escHtml(item.text) ? `<details class="basis-source">
    <summary>${caption}</summary>
    <p class="review-text">${escHtml(item.text)}</p>
  </details>` : source ? `<span class="basis-source">${caption}</span>` : "";
  return `<div class="basis-row"${item.kind === "discussion" ? " data-discussion" : ""}><b>${escHtml(label)}</b><div>${summary}${trace}</div></div>`;
}

function checkSummary(text) {
  const instructions = text.match(/\b(\d+) vs (\d+) static ([A-Z][A-Z0-9_.]*)\b/);
  if (!instructions) return text;
  const [, current, reference, opcode] = instructions;
  const parts = [`静态 ${opcode} 指令数为 ${current} 条，对照为 ${reference} 条`];
  if (/\b0 spills\b/.test(text)) parts.push("无寄存器溢出");
  const cases = text.match(/\b(\d+) (?:CTA )?CPU cases exact\b/);
  if (cases) parts.push(`${cases[1]} 个 CPU 测试用例结果一致`);
  return parts.join("，") + "。";
}

function timingExcerpt(item) {
  // Keep projected savings in the source post, separate from the timing pairs.
  return item.excerpt.split(/,\s+(?:expecting|projecting|estimated)\b/i)[0]
    .replace(/(\d)(?:us|µs|μs)\b/g, "$1 µs").replace(/(\d)→(\d)/g, "$1 → $2");
}

function rationale(proposal, job, jobs, references) {
  const prior = proposal.prior_reference;
  const items = proposal.evidence || [];
  const rows = [];
  if (prior && (prior.excerpt || prior.speedup || proposal.parent_context)) {
    const text = prior.excerpt ? timingExcerpt(prior) : [prior.speedup && `加速比 ${prior.speedup.toFixed(4)}×`, proposal.parent_context].filter(Boolean).join(" · ");
    rows.push(evidenceRow("父任务参考", prior,
      `${jobChip(jobs.get(prior.id) || prior)} ${escHtml(text.replace(prior.id, ""))}`, "看板原文"));
  }
  const names = { note: "提交依据", excerpt: "备注摘录", micro: "微基准", discussion: "相关讨论", check: "离线检查" };
  for (const item of items) {
    const board = ["discussion", "check"].includes(item.kind);
    const summary = item.estimate || (item.kind === "check" ? checkSummary(item.text) : item.text);
    const short = summary.length > 180 ? summary.slice(0, 178) + "…" : summary;
    rows.push(evidenceRow(item.estimate ? "代码推算" : names[item.kind], item, item.kind === "micro" ? escHtml(short) : references.html(short),
      board ? "关联看板" : item.kind === "micro" ? "微基准记录" : "提交记录"));
  }
  let caveat = "";
  if (!items.length) {
    caveat = prior ? "Agent 未记录判断依据。父任务数据仅供参考。" : "没有找到可核对的提交依据。";
  } else if (items.some(it => it.estimate) && !job.has_kernel_report) {
    caveat = "没有逐内核计时，无法仅凭指令数确定该算子占端到端耗时的比例。";
  }
  if (!rows.length) return `<p class="review-muted">${caveat}</p>`;
  return `<div class="basis">
    <div class="review-heading"><h4>判断依据</h4>
      ${job.submitted_at && !job.timestamp_inferred ? `<span class="review-muted">${localTime(job.submitted_at)} 提交</span>` : ""}
    </div>
    ${rows.join("")}
    ${caveat ? `<p class="review-footnote">${caveat}</p>` : ""}
  </div>`;
}

function failureDetails(job) {
  const message = String(job.invalidated_reason || job.error || "").trim();
  if (!message) return "";
  const headline = message.split("\n", 1)[0].slice(0, 140);
  const full = headline !== message ? fold("完整错误日志", `<div class="error-box">${escHtml(message)}</div>`) : "";
  return `<p class="review-text is-worse">${escHtml(headline)}</p>${full}`;
}

function diagnostics(detail) {
  const j = detail.job;
  const gate = j.extra?.spec_acceptance_gate;
  const values = [
    ...(detail.comparison.vs_baseline.rows || []).filter(r => r.before == null && r.after != null)
      .map(r => [nameOf(r), `${number(r.after, r.unit)} ${r.unit}`]),
    ["稳态加速比", j.steady_speedup != null && fmtMetric("steady_speedup", j.steady_speedup)],
    ["波动率", j.variance_pct != null && fmtMetric("variance_pct", j.variance_pct)],
    ["Token 匹配率", j.token_match != null && `${(j.token_match * 100).toFixed(2)}%`],
    ["最大 Logit 差值", j.max_logit_abs_diff != null && fmtMetric("max_logit_abs_diff", j.max_logit_abs_diff)],
    ["推测解码接受率", j.spec_accept_rate != null && `${(j.spec_accept_rate * 100).toFixed(2)}%`],
    ["接受长度比", j.spec_accept_ratio != null && `${j.spec_accept_ratio.toFixed(3)}×`],
    ["推测解码验收", gate?.ok != null && (gate.ok ? "通过" : "未通过")],
    ...Object.entries(j.bucket_speedups || {}).map(([k, v]) => [`分桶 · ${k}`, Number.isFinite(v) && `${v.toFixed(4)}×`]),
  ].filter(([, value]) => value);
  const metrics = values.map(([label, value]) =>
    `<div><dt>${escHtml(label)}</dt><dd class="mono">${escHtml(value)}</dd></div>`).join("");
  const certs = (j.certificates || []).map(c => `<p class="review-text">${escHtml(
    [c.agent || "verifier", c.patch || c.func, c.scope, c.note].filter(Boolean).join(" · ")
  )}</p>`).join("");
  return fold("更多指标与校验", (metrics ? `<dl class="review-metrics">${metrics}</dl>` : "")
    + (gate?.detail ? prose(gate.detail) : "") + certs);
}

function recoverySummary(job) {
  if (!job.lineage_recovered) return "";
  const source = job.recovery_type === "log_summary" ? "日志摘要" : "单任务快照";
  const location = ref => ref ? `<span class="mono">${escHtml(ref.path)}:${escHtml(ref.line)}</span>` : "";
  const notes = ["仅用于追溯谱系，未计入排行榜和运行统计。"];
  if (job.parent_ids_known === false) notes.push("上游父节点未知。");
  if (job.speedup_rounded) notes.push("日志中的加速比已取近似值。");
  return `<section>
    <h3>恢复来源 · ${source}</h3>
    ${job.recovery_evidence ? `<p class="review-muted">${location(job.recovery_evidence)}</p>` : ""}
    <p class="review-text">${notes.join("")}</p>
    ${job.status === "invalidated" ? `<p class="review-text is-worse">该任务的评测结果已失效。${location(job.invalidation_evidence)}</p>` : ""}
  </section>`;
}

function provenance(detail, runId, jobs) {
  const { job: j, lineage } = detail;
  const links = (title, items) => items?.length ? `<div class="review-links">${title}
    ${items.map(x => x.missing ? `<span>${escHtml(x.id)}（未收录）</span>` :
      jobChip(jobs.get(x.id) || x, x.status === "invalidated" ? "已失效" : x.speedup != null ? fmtMetric("speedup", x.speedup) : "")
    ).join("")}</div>` : "";
  const meta = [
    runId, j.submitted_at && j.started_at && `排队 ${(j.started_at - j.submitted_at).toFixed(1)} s`,
    j.prebuild_s && `预编译 ${j.prebuild_s.toFixed(1)} s`,
    j.started_at && j.finished_at && `评测 ${(j.finished_at - j.started_at).toFixed(1)} s`,
    detail.source_bytes ? `源码 ${(detail.source_bytes / 1024).toFixed(1)} KB` : "无本地源码",
  ].filter(Boolean);
  return fold("任务谱系与运行信息", `
    ${links("父任务", lineage?.ancestors?.filter(x => x.distance === 1))}
    ${links("更早的祖先", lineage?.ancestors?.filter(x => x.distance > 1))}
    ${links("子任务", lineage?.children)}
    <div class="review-links">${(j.tags || []).map(t => `<span class="micro-tag">${escHtml(t)}</span>`).join("")}</div>
    <p class="review-muted">${escHtml(meta.join(" · "))}</p>`);
}

export function renderDrawerOverview(body, detail, runId, openJob, bundle) {
  const { job, proposal = { plan: job.note }, comparison } = detail;
  const jobs = indexJobs(bundle, detail);
  const references = jobReferences(jobs, bundle?.micro);
  if (!comparison) {
    // The static files may have updated before a running dashboard server reloads.
    body.innerHTML = `<article class="job-review">
      <section><h3>优化方案</h3>${prose(job.note, "本次提交没有方案说明。", references.html)}</section>
      <section><h3>评测结果</h3>
        <p class="review-text">加速比 ${fmtMetric("speedup", job.speedup)} · Decode ${fmtMetric("decode_tps", job.decode_tps)} tok/s · Prefill ${fmtMetric("prefill_tps", job.prefill_tps)} tok/s</p>
        <p class="review-muted">当前服务仍在运行旧版后端，重启 Dashboard 后可查看动机和完整对比。</p>
      </section>
      ${provenance(detail, runId, jobs)}
    </article>`;
    body.querySelectorAll("[data-open-job]").forEach(btn => btn.addEventListener("click", () => openJob(btn.dataset.openJob)));
    return;
  }
  const parents = comparison.vs_parents;
  const parentJob = p => jobs.get(p.parent_id) || { id: p.parent_id };
  const singleParent = parents.length === 1 ? parentJob(parents[0]) : null;
  const plan = proposal.plan || detail.patch_inspection?.patches?.map(p => p.name).join(" · ");
  const evidence = [
    proposal.context && !proposal.evidence && ["提交前的相关讨论", proposal.context],
    job.note && ["提交备注", job.note],
    ...(proposal.related_board || []).filter(m => m.text !== proposal.validation?.text)
      .map(m => [`共享看板 · ${m.agent}`, m.text]),
  ].filter(Boolean).map(([label, text]) =>
    `<div class="review-record"><b>${escHtml(label)}</b><p class="review-text">${escHtml(text)}</p></div>`
  ).join("");
  const reason = { discussion: "根据提交前讨论归纳", inferred: "根据备注推测", note: "查看提交原文" }[proposal.motivation_source];
  const validation = proposal.validation;
  const showParents = parents.length > 0 && job.status === "done";
  body.innerHTML = `<article class="job-review">
    ${recoverySummary(job)}
    ${!job.lineage_recovered || proposal.motivation || proposal.evidence?.length || proposal.prior_reference ? `<section>
      <h3>优化动机 ${reason && evidence ? `<button class="link-btn" data-show-records>${reason} ↗</button>` : ""}</h3>
      ${proposal.motivation ? prose(proposal.motivation, "", references.html) : ""}
      ${rationale(proposal, job, jobs, references)}
    </section>` : ""}
    ${!job.lineage_recovered || plan ? `<section>
      <h3>优化方案</h3>
      ${prose(plan, "本次提交没有方案说明。", references.html)}
    </section>` : ""}
    <section>
      <div class="review-heading">
        <h3>优化前后对比</h3>
        ${showParents ? `<div class="seg-control" role="group" aria-label="对比参照">
          <button type="button" class="seg-btn active" data-ref="base" aria-pressed="true">评测基线</button>
          <button type="button" class="seg-btn" data-ref="parent" aria-pressed="false" title="${singleParent ? escHtml(jobCaption(singleParent)) : "与父任务对比"}">父任务${singleParent ? ` · ${escHtml(jobLabel(singleParent))}` : ""}</button>
        </div>` : `<span class="review-muted">${escHtml(job.tier)} 评测基线</span>`}
        ${parents.length > 1 ? `<select hidden class="ctrl-select sm" aria-label="选择父任务">
          ${parents.map((p, i) => `<option value="${i}">${escHtml(jobCaption(parentJob(p)))} · ${escHtml(p.parent_agent)}</option>`).join("")}
        </select>` : ""}
      </div>
      ${proposal.native_return ? '<p class="review-muted audit-note">旁路校验同时运行原实现和候选实现，返回原实现的结果。下表包含校验开销，不能用来估计直接替换后的吞吐。</p>' : ""}
      <div data-comparison aria-live="polite">${comparisonHtml(detail)}</div>
      ${validation ? `<div class="basis"><h4>提交后验证</h4>
        ${evidenceRow("计时对照", validation, escHtml(timingExcerpt(validation).replace(job.id, "")), "看板原文")}
      </div>` : ""}
      ${failureDetails(job)}
    </section>
    ${fold("提交备注与相关讨论", evidence)}
    ${diagnostics(detail)}
    ${provenance(detail, runId, jobs)}
  </article>`;
  const select = body.querySelector(".review-heading select");
  const toggle = useParent => {
    body.querySelectorAll("[data-ref]").forEach(btn => {
      const active = (btn.dataset.ref === "parent") === useParent;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    if (select) select.hidden = !useParent;
    const parent = useParent ? parents[Number(select?.value || 0)] : null;
    body.querySelector("[data-comparison]").innerHTML = comparisonHtml(detail, parent);
  };
  body.querySelectorAll("[data-ref]").forEach(btn => btn.addEventListener("click", () => toggle(btn.dataset.ref === "parent")));
  select?.addEventListener("change", () => toggle(true));
  body.querySelector("[data-show-records]")?.addEventListener("click", () => {
    const discussion = proposal.motivation_source === "discussion" && body.querySelector("[data-discussion]");
    if (discussion) {
      const source = discussion.querySelector("details");
      if (source) source.open = true;
      discussion.scrollIntoView({ block: "nearest" });
      return;
    }
    const records = body.querySelector(".review-record").closest("details");
    records.open = true;
    records.querySelector("summary").focus();
    records.scrollIntoView({ block: "nearest" });
  });
  body.querySelectorAll("[data-open-job]").forEach(btn => btn.addEventListener("click", () => openJob(btn.dataset.openJob)));
}
