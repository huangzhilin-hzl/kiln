export function escHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// Keep display names separate from the IDs used for navigation and comparison.
export function jobLabel(job) {
  return job.subject || job.title || job.id;
}

const EXPERIMENT_TYPES = new Map([
  ["shadow", "影子验证"], ["production", "生效验证"],
  ["ensemble", "集成实验"], ["exploration", "独立探索"],
  ["ablation", "消融实验"],
]);

export function experimentType(job) {
  const type = job.experiment_type || "";
  return EXPERIMENT_TYPES.get(type.toLowerCase()) || type;
}

export function jobMeta(job) {
  return [job.base_version, experimentType(job)].filter(Boolean).join(" · ");
}

export function jobCaption(job) {
  const label = jobLabel(job);
  return [label !== job.id && label, jobMeta(job), job.id].filter(Boolean).join(" · ");
}

export function indexJobs(bundle, detail) {
  const index = new Map();
  for (const rows of [bundle?.jobs, bundle?.lineage_jobs, detail?.lineage?.ancestors, detail?.lineage?.children]) {
    for (const job of rows || []) {
      if (job?.id && !job.missing && !index.get(job.id)?.title) index.set(job.id, job);
    }
  }
  return index;
}

export function jobChip(job, suffix = "") {
  const caption = escHtml(jobCaption(job));
  return `<button type="button" class="job-chip" data-open-job="${escHtml(job.id)}" title="${caption}" aria-label="${caption}${suffix ? " · " + escHtml(suffix) : ""}">
    ${job.base_version ? `<span class="job-version">${escHtml(job.base_version)}</span>` : ""}
    <span class="job-name${job.title ? "" : " mono"}">${escHtml(jobLabel(job))}</span>${suffix ? `<span>${escHtml(suffix)}</span>` : ""}
  </button>`;
}

// A short reference is safe to link only when it identifies a single job in this run.
export function jobReferences(jobs, micro = []) {
  const refs = new Map(jobs);
  for (const job of jobs.values()) {
    if (!/^\d{6}-[0-9a-f]{6}$/.test(job.id)) continue;
    const key = job.id.slice(0, 6);
    refs.set(key, refs.has(key) ? null : job);
  }
  for (const run of micro || []) {
    if (!run?.id) continue;
    refs.delete(run.id);
    refs.delete(run.id.slice(0, 6));
  }
  const parts = text => String(text || "").split(/\b(\d{6}(?:-[0-9a-f]{6})?)\b(?!-\w)/g)
    .map((part, i) => i % 2 ? refs.get(part) || part : part);
  return {
    html: text => parts(text).map(part => typeof part === "string" ? escHtml(part) : jobChip(part)).join(""),
    matches: (text, query) => parts(text).some(part => typeof part !== "string"
      && `${jobCaption(part)} ${part.title || ""}`.toLowerCase().includes(query)),
  };
}
