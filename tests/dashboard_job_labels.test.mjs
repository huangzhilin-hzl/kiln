import assert from "node:assert/strict";
import test from "node:test";
import { experimentType, indexJobs, jobCaption, jobLabel, jobMeta, jobReferences } from "../kiln/dashboard/static/job-labels.js";

const first = { id: "153833-00964d", title: "GEMV <融合>" };
const second = { id: "153833-65940e", title: first.title };

test("structured experiments keep the original title searchable and the ID clickable", () => {
  const job = { ...first, title: "v44 + 060648-fused KDA", subject: "KDA 融合", base_version: "v44", experiment_type: "shadow" };
  assert.equal(jobLabel(job), "KDA 融合");
  assert.equal(jobCaption(job), "KDA 融合 · v44 · 影子验证 · 153833-00964d");
  const refs = jobReferences(indexJobs({ jobs: [job] }));
  assert.match(refs.html(job.id), /data-open-job="153833-00964d"/);
  for (const query of ["v44", "060648-fused", "kda 融合", "影子验证"]) assert.ok(refs.matches(job.id, query));
  assert.equal(jobMeta(first), "");
  assert.equal(experimentType({experiment_type: "其他类型"}), "其他类型");
});

test("duplicate titles keep distinct links, ambiguous short references remain text", () => {
  const refs = jobReferences(indexJobs({ jobs: [first], lineage_jobs: [second] }));
  assert.equal(refs.html("153833"), "153833");
  assert.equal(refs.matches("153833", "gemv"), false);
  for (const job of [first, second]) {
    const html = refs.html(job.id);
    assert.ok(html.includes(`data-open-job="${job.id}"`));
    assert.ok(html.includes("GEMV &lt;融合&gt;"));
    assert.equal(refs.matches(job.id, "gemv"), true);
  }
});

test("only resolve a unique job in this run, including micro benchmark collisions", () => {
  const jobs = indexJobs({ jobs: [first] });
  const refs = jobReferences(jobs);
  assert.match(refs.html("对照 153833。"), /data-open-job="153833-00964d"/);
  assert.equal(refs.html(second.id), second.id);
  assert.equal(refs.html("<b>1538330</b>"), "&lt;b&gt;1538330&lt;/b&gt;");
  assert.equal(jobReferences(jobs, [second]).html("153833"), "153833");
  assert.equal(jobReferences(jobs, [first]).html(first.id), first.id);
});

test("detail can supply a title without replacing an existing one or linking missing jobs", () => {
  const jobs = indexJobs({ jobs: [first, { id: second.id }] }, { lineage: {
    ancestors: [{ ...first, title: "older" }, { id: "missing", missing: true }],
    children: [second],
  } });
  assert.deepEqual([...jobs.values()], [first, second]);
  assert.equal(jobCaption(second), `${second.title} · ${second.id}`);
  assert.equal(jobCaption({ id: second.id }), second.id);
});
