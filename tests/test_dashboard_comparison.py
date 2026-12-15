"""Scoring and source checks for the dashboard's before/after comparison."""
import pytest

from kiln.dashboard.parser import build_job_comparison, extract_tier_baselines


def test_probe_is_not_the_reference_and_ratios_apply_only_to_their_metric():
    tier = extract_tier_baselines(
        status=None, jobs=[], raw_jobs={},
        baseline_result={
            "id": "214711-bc9c49", "tier": "fast", "baseline_decode_tps": 1637.07,
            "decode_tps": 1576.88, "prefill_tps": 55918.97, "ttft_s": 10.13,
            "baseline_spec_accept_length": 3.308, "spec_accept_length": 3.408,
        },
    )["fast"]
    assert tier["baseline_job_id"] is None
    assert tier["metrics"] == {"decode_tps": 1637.07, "spec_accept_length": 3.308}
    result = build_job_comparison({
        "tier": "fast", "speedup": 0.9687, "decode_tps": 1585.87, "prefill_tps": 49399.73,
        "bucket_speedups": {"prefill_large": 1.0686}, "ttft_s": 10.73,
    }, tier_baseline=tier)
    rows = {r["key"]: r for r in result["vs_baseline"]["rows"]}
    assert rows["decode_tps"]["source"] == "baseline_file"
    assert rows["decode_tps"]["pct_change"] == -3.13
    assert rows["prefill_tps"]["source"] == "bucket_ratio"
    assert rows["prefill_tps"]["before"] == pytest.approx(46228.46, abs=0.01)
    assert rows["prefill_tps"]["pct_change"] == 6.86
    assert rows["ttft_s"]["before"] is rows["ttft_s"]["pct_change"] is None


@pytest.mark.parametrize("metric,field,base,after,change", [
    ("decode_tps", "decode_tps", 100, 125, 25),
    ("prefill_tps", "prefill_tps", 100, 125, 25),
    ("agentx_total_tput_per_gpu", "decode_tps", 100, 125, 25),
    ("ttft", "ttft_s", 0.1, 8, -20),
    ("e2e_latency_s", "e2e_latency_s", 10, 8, -20),
    ("denoise_step_ms", "denoise_step_ms", 10, 8, -20),
    ("rtf", "rtf", 10, 8, -20),
    ("fps", "fps", 100, 125, 25),
    ("throughput_rps", "throughput_rps", 100, 125, 25),
])
def test_primary_score_direction_and_units(metric, field, base, after, change):
    tier = extract_tier_baselines(
        status={"tiers": [{"tier": "a", "metric": metric, "baseline_decode_tps": base}]},
        jobs=[], raw_jobs={},
    )["a"]
    job = {"tier": "a", "speedup": 1.25, "decode_tps": 42, "extra": {field: after}}
    if field == "decode_tps":
        job[field] = after
    result = build_job_comparison(job, tier_baseline=tier)
    first, *others = result["vs_baseline"]["rows"]
    assert first["primary"] and first["key"] == field
    assert first["source"] == "tier_status"
    assert first["before"] == (10 if metric == "ttft" else base)
    assert first["ratio"] == 1.25 and first["improved"] is True
    assert first["pct_change"] == result["verdict"]["pct_change"] == change
    assert all(not row["primary"] and row["before"] is None for row in others)
    if metric == "agentx_total_tput_per_gpu":
        assert "GPU" in first["label"]
    assert build_job_comparison({**job, "baseline_tps": base}, tier_baseline=tier)["verdict"][
        "primary_before"
    ] == first["before"]


def test_no_comparison_and_inconsistent_baselines():
    tier = extract_tier_baselines(
        jobs=[{"id": "a", "baseline_tps": 100}, {"id": "b", "baseline_tps": 130}],
        status=None, raw_jobs={},
    )["fast"]
    job = {"decode_tps": 120, "status": "done"}
    assert build_job_comparison(job, tier_baseline=tier)["verdict"]["kind"] == "unavailable"
    for status in ("incorrect", "running", "cancelled"):
        assert build_job_comparison({**job, "status": status, "speedup": 1.2})["verdict"]["speedup"] is None
    conflict = {"metrics": {"decode_tps": 130}}
    derived = build_job_comparison({**job, "speedup": 1.2}, tier_baseline=conflict)
    assert derived["verdict"]["primary_before"] == 100
    assert derived["vs_baseline"]["rows"][0]["source"] == "derived"
    latency = build_job_comparison({"e2e_latency_s": 9, "speedup": 2}, workload_kind="diffusion")
    assert latency["verdict"]["primary_before"] == 18
    assert latency["verdict"]["pct_change"] == -50


def test_parents_match_tier_metric_and_status():
    job = {
        "tier": "fast", "status": "done", "decode_tps": 90, "prefill_tps": 120,
        "extra": {"score_metric": "prefill_tps"},
    }
    parent = {**job, "id": "one", "prefill_tps": 100, "engine_boot_id": "boot1"}
    result = build_job_comparison(job, tier_baseline={"metric": "decode_tps"}, parent_jobs=[
        parent, parent, {**parent, "id": "two", "prefill_tps": 150},
        {**parent, "id": "three", "tier": "slow"},
        {**parent, "id": "four", "extra": {"score_metric": "decode_tps"}},
        {**parent, "id": "five", "status": "invalidated"},
    ])
    one, two = result["vs_parents"]
    assert one["parent_engine_boot_id"] == "boot1"
    assert one["rows"][0]["key"] == "prefill_tps"
    assert one["rows"][0]["pct_change"] == 20
    assert two["rows"][0]["pct_change"] == -20
