"""Tests for the read-only Kiln Observatory dashboard backend, loader, parser, and server mount."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kiln.bench.traffic import synth_traffic
from kiln.config import RunConfig
from kiln.dashboard.api import create_dashboard_app
from kiln.dashboard.loader import OfflineRunsProvider
from kiln.dashboard.parser import (
    compute_archive_and_pareto,
    parse_kernel_report,
    reconstruct_job_timestamps,
)
from kiln.server.app import create_app


SAMPLE_KERNEL_REPORT = """trace: /tmp/traces/fast/rank0.pt.trace.json.gz
 11.9%     20.86 ms  x559   [other]  void sglang::nvlink_pull_planes_kernel<true, 2u>()
 11.5%     20.32 ms  x559   [moe]  void humming<MmaOpClass>()
  5.3%      9.27 ms  x559   [attention_mla]  flash_fwd_splitkv_mla_fp8_sparse_kernel
[Streams & Bubbles] streams=16 span=182.35ms union_busy=141.69ms bubble=22.3% overlap=21.1% comm_contention=0.0%
[Spec Stages] verify=95.23ms (54.1%, x10594) | draft=80.74ms (45.9%, x8750)
[Trace Diff vs Baseline] total=175.97ms (delta +0.18ms (0.999x)), union_busy=141.69ms (delta -2.03ms)
  delta  -24.30 ms  (-1638 launches, faster)  _block32_swapab_kernel
  delta  -11.60 ms  (-520 launches, eliminated)  _wo_a_small_rows_kernel
  delta   +9.98 ms  (+559 launches, new)  _wob_specialized
[Roofline Gap] decode_hbm=1262/4372 GB/s (28.9%, headroom 71.1%) | link_floor=13.0us | flags=LAUNCH_OR_SYNC_BUBBLE,UNDERUTILIZED_HBM
[Spec Ceiling] F_ceiling=6.05x (F_tau=1.94x [3.09/6.00], F_kernel=2.42x, F_engine=1.29x) -> focus=kernel
  hint: GPU idle bubbles account for 22.3% of trace span; check host syncs or graph breaks.
  hint: Decode HBM utilization ~28.9% (71.1% headroom below 4,372 GB/s ceiling).
"""


def test_parse_kernel_report_sections():
    parsed = parse_kernel_report(SAMPLE_KERNEL_REPORT)
    assert parsed is not None
    assert parsed["trace_path"] == "/tmp/traces/fast/rank0.pt.trace.json.gz"
    assert len(parsed["kernels"]) == 3
    assert parsed["kernels"][1]["category"] == "moe"
    assert parsed["kernels"][1]["ms"] == pytest.approx(20.32)
    assert parsed["streams_bubbles"]["streams"] == 16
    assert parsed["streams_bubbles"]["bubble_pct"] == pytest.approx(22.3)
    assert parsed["spec_stages"]["verify_pct"] == pytest.approx(54.1)
    assert parsed["spec_stages"]["draft_launches"] == 8750
    assert len(parsed["trace_diff"]["deltas"]) == 3
    assert parsed["trace_diff"]["deltas"][0]["delta_ms"] == pytest.approx(-24.30)
    assert parsed["trace_diff"]["deltas"][0]["kind"] == "faster"
    assert parsed["roofline_gap"]["achieved_hbm_gbps"] == pytest.approx(1262.0)
    assert parsed["roofline_gap"]["flags"] == ["LAUNCH_OR_SYNC_BUBBLE", "UNDERUTILIZED_HBM"]
    assert parsed["spec_ceiling"]["f_ceiling"] == pytest.approx(6.05)
    assert parsed["spec_ceiling"]["tau"] == pytest.approx(3.09)
    assert parsed["spec_ceiling"]["focus"] == "kernel"
    assert len(parsed["hints"]) == 2


def test_reconstruct_job_timestamps_midnight_rollover():
    # Anchor job at 00:28:36 UTC+8 (epoch 1797265716.5)
    anchor_ts = 1797265716.5
    jobs = [
        {"id": "214711-bc9c49", "submitted_at": None},
        {"id": "231220-043802", "submitted_at": None},
        {"id": "002836-f54b37", "submitted_at": anchor_ts},
        {"id": "052640-ccf5d3", "submitted_at": None},
        {"id": "094132-e09112", "submitted_at": None},
    ]
    board_anchors = [anchor_ts - 9600, anchor_ts + 33000]
    reconstruct_job_timestamps(jobs, anchor_epochs=board_anchors, fallback_epoch=anchor_ts + 34000)

    ts = [j["submitted_at"] for j in jobs]
    assert all(t is not None for t in ts)
    # Overnight sequence must be strictly increasing across midnight.
    assert ts[0] < ts[1] < ts[2] < ts[3] < ts[4]
    span_hours = (ts[-1] - ts[0]) / 3600.0
    assert 11.5 <= span_hours <= 12.2


def test_offline_provider_fixtures_truncation_and_path_traversal(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    cands_dir = tmp_path / "candidates"
    cands_dir.mkdir()
    (cands_dir / "baseline_forward.py").write_text("def make_forward(model):\n    return None\n")

    # Non-Kiln folder should be skipped.
    (runs_dir / "online_misc_logs").mkdir(parents=True)
    (runs_dir / "online_misc_logs" / "metrics.json").write_text('{"qps": 12}')

    # Secret file outside runs_dir to verify path-traversal rejection.
    outside_secret = tmp_path / "secret.py"
    outside_secret.write_text("SECRET_TOKEN = 'do-not-read'\n")

    # Synthetic PD run with archive-only + large candidate source + untrusted candidate_path.
    run_dir = runs_dir / "demo-4p1d-h20"
    snap_dir = run_dir / "overnight_archive"
    snap_dir.mkdir(parents=True)
    (run_dir / "config_live.yaml").write_text(
        """name: demo-4p1d-h20
engine:
  kind: sglang_server
  model: /models/Demo-PD
  tensor_parallel_size: 8
  extra_args:
    quantization: humming
    speculative_algorithm: NEXTN
    speculative_num_steps: 5
tiers:
  - name: fast
    phase: decode
    metric: decode_tps
    repeats: 2
"""
    )
    large_src = "from kiln.patches import kiln_patch\n\n@kiln_patch(name='fused_moe', phase='decode', targets=['moe'])\ndef p(m): return m\n" + ("# padding line\n" * 24_000)
    (snap_dir / "052640-ccf5d3_forward.py").write_text(large_src)

    archive = {
        "tier": "fast",
        "total_done": 2,
        "overall": [
            {
                "id": "052640-ccf5d3",
                "agent": "verifier",
                "speedup": 1.23,
                "decode_tps": 2013.5,
                "prefill_tps": 52619.9,
                "parent_ids": ["231220-043802", "002836-f54b37"],
                "tags": ["moe", "mla"],
                "bucket_speedups": {"decode_mid": 1.23, "prefill_large": 1.05},
                "note": "mega ensemble",
            },
            {
                "id": "231220-043802",
                "agent": "agent_1",
                "speedup": 1.11,
                "decode_tps": 1820.0,
                "prefill_tps": 49000.0,
                "tags": ["moe"],
                "candidate_path": str(outside_secret),
                "note": "untrusted path must not be read",
            },
        ],
        "regimes": {"decode_mid": {"label": "M=49..256", "top": []}},
        "submodules": {"moe": []},
        "stepping_stones": [],
    }
    (snap_dir / "archive_fast.json").write_text(json.dumps(archive))
    (snap_dir / "board_full.json").write_text(
        json.dumps([{"ts": 1797265000.0, "agent": "agent_1", "kind": "note", "text": "Testing 052640-ccf5d3"}])
    )

    app = create_dashboard_app(runs_dir=runs_dir, configs_dir=None, profiles_dir=None, candidates_dir=cands_dir)
    client = TestClient(app)

    r_runs = client.get("/api/dashboard/runs")
    assert r_runs.status_code == 200
    runs = r_runs.json()["runs"]
    assert [r["id"] for r in runs] == ["demo-4p1d-h20"]
    assert runs[0]["is_pd_disagg"] is True
    assert runs[0]["pd_label"] == "4P1D"

    # Untrusted outside candidate_path must NOT be readable.
    det_untrusted = client.get("/api/dashboard/runs/demo-4p1d-h20/jobs/231220-043802").json()
    assert det_untrusted["has_source"] is False
    diff_untrusted = client.get("/api/dashboard/runs/demo-4p1d-h20/jobs/231220-043802/diff").json()
    assert diff_untrusted["has_source"] is False
    assert "SECRET_TOKEN" not in diff_untrusted["source"]

    # Large candidate source is truncated by default and full when requested.
    det_big = client.get("/api/dashboard/runs/demo-4p1d-h20/jobs/052640-ccf5d3").json()
    assert det_big["has_source"] is True
    assert det_big["patch_inspection"]["patches"][0]["name"] == "fused_moe"

    diff_trim = client.get("/api/dashboard/runs/demo-4p1d-h20/jobs/052640-ccf5d3/diff").json()
    assert diff_trim["source_truncated"] is True
    assert diff_trim["diff_truncated"] is True

    diff_full = client.get("/api/dashboard/runs/demo-4p1d-h20/jobs/052640-ccf5d3/diff", params={"full": "true"}).json()
    assert diff_full["source_truncated"] is False
    assert diff_full["diff_truncated"] is False


def test_workspace_runs_smoke_speed():
    runs_dir = Path("runs")
    if not (runs_dir / "glm53-flash-h20-4p1d-tp8").is_dir():
        pytest.skip("Workspace historical runs not present")
    t0 = time.perf_counter()
    prov = OfflineRunsProvider(runs_dir, "configs", "profiles", "candidates")
    runs = prov.list_runs()
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5, f"Expected fast structured scan, got {elapsed:.2f}s"
    ids = {r["id"] for r in runs}
    assert "glm53-flash-h20-4p1d-tp8" in ids
    assert "dsv41-flash-h20-3p2d-v24-dspark" in ids
    assert "ergo-h20-3e-agentx" in ids
    assert "qwen4-35b-a3b-h20-3e-sglang-agentx" in ids
    assert "online_four_services_20261207" not in ids
    assert "online_lcs_deepseek_v41_flash_2p1d" not in ids


def test_live_server_mount_and_token_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    traffic = tmp_path / "t.jsonl"
    synth_traffic(traffic, n=4, isl=32, osl=8)
    run = RunConfig(name="live-dash-test", traffic_file=str(traffic), workdir=str(tmp_path))

    monkeypatch.setenv("KILN_TOKEN", "top-secret-token")
    app = create_app(run, local_tiers={"fast"})
    with TestClient(app) as client:
        # Static UI shell loads cleanly.
        ui_resp = client.get("/ui/")
        assert ui_resp.status_code == 200
        assert "Kiln Observatory" in ui_resp.text

        # Data API MUST reject unauthenticated calls when KILN_TOKEN is set.
        assert client.get("/api/dashboard/runs").status_code == 401

        # Authenticated calls succeed.
        hdr = {"Authorization": "Bearer top-secret-token"}
        assert app.state.mgr.tiers["fast"].ready.wait(timeout=5)
        sub = client.post(
            "/jobs",
            headers=hdr,
            json={"agent": "agent_1", "tier": "fast", "source": "SPEEDUP = 1.15\n", "note": "fast kernel"},
        )
        assert sub.status_code == 200
        jid = sub.json()["id"]

        # Wait for mock evaluation to finish.
        for _ in range(50):
            j = client.get(f"/jobs/{jid}", headers=hdr).json()
            if j["status"] == "done":
                break
            time.sleep(0.05)

        runs_resp = client.get("/api/dashboard/runs", headers=hdr)
        assert runs_resp.status_code == 200
        assert any(r["id"] == "live-dash-test" and r["is_live"] for r in runs_resp.json()["runs"])

        run_resp = client.get("/api/dashboard/runs/live-dash-test", headers=hdr)
        assert run_resp.status_code == 200
        assert len(run_resp.json()["jobs"]) == 1

        det_resp = client.get(f"/api/dashboard/runs/live-dash-test/jobs/{jid}", headers=hdr)
        assert det_resp.status_code == 200
        assert det_resp.json()["has_source"] is True

        diff_resp = client.get(f"/api/dashboard/runs/live-dash-test/jobs/{jid}/diff", headers=hdr)
        assert diff_resp.status_code == 200
        assert "SPEEDUP = 1.15" in diff_resp.json()["source"]


def test_dashboard_cli_allows_public_bind_without_token_and_honors_optional_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from types import SimpleNamespace
    import uvicorn
    from kiln.cli import cmd_dashboard

    monkeypatch.delenv("KILN_TOKEN", raising=False)
    called: dict = {}

    def fake_run(app, host, port, log_level="warning"):
        called["host"] = host
        called["port"] = port
        called["app"] = app

    monkeypatch.setattr(uvicorn, "run", fake_run)
    args = SimpleNamespace(
        runs_dir=str(tmp_path),
        configs_dir=None,
        profiles_dir=None,
        server=None,
        host="0.0.0.0",
        port=8787,
    )
    cmd_dashboard(args)
    assert called["host"] == "0.0.0.0" and called["port"] == 8787

    # Without KILN_TOKEN, API is open read-only.
    c_open = TestClient(called["app"])
    assert c_open.get("/api/dashboard/runs").status_code == 200

    # When KILN_TOKEN is explicitly set, bearer auth is enforced.
    monkeypatch.setenv("KILN_TOKEN", "optional-secret")
    c_auth = TestClient(create_dashboard_app(runs_dir=tmp_path, configs_dir=None, profiles_dir=None))
    assert c_auth.get("/api/dashboard/runs").status_code == 401
    assert c_auth.get("/api/dashboard/runs", headers={"Authorization": "Bearer optional-secret"}).status_code == 200


def test_p0_tag_regime_matrix_diff_completeness_and_partial_coverage():
    from kiln.dashboard.loader import build_diff_payload, summarize_run

    # 1. P0-09: 4th-place overall job leads prefill_large -> must win tag_regime_matrix!
    jobs = [
        {"id": "j1", "tier": "fast", "agent": "a1", "status": "done", "speedup": 1.25, "tags": ["gemv"], "bucket_speedups": {"decode_mid": 1.25, "prefill_large": 1.10}},
        {"id": "j2", "tier": "fast", "agent": "a2", "status": "done", "speedup": 1.22, "tags": ["gemv"], "bucket_speedups": {"decode_mid": 1.22, "prefill_large": 1.15}},
        {"id": "j3", "tier": "fast", "agent": "a3", "status": "done", "speedup": 1.20, "tags": ["gemv"], "bucket_speedups": {"decode_mid": 1.20, "prefill_large": 1.20}},
        {"id": "j4", "tier": "fast", "agent": "a4", "status": "done", "speedup": 1.12, "tags": ["gemv"], "bucket_speedups": {"decode_mid": 1.12, "prefill_large": 2.36}},
    ]
    arch, _ = compute_archive_and_pareto(jobs, tier="fast", k=3)
    # submodules["gemv"] only has top 3 overall, while tag_regime_matrix finds j4 (2.36x)!
    assert len(arch["submodules"]["gemv"]) == 3
    prefill_win = arch["tag_regime_matrix"]["gemv"]["regimes"]["prefill_large"]
    assert prefill_win["id"] == "j4" and prefill_win["speedup"] == pytest.approx(2.36)
    assert arch["tag_regime_matrix"]["gemv"]["regimes"]["decode_small"] is None

    # 2. P0-02: >60k combined lines with identical first 20k lines and change at line 25,000 must NOT claim source_equal!
    prefix = "\n".join(f"# line {i}" for i in range(31_000))
    base_src = prefix + "\nVAL = 1\n"
    cand_src = prefix + "\nVAL = 2\n"
    trim_diff = build_diff_payload(job_id="c1", source=cand_src, base_id="b1", base_label="b1", base_source=base_src, full=False)
    assert trim_diff["source_equal"] is False
    assert trim_diff["comparison_complete"] is False
    assert trim_diff["compared_lines"] == 20_000
    assert trim_diff["diff_lines"] == []

    full_diff = build_diff_payload(job_id="c1", source=cand_src, base_id="b1", base_label="b1", base_source=base_src, full=True)
    assert full_diff["comparison_complete"] is True
    assert full_diff["source_equal"] is False
    assert full_diff["added_lines"] >= 1

    # 3. P0-06: partial snapshot coverage_pct vs total_jobs denominator
    summary = summarize_run(
        "partial-run",
        is_live=False,
        topology={"workload_kind": "llm", "tiers": [{"name": "fast"}]},
        jobs=jobs,
        status={"jobs": 100},
        updated_at=time.time(),
    )
    assert summary["is_partial_snapshot"] is True
    assert summary["coverage_pct"] == pytest.approx(4.0)
    assert summary["loaded_jobs"] == 4 and summary["total_jobs"] == 100

    # 4. P0-01: guard against unescaped `.py` backticks inside app.js template literals
    app_js = Path("kiln/dashboard/static/app.js").read_text(encoding="utf-8")
    assert "`.py`" not in app_js


def test_config_yaml_payload_and_tab_bar_no_flex_collapse(tmp_path: Path):
    import re
    from kiln.dashboard.loader import CompositeDashboardProvider, BaseDashboardProvider

    # 1. CSS regression: .tab-bar inside column flex .main-area MUST have flex-shrink: 0 when overflow-x: auto is set.
    css = Path("kiln/dashboard/static/styles.css").read_text(encoding="utf-8")
    m = re.search(r"\.tab-bar\s*\{([^}]+)\}", css)
    assert m is not None
    tab_bar_block = m.group(1)
    assert "flex-shrink: 0" in tab_bar_block

    # 2. Offline provider returns both parsed config and raw config_yaml; Composite backfills live runs with empty config.
    runs_dir = tmp_path / "runs"
    rd = runs_dir / "cfg-test-run"
    rd.mkdir(parents=True)
    yaml_text = "name: cfg-test-run\nengine:\n  kind: sglang_server\n  model: Demo/M\ntiers:\n  - name: fast\n"
    (rd / "config_live.yaml").write_text(yaml_text, encoding="utf-8")

    offline = OfflineRunsProvider(runs_dir=runs_dir, configs_dir=None, profiles_dir=None, candidates_dir=None)
    off_bundle = offline.get_run("cfg-test-run")
    assert off_bundle is not None
    assert off_bundle["config"]["engine"]["kind"] == "sglang_server"
    assert "kind: sglang_server" in off_bundle["config_yaml"]

    class _StubRemote(BaseDashboardProvider):
        def list_runs(self):
            return [off_bundle["summary"]]

        def get_run(self, run_id: str):
            if run_id != "cfg-test-run":
                return None
            return {
                **off_bundle,
                "config": {},
                "config_path": None,
                "config_yaml": "",
                "topology": {"workload_kind": "llm", "tiers": []},
            }

    comp = CompositeDashboardProvider(live=_StubRemote(), offline=offline)
    merged = comp.get_run("cfg-test-run")
    assert merged is not None
    assert merged["config"]["engine"]["kind"] == "sglang_server"
    assert "kind: sglang_server" in merged["config_yaml"]
    assert merged["topology"]["engine_kind"] == "sglang_server"


def test_extract_agent_profiles_slots_models_and_non_slot_submitters():
    from kiln.dashboard.parser import extract_agent_profiles

    cfg = {
        "agents": {
            "slots": [
                {"provider": "agy", "model": "gemini-4-neon-high", "count": 2, "role": "explorer"},
                {"provider": "agy", "model": "gemini-4-carbon-high", "role": "synthesizer"},
                {
                    "provider": "codex",
                    "model": "gpt-6.3-astra",
                    "count": 2,
                    "role": "auditor",
                    "extra_args": ["-c", "model_reasoning_effort=ultra"],
                },
            ],
            "budget_hours": 24,
        }
    }
    jobs = [
        {"agent": "agent_1"},
        {"agent": "agent_3"},
        {"agent": "agent_4"},
        {"agent": "infra"},
        {"agent": "verifier"},
        {"agent": "opt-1"},
    ]
    profiles = extract_agent_profiles(cfg, jobs)

    assert profiles["agent_1"]["provider"] == "agy"
    assert profiles["agent_1"]["model"] == "gemini-4-neon-high"
    assert profiles["agent_1"]["base_model"] == "gemini-4-neon"
    assert profiles["agent_1"]["short_model"] == "neon"
    assert profiles["agent_1"]["reasoning_effort"] == "high"
    assert profiles["agent_1"]["role"] == "explorer"
    assert profiles["agent_1"]["short_tag"] == "neon · high"
    assert profiles["agent_1"]["display_model"] == "gemini-4-neon (high)"

    assert profiles["agent_3"]["short_tag"] == "carbon · high"
    assert profiles["agent_3"]["role"] == "synthesizer"

    assert profiles["agent_4"]["provider"] == "codex"
    assert profiles["agent_4"]["model"] == "gpt-6.3-astra"
    assert profiles["agent_4"]["reasoning_effort"] == "ultra"
    assert profiles["agent_4"]["short_tag"] == "astra · ultra"
    assert profiles["agent_4"]["display_model"] == "gpt-6.3-astra (ultra)"
    assert profiles["agent_5"]["short_tag"] == "astra · ultra"

    assert profiles["infra"]["kind"] == "system"
    assert profiles["verifier"]["kind"] == "verifier"
    assert "opt-1" not in profiles

    # Legacy `models` list config without `slots`
    legacy_profiles = extract_agent_profiles(
        {"agents": {"num_agents": 2, "models": ["gpt-6.3-astra", "gemini-4-neon-xhigh"]}},
        [{"agent": "agent_1"}, {"agent": "agent_2"}],
    )
    assert legacy_profiles["agent_1"]["short_tag"] == "astra · ultra"
    assert legacy_profiles["agent_2"]["reasoning_effort"] == "xhigh"
    assert legacy_profiles["agent_2"]["base_model"] == "gemini-4-neon"
