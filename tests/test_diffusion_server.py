"""End-to-end tests for Commit 5: diffusion server loop, cold retest, archive, leaderboard, and CLI."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import kiln.cli as cli_mod
from kiln.bench.traffic import (
    MediaRequest,
    is_media_traffic_file,
    load_media_traffic,
    load_traffic,
    synth_media_traffic,
)
from kiln.config import CorrectnessConfig, EngineConfig, MicroConfig, RunConfig, TierConfig
from kiln.server.app import create_app
from kiln.server.jobs import Job, JobManager


def _wait_job(client: TestClient, jid: str, timeout: float = 10.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        row = client.get(f"/jobs/{jid}").json()
        if row["status"] not in ("queued", "running"):
            return row
        time.sleep(0.05)
    raise TimeoutError(f"Job {jid} did not finish within {timeout}s")


def _wait_job_obj(job: Job, timeout: float = 10.0) -> Job:
    t0 = time.time()
    while (job.status in ("queued", "running") or job.finished_at is None) and time.time() - t0 < timeout:
        time.sleep(0.05)
    return job


# --------------------------------------------------------------------------- 1. End-to-end diffusion loop
def test_diffusion_server_loop_correctness_lossy_and_recovery(tmp_path: Path):
    traffic = tmp_path / "media.jsonl"
    synth_media_traffic(traffic, n=4, task="fl2va", width=768, height=512, num_frames=49, fps=24, steps=10)
    assert is_media_traffic_file(traffic)

    run = RunConfig(
        name="diff_e2e",
        engine=EngineConfig(kind="mock", model="minimax-h3"),
        traffic_file=str(traffic),
        workdir=str(tmp_path),
        micro=MicroConfig(enabled=False),
        tiers=[
            TierConfig(name="fast", workload_kind="diffusion", repeats=2, trace_kernels=True),
            TierConfig(name="step_tier", workload_kind="diffusion", metric="denoise_step_ms", repeats=2),
            TierConfig(name="fps_tier", workload_kind="diffusion", metric="fps", repeats=2),
            TierConfig(name="rtf_tier", workload_kind="diffusion", metric="rtf", repeats=2),
            TierConfig(name="rps_tier", workload_kind="diffusion", metric="throughput_rps", repeats=2),
        ],
    )
    app = create_app(run, local_tiers={"fast", "step_tier", "fps_tier", "rtf_tier", "rps_tier"})

    with TestClient(app) as client:
        for tname in ("fast", "step_tier", "fps_tier", "rtf_tier", "rps_tier"):
            assert app.state.mgr.tiers[tname].ready.wait(timeout=5)

        # Verify media traffic was loaded without invoking an LLM tokenizer
        assert all(isinstance(r, MediaRequest) for r in app.state.mgr.requests)

        st = client.get("/status").json()
        by_name = {t["tier"]: t for t in st["tiers"]}
        assert by_name["fast"]["metric"] == "e2e_latency_s"
        assert by_name["fast"]["workload_kind"] == "diffusion"
        assert by_name["fast"]["baseline_e2e_latency_s"] > 0
        assert by_name["step_tier"]["metric"] == "denoise_step_ms"
        assert by_name["fps_tier"]["metric"] == "fps"
        assert by_name["rtf_tier"]["metric"] == "rtf"
        assert by_name["rps_tier"]["metric"] == "throughput_rps"

        # 1. Valid faster candidate: speedup ~ 1.6x (lower e2e_latency_s -> base / cand > 1.0)
        jid_good = client.post(
            "/jobs",
            json={"agent": "a1", "tier": "fast", "source": "SPEEDUP = 1.6\n", "note": "fast dit"},
        ).json()["id"]
        good = _wait_job(client, jid_good)
        assert good["status"] == "done"
        assert 1.50 <= good["speedup"] <= 1.70
        assert good["e2e_latency_s"] > 0
        assert good["denoise_step_ms"] > 0
        assert good["fps"] > 0
        assert good["rtf"] > 0
        assert good["latent_cosine"] == pytest.approx(1.0, abs=1e-4)
        assert good["ssim"] == pytest.approx(1.0, abs=1e-4)
        assert good["psnr_db"] >= 99.0
        ex = good["extra"]
        assert "stage_ms" in ex and ex["stage_ms"]["denoise"] > 0
        assert "bucket_latencies" in ex and "fl2va_768x512_49f" in ex["bucket_latencies"]
        assert "bucket_speedups" in ex
        assert 1.50 <= ex["bucket_speedups"]["fl2va_768x512_49f"] <= 1.70
        assert 1.50 <= ex["bucket_speedups"]["denoise_step_ms"] <= 1.70
        assert "sharpness_ratio" in ex and "temporal_ratio" in ex and "luma_delta" in ex
        assert "audio_snr_db" in ex and "audio_mel_l1" in ex
        assert ex["diffusion_correctness"]["ok"] is True

        # 2. Verify all diffusion primary metrics compute speedup > 1.0 for faster candidate
        for tname in ("step_tier", "fps_tier", "rtf_tier", "rps_tier"):
            jid_m = client.post(
                "/jobs",
                json={"agent": "a1", "tier": tname, "source": "SPEEDUP = 1.5\n", "note": tname},
            ).json()["id"]
            rm = _wait_job(client, jid_m)
            assert rm["status"] == "done", (tname, rm)
            assert 1.40 <= rm["speedup"] <= 1.60, (tname, rm["speedup"])

        # 3. Corrupt candidate rejected as "incorrect"
        jid_corrupt = client.post(
            "/jobs",
            json={"agent": "a1", "tier": "fast", "source": "SPEEDUP = 2.0\nCORRUPT = True\n", "note": "corrupt"},
        ).json()["id"]
        bad = _wait_job(client, jid_corrupt)
        assert bad["status"] == "incorrect"
        assert bad["error"]
        assert bad["extra"]["diffusion_correctness"]["ok"] is False

        # 4. LOSSY_DRIFT rejected without KILN_ALLOW_LOSSY, accepted with KILN_ALLOW_LOSSY = True
        jid_lossy_rej = client.post(
            "/jobs",
            json={"agent": "a2", "tier": "fast", "source": "SPEEDUP = 1.4\nLOSSY_DRIFT = True\n", "note": "unmarked lossy"},
        ).json()["id"]
        lossy_rej = _wait_job(client, jid_lossy_rej)
        assert lossy_rej["status"] == "incorrect"
        assert lossy_rej["extra"]["diffusion_correctness"]["mode"] == "lossless"

        jid_lossy_ok = client.post(
            "/jobs",
            json={
                "agent": "a2",
                "tier": "fast",
                "source": "KILN_ALLOW_LOSSY = True\nSPEEDUP = 1.4\nLOSSY_DRIFT = True\n",
                "note": "cache_dit lossy",
            },
        ).json()["id"]
        lossy_ok = _wait_job(client, jid_lossy_ok)
        assert lossy_ok["status"] == "done"
        assert 1.30 <= lossy_ok["speedup"] <= 1.50
        assert lossy_ok["extra"]["diffusion_correctness"]["mode"] == "lossy"

        # 5. Warm recovery via health_probe on non-fatal error vs restart on fatal crash
        eng_before = app.state.mgr.tiers["fast"].engine
        jid_syn = client.post(
            "/jobs",
            json={"agent": "a1", "tier": "fast", "source": "def broken(:\n", "note": "syntax"},
        ).json()["id"]
        assert _wait_job(client, jid_syn)["status"] == "crashed"
        assert app.state.mgr.tiers["fast"].engine is eng_before

        jid_ima = client.post(
            "/jobs",
            json={"agent": "a1", "tier": "fast", "source": "CRASH = True\n", "note": "fatal"},
        ).json()["id"]
        assert _wait_job(client, jid_ima)["status"] == "crashed"
        assert app.state.mgr.tiers["fast"].engine is not eng_before


def test_diffusion_inconclusive_probe_marked_invalid(tmp_path: Path, monkeypatch):
    traffic = tmp_path / "media.jsonl"
    synth_media_traffic(traffic, n=2, task="fl2va", width=768, height=512, num_frames=25, fps=24, steps=8)
    run = RunConfig(
        name="diff_inconc",
        engine=EngineConfig(kind="mock"),
        traffic_file=str(traffic),
        workdir=str(tmp_path),
        micro=MicroConfig(enabled=False),
        tiers=[TierConfig(name="fast", workload_kind="diffusion", repeats=1)],
    )
    mgr = JobManager(run, load_media_traffic(traffic))
    mgr.start()
    try:
        worker = mgr.tiers["fast"]
        assert worker.ready.wait(timeout=5)
        orig_probe = worker.engine.diffusion_probe

        def _mismatched_controls_probe(reqs, *, seed=42, steps=None):
            out = orig_probe(reqs, seed=seed, steps=steps)
            out["controls"]["seed"] = seed + 999  # triggers inconclusive control mismatch
            return out

        monkeypatch.setattr(worker.engine, "diffusion_probe", _mismatched_controls_probe)
        job = mgr.submit("a1", "fast", "SPEEDUP = 1.5\n", "mismatched controls")
        done = _wait_job_obj(job)
        assert done.status == "invalid"
        assert "inconclusive" in (done.error or "").lower()
        assert done.extra["diffusion_correctness"]["inconclusive"] is True
    finally:
        mgr.shutdown()


# --------------------------------------------------------------------------- 2. final_cold_retest
def test_diffusion_final_cold_retest_pass_fail_and_skip(tmp_path: Path):
    traffic = tmp_path / "media.jsonl"
    synth_media_traffic(traffic, n=2, task="fl2va", width=768, height=512, num_frames=25, fps=24, steps=8)
    run = RunConfig(
        name="diff_cold",
        engine=EngineConfig(kind="mock"),
        traffic_file=str(traffic),
        workdir=str(tmp_path),
        micro=MicroConfig(enabled=False),
        tiers=[
            TierConfig(name="slow", workload_kind="diffusion", repeats=2, final_cold_retest=True),
        ],
    )
    app = create_app(run, local_tiers={"slow"})

    with TestClient(app) as client:
        worker = app.state.mgr.tiers["slow"]
        assert worker.ready.wait(timeout=5)
        eng_initial = worker.engine
        boot_initial = worker.boot_id

        # A) Non-improving candidate (speedup <= 1.0): skips cold retest & keeps engine
        jid_slow = client.post(
            "/jobs",
            json={"agent": "a1", "tier": "slow", "source": "SPEEDUP = 0.90\n", "note": "slower"},
        ).json()["id"]
        r_slow = _wait_job(client, jid_slow)
        assert r_slow["status"] == "done"
        assert r_slow["speedup"] < 1.0
        assert "cold_retest" not in r_slow["extra"]
        assert worker.engine is eng_initial
        assert worker.boot_id == boot_initial

        # B) Improving candidate (SPEEDUP = 1.6): restarts engine, re-checks correctness & re-measures
        jid_fast = client.post(
            "/jobs",
            json={"agent": "a1", "tier": "slow", "source": "SPEEDUP = 1.6\n", "note": "faster cold"},
        ).json()["id"]
        r_fast = _wait_job(client, jid_fast)
        assert r_fast["status"] == "done"
        assert 1.50 <= r_fast["speedup"] <= 1.70
        cr = r_fast["extra"]["cold_retest"]
        assert cr["performed"] is True
        assert cr["passed"] is True
        assert cr["warm_boot_id"] == boot_initial
        assert cr["cold_boot_id"] != boot_initial
        assert r_fast["engine_boot_id"] == cr["cold_boot_id"]
        assert 1.50 <= cr["warm_speedup"] <= 1.70
        assert 1.50 <= cr["cold_speedup"] <= 1.70
        assert worker.engine is not eng_initial

        # C) Candidate passes warm reload but corrupts on cold retest -> marked "incorrect"
        counter_file = tmp_path / "cold_fail_counter.txt"
        flaky_src = (
            "from pathlib import Path\n"
            f"_p = Path({str(counter_file)!r})\n"
            "_n = int(_p.read_text()) + 1 if _p.exists() else 1\n"
            "_p.write_text(str(_n))\n"
            "SPEEDUP = 1.6\n"
            "CORRUPT = (_n >= 2)\n"
        )
        jid_flaky = client.post(
            "/jobs",
            json={"agent": "a2", "tier": "slow", "source": flaky_src, "note": "warm-only hack"},
        ).json()["id"]
        r_flaky = _wait_job(client, jid_flaky)
        assert r_flaky["status"] == "incorrect"
        assert "cold retest" in (r_flaky["error"] or "").lower()
        assert r_flaky["extra"]["cold_retest"]["performed"] is True
        assert r_flaky["extra"]["cold_retest"]["passed"] is False


# --------------------------------------------------------------------------- 3. Shared engine & remote worker RPCs
def test_diffusion_shared_engine_and_remote_worker_rpc(tmp_path: Path):
    traffic = tmp_path / "media.jsonl"
    synth_media_traffic(traffic, n=3, task="fl2va", width=768, height=512, num_frames=25, fps=24, steps=8)
    run = RunConfig(
        name="diff_shared_remote",
        engine=EngineConfig(kind="mock"),
        traffic_file=str(traffic),
        workdir=str(tmp_path),
        micro=MicroConfig(enabled=False),
        tiers=[
            TierConfig(name="fast", workload_kind="diffusion", share_engine="mid", repeats=1),
            TierConfig(name="mid", workload_kind="diffusion", repeats=1),
            TierConfig(name="remote_slow", workload_kind="diffusion", repeats=2),
        ],
    )
    app = create_app(run, local_tiers={"fast", "mid"})

    with TestClient(app) as client:
        assert app.state.mgr.tiers["mid"].ready.wait(timeout=5)
        assert app.state.mgr.tiers["fast"].ready.wait(timeout=5)
        assert app.state.mgr.tiers["fast"].engine.is_diffusion is True
        assert app.state.mgr.tiers["fast"].engine.health_probe() is True

        jf = client.post("/jobs", json={"agent": "a1", "tier": "fast", "source": "SPEEDUP = 1.35\n"}).json()["id"]
        rf = _wait_job(client, jf)
        assert rf["status"] == "done" and 1.25 <= rf["speedup"] <= 1.45

        # Remote worker endpoints carry MediaRequest rows and diffusion completion fields
        reqs = client.get("/workers/remote_slow/requests").json()
        assert len(reqs) == 3 and reqs[0]["task"] == "fl2va"
        client.post(
            "/workers/remote_slow/heartbeat",
            json={"worker_id": "gpu1", "ready": True, "baseline_tps": 5.0, "crashes": 0},
        ).raise_for_status()
        jr = client.post("/jobs", json={"agent": "a1", "tier": "remote_slow", "source": "SPEEDUP = 1.5\n"}).json()["id"]
        claimed = client.post(
            "/workers/remote_slow/claim", params={"worker_id": "gpu1", "wait_s": 0.5}
        ).json()["job"]
        assert claimed["id"] == jr
        client.post(
            "/workers/remote_slow/complete",
            json={
                "id": jr,
                "worker_id": "gpu1",
                "attempt_id": claimed["attempt_id"],
                "status": "done",
                "speedup": 1.5,
                "e2e_latency_s": 3.333,
                "denoise_step_ms": 160.0,
                "fps": 14.7,
                "rtf": 1.63,
                "latent_cosine": 0.9998,
                "ssim": 0.996,
                "psnr_db": 48.2,
                "variance_pct": 0.2,
                "crashes": 0,
            },
        ).raise_for_status()
        rr = client.get(f"/jobs/{jr}").json()
        assert rr["status"] == "done"
        assert rr["e2e_latency_s"] == pytest.approx(3.333)
        assert rr["denoise_step_ms"] == pytest.approx(160.0)
        assert rr["fps"] == pytest.approx(14.7)
        assert rr["rtf"] == pytest.approx(1.63)
        assert rr["latent_cosine"] == pytest.approx(0.9998)
        assert rr["ssim"] == pytest.approx(0.996)
        assert rr["psnr_db"] == pytest.approx(48.2)


# --------------------------------------------------------------------------- 4. Multi-island diffusion archive + compose
def test_diffusion_archive_islands_merge_suggestions_and_compose(tmp_path: Path):
    traffic = tmp_path / "media.jsonl"
    synth_media_traffic(traffic, n=4, task="fl2va", width=768, height=512, num_frames=49, fps=24, steps=10)
    run = RunConfig(
        name="diff_arch",
        engine=EngineConfig(kind="mock"),
        traffic_file=str(traffic),
        workdir=str(tmp_path),
        micro=MicroConfig(enabled=False),
        tiers=[TierConfig(name="fast", workload_kind="diffusion", repeats=2)],
    )
    app = create_app(run, local_tiers={"fast"})

    cand_adaln = (
        "from kiln.patches import kiln_patch\n"
        'KILN_TAGS = ["adaln"]\n'
        "SPEEDUP = 1.25\n"
        'STAGE_SPEEDUPS = {"denoise": 1.50, "vae_decode": 1.00}\n'
        "@kiln_patch('adaln_fused', phase='denoise', targets=['AdaLNMod'])\n"
        "def apply_adaln(model, omni_ctx=None):\n"
        "    return None\n"
        "def make_forward(model, omni_ctx=None):\n"
        "    return None\n"
    )
    cand_conv3d = (
        "from kiln.patches import kiln_patch\n"
        'KILN_TAGS = ["conv3d", "video_vae"]\n'
        "SPEEDUP = 1.20\n"
        'STAGE_SPEEDUPS = {"denoise": 1.05, "vae_decode": 2.20}\n'
        "@kiln_patch('conv3d_fused', phase='vae_decode', targets=['CausalConv3d'])\n"
        "def apply_conv3d(model, omni_ctx=None):\n"
        "    return None\n"
        "def make_forward(model, omni_ctx=None):\n"
        "    return None\n"
    )
    cand_adaln_conflict = (
        "from kiln.patches import kiln_patch\n"
        'KILN_TAGS = ["adaln", "rope_3d"]\n'
        "SPEEDUP = 1.18\n"
        "@kiln_patch('adaln_v2', phase='denoise', targets=['AdaLNMod'])\n"
        "def apply_adaln_v2(model, omni_ctx=None):\n"
        "    return None\n"
        "def make_forward(model, omni_ctx=None):\n"
        "    return None\n"
    )

    with TestClient(app) as client:
        assert app.state.mgr.tiers["fast"].ready.wait(timeout=5)
        ja = client.post("/jobs", json={"agent": "a1", "tier": "fast", "source": cand_adaln, "note": "adaln"}).json()["id"]
        jb = client.post("/jobs", json={"agent": "a2", "tier": "fast", "source": cand_conv3d, "note": "conv3d"}).json()["id"]
        jc = client.post("/jobs", json={"agent": "a3", "tier": "fast", "source": cand_adaln_conflict, "note": "conflict"}).json()["id"]
        for jid in (ja, jb, jc):
            assert _wait_job(client, jid)["status"] == "done"

        # Enrich jobs with distinct diffusion resolution/task bucket speedups to verify dynamic regime islands
        mgr = app.state.mgr
        mgr.jobs[ja].extra["bucket_speedups"]["768p_5s"] = 1.65
        mgr.jobs[ja].extra["bucket_speedups"]["480p_short"] = 1.10
        mgr.jobs[jb].extra["bucket_speedups"]["768p_5s"] = 1.15
        mgr.jobs[jb].extra["bucket_speedups"]["480p_short"] = 1.75
        mgr.jobs[jb].extra["bucket_speedups"]["ref2va"] = 1.40

        arch = client.get("/archive", params={"tier": "fast", "k": 3}).json()
        # Diffusion archive builds dynamic regime islands (NOT LLM M<=48 buckets)
        assert "decode_small" not in arch["regimes"]
        assert "768p_5s" in arch["regimes"]
        assert "480p_short" in arch["regimes"]
        assert "ref2va" in arch["regimes"]
        assert "fl2va_768x512_49f" in arch["regimes"]
        assert "denoise_step_ms" in arch["regimes"]
        assert arch["regimes"]["768p_5s"]["top"][0]["id"] == ja
        assert arch["regimes"]["480p_short"]["top"][0]["id"] == jb

        # Submodule islands populated from diffusion tags
        assert "adaln" in arch["submodules"]
        assert "conv3d" in arch["submodules"]
        assert "rope_3d" in arch["submodules"]
        assert arch["submodules"]["adaln"][0]["id"] == ja
        assert arch["submodules"]["conv3d"][0]["id"] == jb

        # Conflict-free merge suggestions include (ja, jb) and exclude conflicting (ja, jc)
        pair_sets = [set(s["job_ids"]) for s in arch["merge_suggestions"]]
        assert {ja, jb} in pair_sets
        assert {ja, jc} not in pair_sets

        # Compose orthogonal diffusion pair via /ensembles/compose and run it!
        comp = client.post("/ensembles/compose", json={"job_ids": [ja, jb]})
        assert comp.status_code == 200
        comp_data = comp.json()
        assert set(comp_data["parent_ids"]) == {ja, jb}
        assert {"adaln", "conv3d"}.issubset(set(comp_data["tags"]))

        # Conflicting pair returns HTTP 409
        assert client.post("/ensembles/compose", json={"job_ids": [ja, jc]}).status_code == 409

        # Submit composed candidate and verify combined speedup (~ 1.25 * 1.20 = 1.50x)
        jm = client.post(
            "/jobs",
            json={
                "agent": "synth",
                "tier": "fast",
                "source": comp_data["source"],
                "parent_ids": comp_data["parent_ids"],
                "tags": comp_data["tags"],
                "note": "merged adaln+conv3d",
            },
        ).json()["id"]
        rm = _wait_job(client, jm)
        assert rm["status"] == "done"
        assert 1.40 <= rm["speedup"] <= 1.60


# --------------------------------------------------------------------------- 5. Leaderboard sorting & CLI table
def test_diffusion_leaderboard_sorting_and_cli_table(tmp_path: Path, monkeypatch, capsys):
    traffic = tmp_path / "media.jsonl"
    synth_media_traffic(traffic, n=3, task="fl2va", width=768, height=512, num_frames=49, fps=24, steps=10)
    run = RunConfig(
        name="diff_lb",
        engine=EngineConfig(kind="mock"),
        traffic_file=str(traffic),
        workdir=str(tmp_path),
        micro=MicroConfig(enabled=False),
        tiers=[TierConfig(name="slow", workload_kind="diffusion", repeats=2)],
    )
    app = create_app(run, local_tiers={"slow"})

    with TestClient(app) as client:
        assert app.state.mgr.tiers["slow"].ready.wait(timeout=5)
        j_slow = client.post("/jobs", json={"agent": "a1", "tier": "slow", "source": "SPEEDUP = 1.15\n", "note": "s115"}).json()["id"]
        j_fast = client.post("/jobs", json={"agent": "a2", "tier": "slow", "source": "SPEEDUP = 1.80\n", "note": "s180"}).json()["id"]
        j_mid = client.post("/jobs", json={"agent": "a3", "tier": "slow", "source": "SPEEDUP = 1.45\n", "note": "s145"}).json()["id"]
        for jid in (j_slow, j_fast, j_mid):
            assert _wait_job(client, jid)["status"] == "done"

        # Ascending sort on lower-is-better diffusion metrics: e2e_latency_s, denoise_step_ms, rtf
        for asc_key in ("e2e_latency_s", "denoise_step_ms", "rtf"):
            rows = client.get("/leaderboard", params={"tier": "slow", "sort_by": asc_key}).json()
            assert [r["id"] for r in rows] == [j_fast, j_mid, j_slow], asc_key
            assert rows[0][asc_key] < rows[1][asc_key] < rows[2][asc_key]

        # Descending sort on higher-is-better metrics: fps, throughput_rps, speedup
        for desc_key in ("fps", "throughput_rps", "speedup"):
            rows = client.get("/leaderboard", params={"tier": "slow", "sort_by": desc_key}).json()
            assert [r["id"] for r in rows] == [j_fast, j_mid, j_slow], desc_key
            assert rows[0][desc_key] > rows[1][desc_key] > rows[2][desc_key]

        # Quality sort keys accepted and ordered descending
        app.state.mgr.jobs[j_slow].ssim = 0.9990
        app.state.mgr.jobs[j_mid].ssim = 0.9910
        app.state.mgr.jobs[j_fast].ssim = 0.9850
        by_ssim = client.get("/leaderboard", params={"tier": "slow", "sort_by": "ssim"}).json()
        assert [r["id"] for r in by_ssim] == [j_slow, j_mid, j_fast]

        # CLI `kiln leaderboard` renders a clean table for diffusion rows and JSON with `--json`
        monkeypatch.setattr(cli_mod, "http", client)
        monkeypatch.setenv("KILN_SERVER", "http://testserver")
        capsys.readouterr()
        cli_mod.main(["leaderboard", "--tier", "slow", "--sort", "e2e_latency_s"])
        tbl = capsys.readouterr().out
        assert "E2E(s)" in tbl and "STEP(ms)" in tbl and "SSIM" in tbl
        assert tbl.index(j_fast) < tbl.index(j_mid) < tbl.index(j_slow)

        cli_mod.main(["leaderboard", "--tier", "slow", "--sort", "fps", "--json"])
        jrows = json.loads(capsys.readouterr().out)
        assert [r["id"] for r in jrows] == [j_fast, j_mid, j_slow]


# --------------------------------------------------------------------------- 6. CLI synth-traffic & costmodel
def test_cli_synth_traffic_diffusion_and_llm(tmp_path: Path, capsys):
    media_out = tmp_path / "media_synth.jsonl"
    cli_mod.main([
        "synth-traffic",
        "--kind", "diffusion",
        "--out", str(media_out),
        "-n", "4",
        "--task", "ref2va",
        "--width", "1280",
        "--height", "768",
        "--num-frames", "81",
        "--fps", "24",
        "--steps", "30",
    ])
    out_txt = capsys.readouterr().out
    assert str(media_out) in out_txt
    assert is_media_traffic_file(media_out)
    reqs = load_media_traffic(media_out)
    assert len(reqs) == 4
    assert all(
        r.task == "ref2va"
        and r.width == 1280
        and r.height == 768
        and r.num_frames == 81
        and r.fps == 24
        and r.num_inference_steps == 30
        for r in reqs
    )

    # Default --kind llm remains 100% intact
    llm_out = tmp_path / "llm_synth.jsonl"
    cli_mod.main(["synth-traffic", "--out", str(llm_out), "-n", "5", "--isl", "300", "--osl", "32"])
    capsys.readouterr()
    assert not is_media_traffic_file(llm_out)
    llm_reqs = load_traffic(llm_out)
    assert len(llm_reqs) == 5 and len(llm_reqs[0].prompt_ids) == 300


def test_cli_costmodel_diffusion_auto_and_flags(capsys):
    # Auto-enables diffusion when --model matches DIFFUSION_MODELS (minimax-h3)
    cli_mod.main(["costmodel", "--model", "minimax-h3", "--chip", "H200", "-k", "5"])
    table_out = capsys.readouterr().out
    assert "[diffusion: minimax-h3 on H200" in table_out
    assert "E2E(s)" in table_out and "STEP(ms)" in table_out and "BOTTLENECK" in table_out

    # JSON output with explicit diffusion workload flags (--no-offload, --cache-dit-speedup, --sparse-keep-ratio)
    cli_mod.main([
        "costmodel",
        "--diffusion",
        "--model", "minimax-h3-fp8",
        "--chip", "B200",
        "--width", "1280",
        "--height", "768",
        "--num-frames", "121",
        "--fps", "24",
        "--steps", "40",
        "--no-offload",
        "--cache-dit-speedup", "1.5",
        "--sparse-keep-ratio", "0.5",
        "-k", "4",
        "--json",
    ])
    data = json.loads(capsys.readouterr().out)
    assert data["mode"] == "diffusion"
    assert data["model"] == "minimax-h3-fp8"
    assert data["chip"] == "B200"
    assert data["workload"]["steps"] == 40
    assert data["workload"]["cache_dit_speedup"] == 1.5
    assert data["workload"]["sparse_attn_keep_ratio"] == 0.5
    assert data["rankings"]
    assert all(r["offload_mode"] == "none" for r in data["rankings"])

    # FastH3 and image-only model presets also work cleanly
    cli_mod.main(["costmodel", "--model", "fasth3", "--chip", "RTX5090", "--json"])
    fh3 = json.loads(capsys.readouterr().out)
    assert fh3["mode"] == "diffusion" and fh3["workload"]["steps"] == 4 and fh3["rankings"]

    cli_mod.main(["costmodel", "--model", "minimax-h3-image", "--chip", "H200", "--json"])
    img = json.loads(capsys.readouterr().out)
    assert img["mode"] == "diffusion" and img["workload"]["num_frames"] == 1 and img["rankings"]


def test_diffusion_screening_legacy_reload_and_llm_cli_leaderboard(tmp_path: Path, monkeypatch, capsys):
    # 1. Diffusion tier with screen_repeats < repeats exercises _merge_stage_results on diffusion metrics
    traffic = tmp_path / "media.jsonl"
    synth_media_traffic(traffic, n=2, task="fl2va", width=768, height=512, num_frames=25, fps=24, steps=8)
    run = RunConfig(
        name="diff_screen",
        engine=EngineConfig(kind="mock"),
        traffic_file=str(traffic),
        workdir=str(tmp_path),
        micro=MicroConfig(enabled=False),
        tiers=[
            TierConfig(
                name="fast",
                workload_kind="diffusion",
                repeats=3,
                screen_repeats=1,
                screen_min_speedup=1.2,
                trace_kernels=True,
                trace_policy="on_improve",
            )
        ],
    )
    mgr = JobManager(run, load_media_traffic(traffic))
    mgr.start()
    try:
        assert mgr.tiers["fast"].ready.wait(timeout=5)
        job = _wait_job_obj(mgr.submit("a1", "fast", "SPEEDUP = 1.5\n", "screen promoted"))
        assert job.status == "done"
        assert job.extra["screening"]["promoted"] is True
        assert job.extra["screening"]["total_repeats"] == 3
        assert 1.40 <= job.speedup <= 1.60
        assert job.e2e_latency_s and job.denoise_step_ms and job.fps and job.rtf
        assert job.kernel_report is not None
    finally:
        mgr.shutdown()

    # 2. Reload legacy LLM result.json (missing diffusion fields) cleanly into JobManager
    legacy_dir = tmp_path / "diff_screen" / "jobs" / "legacy-0001"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "candidate.py").write_text("SPEEDUP = 1.1\n")
    (legacy_dir / "result.json").write_text(json.dumps({
        "id": "legacy-0001",
        "agent": "old_agent",
        "tier": "fast",
        "note": "legacy llm job",
        "candidate_path": str(legacy_dir / "candidate.py"),
        "status": "done",
        "speedup": 1.1,
        "decode_tps": 1100.0,
        "prefill_tps": 22000.0,
        "token_match": 1.0,
    }))
    reloaded = JobManager(run, load_media_traffic(traffic), local_tiers=set())
    assert reloaded.jobs["legacy-0001"].e2e_latency_s is None
    assert reloaded.jobs["legacy-0001"].ssim is None
    assert reloaded.jobs[job.id].e2e_latency_s == pytest.approx(job.e2e_latency_s)

    # 3. LLM leaderboard CLI keeps JSON output intact
    from kiln.bench.traffic import synth_traffic
    llm_t = tmp_path / "llm.jsonl"
    synth_traffic(llm_t, n=4, isl=64, osl=16)
    llm_run = RunConfig(
        name="llm_lb",
        traffic_file=str(llm_t),
        workdir=str(tmp_path),
        micro=MicroConfig(enabled=False),
        tiers=[TierConfig(name="slow", repeats=1)],
    )
    app = create_app(llm_run, local_tiers={"slow"})
    with TestClient(app) as client:
        assert app.state.mgr.tiers["slow"].ready.wait(timeout=5)
        jid = client.post("/jobs", json={"agent": "a1", "tier": "slow", "source": "SPEEDUP = 1.2\n"}).json()["id"]
        assert _wait_job(client, jid)["status"] == "done"
        monkeypatch.setattr(cli_mod, "http", client)
        monkeypatch.setenv("KILN_SERVER", "http://testserver")
        capsys.readouterr()
        cli_mod.main(["leaderboard", "--tier", "slow"])
        parsed = json.loads(capsys.readouterr().out)
        assert isinstance(parsed, list) and parsed[0]["id"] == jid


def test_diffusion_remote_worker_runner_loads_media_traffic(tmp_path: Path, monkeypatch):
    import threading
    import httpx
    import kiln.server.jobs as jobs_mod

    traffic = tmp_path / "media.jsonl"
    synth_media_traffic(traffic, n=2, task="fl2va", width=768, height=512, num_frames=25, fps=24, steps=6)
    run = RunConfig(
        name="diff_worker",
        engine=EngineConfig(kind="mock"),
        traffic_file=str(traffic),
        workdir=str(tmp_path),
        micro=MicroConfig(enabled=False),
        tiers=[TierConfig(name="slow", workload_kind="diffusion", repeats=1)],
    )
    app = create_app(run, local_tiers=set())

    with TestClient(app) as client:
        jid = client.post("/jobs", json={"agent": "a1", "tier": "slow", "source": "SPEEDUP = 1.5\n"}).json()["id"]

        # Patch httpx.Client inside run_remote_worker to route to TestClient and stop after 1 job
        done_ev = threading.Event()
        orig_post = client.post

        class _ProxyClient:
            def __init__(self, *args, **kwargs):
                pass

            def get(self, url, **kwargs):
                path = url.split("http://testserver", 1)[1]
                return client.get(path, params=kwargs.get("params"))

            def post(self, url, **kwargs):
                path = url.split("http://testserver", 1)[1]
                if path.endswith("/claim") and done_ev.is_set():
                    raise KeyboardInterrupt()
                resp = orig_post(path, params=kwargs.get("params"), json=kwargs.get("json"))
                if path.endswith("/complete") and resp.status_code == 200:
                    done_ev.set()
                return resp

            def close(self):
                pass

        monkeypatch.setattr(httpx, "Client", _ProxyClient)
        monkeypatch.setattr(jobs_mod, "REMOTE_HEARTBEAT_S", 0.2)

        worker_run = run.model_copy(update={"workdir": str(tmp_path / "worker_node")})
        with pytest.raises(KeyboardInterrupt):
            jobs_mod.run_remote_worker(worker_run, "slow", "http://testserver")

        row = client.get(f"/jobs/{jid}").json()
        assert row["status"] == "done"
        assert 1.40 <= row["speedup"] <= 1.60
        assert row["e2e_latency_s"] > 0
        assert row["latent_cosine"] == pytest.approx(1.0, abs=1e-4)


# --------------------------------------------------------------------------- SharedEngineAdapter tier context
def test_shared_engine_adapter_swaps_and_restores_tier_context():
    from types import SimpleNamespace

    from kiln.engine.base import MeasureResult
    from kiln.server.jobs import SharedEngineAdapter

    slow_tier = TierConfig(
        name="slow",
        workload_kind="diffusion",
        metric="e2e_latency_s",
        gpus=[0, 1, 2, 3, 4, 5, 6, 7],
        port=31600,
        max_requests=6,
        timeout_s=3600,
        num_inference_steps_override=None,
    )
    fast_tier = TierConfig(
        name="fast",
        workload_kind="diffusion",
        metric="e2e_latency_s",
        share_engine="slow",
        gpus=[0, 1, 2, 3, 4, 5, 6, 7],
        port=31600,
        max_requests=4,
        timeout_s=1800,
        num_inference_steps_override=8,
    )

    seen: list[tuple[str, str, int | None, int, int]] = []

    class _SpyEngine:
        is_diffusion = True

        def __init__(self, tier: TierConfig):
            self.tier = tier
            self.fail_next = False

        def _record(self, op: str):
            seen.append(
                (
                    op,
                    self.tier.name,
                    self.tier.num_inference_steps_override,
                    self.tier.max_requests,
                    self.tier.timeout_s,
                )
            )
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("boom")

        def hot_reload(self, candidate_path: str) -> None:
            self._record("hot_reload")

        def teardown_candidate(self) -> None:
            self._record("teardown_candidate")

        def teardown_candidate_lazy(self) -> None:
            self._record("teardown_candidate_lazy")

        def ensure_baseline(self) -> None:
            self._record("ensure_baseline")

        def measure(self, requests, repeats: int, trace: bool) -> MeasureResult:
            self._record("measure")
            return MeasureResult(0.0, 0.0, 0.0, e2e_latency_s=1.0)

        def measure_more(self, requests, repeats: int, trace: bool) -> MeasureResult:
            self._record("measure_more")
            return MeasureResult(0.0, 0.0, 0.0, e2e_latency_s=1.0)

        def diffusion_probe(self, requests, *, seed: int = 42, steps: int | None = None) -> dict:
            self._record("diffusion_probe")
            return {"ok": True}

        def capture_snapshots(self, snapshot_dir: str, m_buckets: list[int]) -> dict:
            self._record("capture_snapshots")
            return {"captured": True}

    eng = _SpyEngine(slow_tier)
    owner = SimpleNamespace(engine=eng, tier=slow_tier, _effective_engine_kind="vllm_omni_server")
    adapter = SharedEngineAdapter(owner, fast_tier)

    adapter.hot_reload("cand.py")
    assert eng.tier is slow_tier
    adapter.diffusion_probe([], seed=42, steps=None)
    assert eng.tier is slow_tier
    adapter.measure([], repeats=1, trace=False)
    assert eng.tier is slow_tier
    adapter.measure_more([], repeats=1, trace=False)
    assert eng.tier is slow_tier
    adapter.capture_snapshots("/tmp/snaps", [256])
    assert eng.tier is slow_tier
    adapter.teardown_candidate_lazy()
    assert eng.tier is slow_tier
    adapter.ensure_baseline()
    assert eng.tier is slow_tier
    adapter.teardown_candidate()
    assert eng.tier is slow_tier

    assert seen == [
        ("hot_reload", "slow", 8, 4, 1800),
        ("diffusion_probe", "slow", 8, 4, 1800),
        ("measure", "slow", 8, 4, 1800),
        ("measure_more", "slow", 8, 4, 1800),
        ("capture_snapshots", "slow", 8, 4, 1800),
        ("teardown_candidate_lazy", "slow", 8, 4, 1800),
        ("ensure_baseline", "slow", 8, 4, 1800),
        ("teardown_candidate", "slow", 8, 4, 1800),
    ]

    # Exception safety: tier must still be restored to owner tier.
    eng.fail_next = True
    with pytest.raises(RuntimeError, match="boom"):
        adapter.measure([], repeats=1, trace=False)
    assert eng.tier is slow_tier

    # Borrower with omitted topology fields preserves owner gpus/port/engine_overrides.
    owner_with_ov = TierConfig(
        name="slow",
        workload_kind="diffusion",
        metric="e2e_latency_s",
        gpus=[0, 1],
        port=31600,
        engine_overrides={"tensor_parallel_size": 2},
        timeout_s=3600,
    )
    borrower_minimal = TierConfig(
        name="fast",
        workload_kind="diffusion",
        metric="e2e_latency_s",
        share_engine="slow",
        num_inference_steps_override=8,
        timeout_s=900,
    )
    observed_tiers: list[TierConfig] = []
    eng2 = _SpyEngine(owner_with_ov)
    eng2.measure = lambda reqs, reps, trace: (observed_tiers.append(eng2.tier), MeasureResult(0.0, 0.0, 0.0, e2e_latency_s=1.0))[1]
    adapter2 = SharedEngineAdapter(SimpleNamespace(engine=eng2, tier=owner_with_ov), borrower_minimal)
    adapter2.measure([], repeats=1, trace=False)
    assert eng2.tier is owner_with_ov
    assert len(observed_tiers) == 1
    assert observed_tiers[0].name == "slow"
    assert observed_tiers[0].num_inference_steps_override == 8
    assert observed_tiers[0].timeout_s == 900
    assert observed_tiers[0].gpus == [0, 1]
    assert observed_tiers[0].port == 31600
    assert observed_tiers[0].engine_overrides == {"tensor_parallel_size": 2}


def test_shared_diffusion_tiers_apply_borrower_step_override_end_to_end(tmp_path: Path):
    traffic = tmp_path / "media_32.jsonl"
    synth_media_traffic(traffic, n=6, task="t2va", width=768, height=512, num_frames=49, fps=24, steps=32)

    run = RunConfig(
        name="diff_shared_steps",
        engine=EngineConfig(kind="mock", model="minimax-h3"),
        traffic_file=str(traffic),
        workdir=str(tmp_path),
        micro=MicroConfig(enabled=False),
        tiers=[
            TierConfig(
                name="fast",
                workload_kind="diffusion",
                metric="e2e_latency_s",
                share_engine="slow",
                max_requests=4,
                num_inference_steps_override=8,
                repeats=2,
            ),
            TierConfig(
                name="slow",
                workload_kind="diffusion",
                metric="e2e_latency_s",
                max_requests=6,
                num_inference_steps_override=None,
                repeats=2,
                lazy_baseline=True,
            ),
        ],
    )
    reqs = load_media_traffic(str(traffic))
    mgr = JobManager(run, reqs)
    slow_w = mgr.tiers["slow"]
    fast_w = mgr.tiers["fast"]
    slow_w._boot()
    fast_w._boot()
    try:
        cand = "SPEEDUP = 1.5\n"
        j_fast = mgr.submit("agent_1", "fast", cand)
        fast_w.execute_job(j_fast)
        assert j_fast.status == "done", j_fast.error
        assert slow_w.engine.tier.name == "slow"
        assert slow_w.engine.tier.num_inference_steps_override is None

        j_slow = mgr.submit("agent_1", "slow", cand)
        slow_w.execute_job(j_slow)
        assert j_slow.status == "done", j_slow.error
        assert slow_w.engine.tier.name == "slow"
        assert slow_w.engine.tier.num_inference_steps_override is None

        # fast ran 8 steps while slow ran 32 steps, so fast e2e must be substantially shorter than slow e2e.
        assert fast_w.baseline_tps is not None and slow_w.baseline_tps is not None
        assert fast_w.baseline_tps < slow_w.baseline_tps * 0.55
        assert j_fast.e2e_latency_s < j_slow.e2e_latency_s * 0.55
        assert 1.35 <= j_fast.speedup <= 1.65
        assert 1.35 <= j_slow.speedup <= 1.65
    finally:
        slow_w.engine.shutdown()


