import time
from pathlib import Path

from kiln.bench.traffic import synth_traffic
from kiln.config import RunConfig
from kiln.costmodel.model import CHIPS, MODELS, Workload, rank
from kiln.server.jobs import JobManager
from kiln.bench.traffic import load_traffic


def _wait(job, timeout=10):
    t0 = time.time()
    while (job.status in ("queued", "running") or job.finished_at is None) and time.time() - t0 < timeout:
        time.sleep(0.05)
    return job


def test_mock_loop(tmp_path: Path):
    traffic = tmp_path / "t.jsonl"
    synth_traffic(traffic, n=8, isl=64, osl=16)
    run = RunConfig(name="t", traffic_file=str(traffic), workdir=str(tmp_path))
    mgr = JobManager(run, load_traffic(traffic))
    mgr.start()

    good = mgr.submit("a1", "fast", "SPEEDUP = 1.10\n", "faster")
    bad = mgr.submit("a1", "fast", "SPEEDUP = 2.0\nCORRUPT = True\n", "wrong")
    crash = mgr.submit("a2", "fast", "CRASH = True\n", "ima")
    slow = mgr.submit("a2", "slow", "SPEEDUP = 1.05\n", "promote")

    assert _wait(good).status == "done" and good.speedup > 1.05
    assert _wait(bad).status == "incorrect"
    assert _wait(crash).status == "crashed"
    assert _wait(slow).status == "done"
    assert mgr.tiers["fast"].crashes == 1
    assert mgr.leaderboard("slow")[0]["id"] == slow.id


def test_costmodel_ranks_something():
    rows = rank(MODELS["qwen3-30b-a3b"], CHIPS["B200"], Workload(isl=4096, osl=512), max_chips=16)
    assert rows and rows[0]["tpm_per_chip"] > 0


def test_costmodel_high_tps_prefers_more_tp():
    m, chip = MODELS["llama-3.1-70b"], CHIPS["H100"]
    lo = rank(m, chip, Workload(decode_tps_sla=20), max_chips=8, k=1)[0]
    hi = rank(m, chip, Workload(decode_tps_sla=120), max_chips=8, k=1)
    assert hi, "a high-TPS SLA should still be feasible at TP8"
    assert hi[0]["decode_batch"] <= lo["decode_batch"]


def test_parse_agentx_export(tmp_path: Path):
    import json
    from kiln.bench.agentx import parse_agentx_export
    p = tmp_path / "profile_export_aiperf.json"
    p.write_text(json.dumps({
        "warmup_metrics": {"total_token_throughput": {"unit": "tokens/sec", "avg": 1.0}},
        "total_token_throughput": {"unit": "tokens/sec", "avg": 80000.0},
        "output_token_throughput": {"unit": "tokens/sec", "avg": 2000.0},
        "active_decode_throughput": {"unit": "tokens/sec", "avg": 280.5},
        "effective_concurrency": {"unit": "requests", "avg": 1.75},
        "request_count": {"unit": "requests", "avg": 24.0},
        "decode_duration": {"unit": "ms", "sum": 95000.0, "count": 24},
        "time_to_first_token": {"unit": "ms", "p50": 540.2},
        "benchmark_duration": {"unit": "sec", "avg": 180.5},
        "inter_token_latency": {"unit": "ms", "avg": 9.0, "p50": 8.0, "p90": 12.5},
        "error_summary": [],
        "was_cancelled": False,
        "submission_valid": True,
    }))
    r = parse_agentx_export(p, num_gpus=4)
    assert r.total_tput_per_gpu == 20000.0
    assert r.itl_p90_ms == 12.5 and abs(r.interactivity_p90 - 80.0) < 1e-9
    assert r.active_decode_tps == 280.5
    assert r.effective_concurrency == 1.75
    assert r.request_count == 24
    assert r.decode_duration_sum_ms == 95000.0
    assert r.ttft_p50_ms == 540.2
    assert r.benchmark_duration_s == 180.5
    assert r.error_count == 0
    assert r.was_cancelled is False
    assert r.submission_valid is True


def test_dsv41_h20_config_and_costmodel():
    run = RunConfig.load("configs/dsv41_flash_h20.yaml")
    assert run.engine.tensor_parallel_size == 8
    assert run.engine.extra_args["engram_config"] == {"cpu_offload": False}
    assert "agy" in run.agents.command and "{model}" in run.agents.command
    assert "{prompt}" in run.agents.command
    assert run.agents.models == [
        "gemini-4-neon-high",
        "gemini-4-neon-high",
        "gemini-4-carbon-high",
        "claude-opus-5-5-high",
    ]
    resolved_models = [run.agents.resolve_slot_command(i)[1] for i in range(4)]
    assert resolved_models == run.agents.models
    assert run.client_url == "http://127.0.0.1:8765"
    fast, slow = run.tiers
    assert fast.max_requests == 16 and fast.num_layers is None
    assert fast.engine_kind == "vllm_offline"
    assert slow.engine_kind == "vllm_server"

    rows = rank(MODELS["deepseek4.1-flash"], CHIPS["h20-3e"],
                Workload(isl=8192, osl=1024, ttft_sla_s=3.0, decode_tps_sla=30), max_chips=16)
    assert rows, "8x or 16x H20-3e should fit DeepSeek-V4.1-Flash (~510 GB)"
    assert all(r["n"] >= 8 for r in rows), "4x H20-3e (564 GB) should be pruned for ~510 GB checkpoint"


def test_submodule_forward_snapshot_restore():
    import types
    from kiln.engine.vllm_ext import _restore_forwards, _snapshot_forwards

    class FakeMLP:
        def forward(self, x):
            return x + 1

    class FakeModel:
        def __init__(self):
            self.mlp = FakeMLP()

        def named_modules(self):
            yield "", self
            yield "mlp", self.mlp

        def forward(self, x):
            return self.mlp.forward(x)

    m = FakeModel()
    assert m.forward(10) == 11
    snap = _snapshot_forwards(m)

    # Simulate an agent patching both model.forward and a child submodule without defining restore()
    m.mlp.forward = types.MethodType(lambda self, x: x * 100, m.mlp)
    m.forward = types.MethodType(lambda self, x: self.mlp.forward(x) + 5, m)
    assert m.forward(10) == 1005

    _restore_forwards(snap)
    assert "forward" not in m.mlp.__dict__
    assert "forward" not in m.__dict__
    assert m.forward(10) == 11


def test_warm_recovery_vs_fatal_restart(tmp_path: Path):
    traffic = tmp_path / "t.jsonl"
    synth_traffic(traffic, n=8, isl=64, osl=16)
    run = RunConfig(name="warm", traffic_file=str(traffic), workdir=str(tmp_path))
    mgr = JobManager(run, load_traffic(traffic), local_tiers={"fast"})
    mgr.start()
    mgr.tiers["fast"].ready.wait(timeout=5)
    eng_initial = mgr.tiers["fast"].engine

    # SyntaxError in candidate should fail job, increment crashes, but keep warm engine alive
    syntax_bad = mgr.submit("a1", "fast", "def broken(:\n", "typo")
    assert _wait(syntax_bad).status == "crashed"
    assert mgr.tiers["fast"].crashes == 1
    assert mgr.tiers["fast"].engine is eng_initial

    # Fatal IMA error must replace the engine instance
    ima = mgr.submit("a1", "fast", "CRASH = True\n", "ima")
    assert _wait(ima).status == "crashed"
    assert mgr.tiers["fast"].crashes == 2
    assert mgr.tiers["fast"].engine is not eng_initial


def test_two_node_remote_worker_endpoints(tmp_path: Path):
    from fastapi.testclient import TestClient
    from kiln.server.app import create_app

    traffic = tmp_path / "t.jsonl"
    synth_traffic(traffic, n=6, isl=32, osl=8)
    run = RunConfig(name="twonode", traffic_file=str(traffic), workdir=str(tmp_path))
    # Node 0 only boots 'fast' locally; 'slow' is served by Node 1 over HTTP
    app = create_app(run, local_tiers={"fast"})
    with TestClient(app) as c:
        st = c.get("/status").json()
        modes = {t["tier"]: t["mode"] for t in st["tiers"]}
        assert modes == {"fast": "local", "slow": "remote"}

        # Node 1 fetches traffic & registers heartbeat
        reqs = c.get("/workers/slow/requests").json()
        assert len(reqs) == 6
        c.post("/workers/slow/heartbeat",
               json={"worker_id": "node1", "ready": True,
                     "baseline_tps": 1000.0, "crashes": 0}).raise_for_status()

        # Agent submits slow-tier candidate to Node 0
        jid = c.post("/jobs", json={"agent": "codex_1", "tier": "slow",
                                    "source": "SPEEDUP = 1.12\n", "note": "fused mla"}).json()["id"]

        # Node 1 claims, evaluates, and completes over HTTP without shared filesystem
        claimed = c.post("/workers/slow/claim",
                         params={"worker_id": "node1", "wait_s": 0.5}).json()["job"]
        assert claimed["id"] == jid and "SPEEDUP = 1.12" in claimed["source"]
        c.post("/workers/slow/complete", json={
            "id": jid, "worker_id": "node1", "attempt_id": claimed["attempt_id"],
            "status": "done", "speedup": 1.12, "decode_tps": 1120.0,
            "prefill_tps": 22400.0, "variance_pct": 0.15, "token_match": 1.0, "crashes": 0,
        }).raise_for_status()

        lb = c.get("/leaderboard", params={"tier": "slow"}).json()
        assert lb and lb[0]["id"] == jid and lb[0]["speedup"] == 1.12
        assert app.state.mgr.tiers["fast"].ready.wait(timeout=5)


def test_single_node_configs_load():
    r1 = RunConfig.load("configs/dsv41_flash_h20_1node.yaml")
    assert r1.engine.kind == "vllm_server" and r1.engine.tensor_parallel_size == 8
    f1, s1 = r1.tiers
    assert f1.share_engine == "slow" and f1.agentx is None and f1.max_requests == 16
    assert s1.engine_kind == "vllm_server" and s1.agentx is not None

    r2 = RunConfig.load("configs/dsv41_flash_h20_1node_tp4.yaml")
    assert r2.engine.tensor_parallel_size == 4
    assert r2.engine.extra_args["engram_config"] == {"cpu_offload": True}
    f2, s2 = r2.tiers
    assert f2.gpus == [0, 1, 2, 3] and s2.gpus == [4, 5, 6, 7]


def test_shared_engine_single_node_loop(tmp_path: Path):
    traffic = tmp_path / "t.jsonl"
    synth_traffic(traffic, n=8, isl=64, osl=16)
    run = RunConfig.load("configs/mock.yaml")
    run.name = "shared1node"
    run.traffic_file = str(traffic)
    run.workdir = str(tmp_path)
    run.tiers[0].share_engine = "slow"
    run.tiers[0].max_requests = 4

    mgr = JobManager(run, load_traffic(traffic))
    mgr.start()
    assert mgr.tiers["fast"].ready.wait(timeout=5)
    assert mgr.tiers["slow"].ready.wait(timeout=5)
    assert mgr.tiers["fast"].stats()["mode"] == "shared:slow"

    # Only one underlying engine instance should be created
    owner_eng_initial = mgr.tiers["slow"].engine
    assert mgr.tiers["fast"].engine.owner.engine is owner_eng_initial

    good_fast = mgr.submit("a1", "fast", "SPEEDUP = 1.15\n", "fast ok")
    bad_fast = mgr.submit("a1", "fast", "SPEEDUP = 2.0\nCORRUPT = True\n", "fast bad")
    good_slow = mgr.submit("a2", "slow", "SPEEDUP = 1.07\n", "slow ok")

    assert _wait(good_fast).status == "done" and good_fast.speedup > 1.10
    assert _wait(bad_fast).status == "incorrect"
    assert _wait(good_slow).status == "done" and good_slow.speedup > 1.03

    # Fatal crash on fast tier must restart the shared owning engine cleanly
    crash = mgr.submit("a1", "fast", "CRASH = True\n", "fatal ima")
    assert _wait(crash).status == "crashed"
    assert mgr.tiers["slow"].engine is not None
    assert mgr.tiers["slow"].engine is not owner_eng_initial

    after = mgr.submit("a2", "slow", "SPEEDUP = 1.09\n", "after recovery")
    assert _wait(after).status == "done" and after.speedup > 1.05


def test_vllm_server_measure_requests_fallback():
    import json
    import httpx
    from kiln.bench.traffic import Request
    from kiln.config import EngineConfig, TierConfig
    from kiln.engine.vllm_server import VLLMServerEngine

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/reset_prefix_cache":
            return httpx.Response(200, json={"success": True})
        if request.url.path == "/v1/completions":
            body = json.loads(request.content.decode())
            max_tok = int(body["max_tokens"])
            return httpx.Response(200, json={
                "choices": [{"token_ids": list(range(max_tok))}],
                "usage": {"completion_tokens": max_tok},
            })
        return httpx.Response(404)

    cfg = EngineConfig(kind="vllm_server", model="dummy-model", tensor_parallel_size=8)
    tier = TierConfig(name="fast", share_engine="slow", agentx=None, repeats=2, trace_kernels=False)
    eng = VLLMServerEngine(cfg, tier)
    eng.http = httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)

    reqs = [Request(prompt_ids=[1, 2, 3, 4], output_len=8) for _ in range(4)]
    res = eng.measure(reqs, repeats=2, trace=False)
    assert res.decode_tps > 0 and res.prefill_tps > 0
    assert len(res.runs_decode_tps) == 2


def test_engine_factory_vllm_offline_and_server():
    from kiln.config import EngineConfig, TierConfig
    from kiln.engine import make_engine
    from kiln.engine.vllm_offline import VLLMOfflineEngine
    from kiln.engine.vllm_server import VLLMServerEngine

    tier = TierConfig(name="fast")
    assert isinstance(make_engine(EngineConfig(kind="vllm_offline"), tier), VLLMOfflineEngine)
    assert isinstance(make_engine(EngineConfig(kind="vllm"), tier), VLLMOfflineEngine)
    assert isinstance(make_engine(EngineConfig(kind="vllm_server"), tier), VLLMServerEngine)


def test_ergo_b300_and_h20_3e_configs_and_costmodel(tmp_path: Path):
    import json
    from kiln.agents.launcher import _validate_offline_model_paths
    from kiln.costmodel.probe import HardwareProfile
    from kiln.engine.vllm_server import _cli_args

    b300 = RunConfig.load("configs/ergo_b300.yaml")
    h20 = RunConfig.load("configs/ergo_h20_3e.yaml")

    assert b300.engine.kind == "vllm_server"
    assert b300.engine.model == "Amazon-FMR/Ergo"
    assert b300.engine.tensor_parallel_size == 8
    assert b300.engine.max_model_len == 1048576
    assert b300.resolve_hw_profile() == Path("profiles/b300_hw_profile.json")
    assert b300.engine.env["VLLM_USE_RUST_FRONTEND"] == "1"
    assert b300.engine.env["VLLM_ENABLE_GEMM_RS"] == "1"
    assert b300.engine.env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert "gpu_memory_utilization" not in b300.engine.extra_args
    assert b300.tiers[0].share_engine == "slow"
    assert b300.tiers[1].trace_kernels is True and b300.tiers[1].lazy_baseline is True
    assert b300.agents.num_agents == 5
    for i in range(b300.agents.num_agents):
        assert b300.agents.resolve_slot(i).argv

    b300_argv = _cli_args(b300.engine.extra_args)
    skip_idx = b300_argv.index("--kv-cache-dtype-skip-layers")
    assert b300_argv[skip_idx + 1] == "sliding_window"
    assert "--draft-kv-pool" in b300_argv
    assert "--enable-batch-sharded-sampling" in b300_argv
    spec_idx = b300_argv.index("--speculative-config")
    assert json.loads(b300_argv[spec_idx + 1])["model"] == "Amazon-FMR/Ergo-dspark"
    attn_idx = b300_argv.index("--attention-config")
    assert json.loads(b300_argv[attn_idx + 1])["use_trtllm_attention"] is True

    assert h20.engine.kind == "vllm_server"
    assert h20.engine.model == "Amazon-FMR/Ergo"
    assert h20.engine.tensor_parallel_size == 8
    assert h20.resolve_hw_profile() == Path("profiles/h20_3e_hw_profile.json")
    assert h20.engine.extra_args["moe_backend"] == "marlin"
    assert h20.engine.extra_args["all2all_backend"] == "allgather_reducescatter"
    assert "attention_config" not in h20.engine.extra_args
    assert h20.engine.env["VLLM_ALLREDUCE_USE_SYMM_MEM"] == "0"
    assert h20.engine.env["NCCL_CUMEM_ENABLE"] == "1"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in h20.engine.env
    assert h20.tiers[0].share_engine == "slow"
    assert h20.tiers[1].trace_kernels is True and h20.tiers[1].lazy_baseline is True
    for i in range(h20.agents.num_agents):
        assert h20.agents.resolve_slot(i).argv

    # Offline path validation should check both engine.model and speculative_config.model
    errs = _validate_offline_model_paths(
        b300, env={"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(tmp_path / "empty_hf")}
    )
    assert any("Amazon-FMR/Ergo'" in e for e in errs)
    assert any("Amazon-FMR/Ergo-dspark" in e for e in errs)
    (tmp_path / "ok_hf" / "models--Amazon-FMR--Ergo").mkdir(parents=True)
    (tmp_path / "ok_hf" / "models--Amazon-FMR--Ergo-dspark").mkdir(parents=True)
    assert _validate_offline_model_paths(
        b300, env={"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(tmp_path / "ok_hf")}
    ) == []

    # Costmodel rankings for Ergo / Argo on B300 and H20-3e measured profiles
    assert MODELS["argo"] is MODELS["ergo"]
    assert MODELS["amazon-ergo"] is MODELS["ergo"]
    b300_chip = HardwareProfile.load("profiles/b300_hw_profile.json").to_chip_spec()
    h20_chip = HardwareProfile.load("profiles/h20_3e_hw_profile.json").to_chip_spec()

    b300_rows = rank(MODELS["ergo"], b300_chip, Workload(isl=8192, osl=1024, ttft_sla_s=1.5, decode_tps_sla=40), max_chips=8)
    assert b300_rows and any(r["n"] == 8 for r in b300_rows)

    h20_rows = rank(MODELS["argo"], h20_chip, Workload(isl=8192, osl=1024, ttft_sla_s=5.0, decode_tps_sla=20), max_chips=8)
    assert h20_rows and all(r["n"] == 8 for r in h20_rows)


def test_vllm_server_start_merges_engine_and_tier_env(monkeypatch, tmp_path: Path):
    from types import SimpleNamespace
    import kiln.engine.vllm_server as vs
    from kiln.config import EngineConfig, TierConfig

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KILN_EXT_CACHE_ROOT", str(tmp_path / "ext_cache"))
    captured: dict = {}

    class _FakeProc:
        returncode = 0
        def poll(self):
            return None

    def fake_popen(cmd, env=None, stdout=None, stderr=None, start_new_session=False):
        captured["cmd"] = cmd
        captured["env"] = dict(env or {})
        return _FakeProc()

    monkeypatch.setattr(vs.subprocess, "Popen", fake_popen)

    cfg = EngineConfig(
        kind="vllm_server",
        model="Amazon-FMR/Ergo",
        tensor_parallel_size=8,
        env={
            "VLLM_USE_RUST_FRONTEND": "1",
            "VLLM_ENABLE_GEMM_RS": "1",
            "VLLM_SERVER_DEV_MODE": "0",
            "CUSTOM_OVERRIDE": "from_engine",
        },
        extra_args={"kv_cache_dtype_skip_layers": ["sliding_window"]},
    )
    tier = TierConfig(
        name="slow",
        engine_kind="vllm_server",
        port=18200,
        env={"CUSTOM_OVERRIDE": "from_tier", "TIER_ONLY": "yes"},
    )
    eng = vs.VLLMServerEngine(cfg, tier)
    monkeypatch.setattr(eng.http, "get", lambda *a, **kw: SimpleNamespace(status_code=200))
    monkeypatch.setattr(eng, "_rpc", lambda *a, **kw: [{"ok": True}])

    eng.start()
    assert captured["env"]["VLLM_USE_RUST_FRONTEND"] == "1"
    assert captured["env"]["VLLM_ENABLE_GEMM_RS"] == "1"
    assert captured["env"]["CUSTOM_OVERRIDE"] == "from_tier"
    assert captured["env"]["TIER_ONLY"] == "yes"
    # Kiln mandatory overrides must remain intact
    assert captured["env"]["VLLM_SERVER_DEV_MODE"] == "1"
    assert captured["env"]["VLLM_DISABLE_COMPILE_CACHE"] == "1"
    idx = captured["cmd"].index("--kv-cache-dtype-skip-layers")
    assert captured["cmd"][idx + 1] == "sliding_window"


def test_inkling2_mini_h20_3e_sglang_config_and_costmodel(tmp_path: Path):
    from kiln.agents.launcher import _validate_offline_model_paths
    from kiln.costmodel.model import prune, search_space
    from kiln.costmodel.probe import HardwareProfile
    from kiln.engine.sglang_server import SGLangServerEngine, _sglang_cli_args

    cfg = RunConfig.load("configs/inkling2_mini_h20_3e_sglang.yaml")

    assert cfg.engine.kind == "sglang_server"
    assert cfg.engine.model == "thinkingmachines/Inkling-2-Mini"
    assert cfg.engine.tensor_parallel_size == 4
    assert cfg.engine.max_model_len == 1048576
    assert cfg.engine.env["NCCL_CUMEM_ENABLE"] == "1"
    assert cfg.resolve_hw_profile() == Path("profiles/h20_3e_hw_profile.json")
    assert cfg.tiers[0].gpus == [0, 1, 2, 3]
    assert cfg.tiers[1].gpus == [4, 5, 6, 7]
    assert cfg.tiers[0].share_engine is None
    assert cfg.tiers[1].lazy_baseline is True
    assert cfg.tiers[1].idle_auto_promote_from == "fast"
    assert cfg.agents.num_agents == 5
    for i in range(cfg.agents.num_agents):
        assert cfg.agents.resolve_slot(i).argv

    argv = _sglang_cli_args(cfg.engine.extra_args)
    for flag, val in (
        ("--ep-size", "4"),
        ("--attention-backend", "fa4"),
        ("--bf16-gemm-backend", "torch"),
        ("--speculative-algorithm", "DSPARK"),
        ("--speculative-num-draft-tokens", "8"),
        ("--reasoning-parser", "inkling"),
        ("--tool-call-parser", "inkling2"),
    ):
        idx = argv.index(flag)
        assert argv[idx + 1] == val
    assert "--enable-cache-report" in argv

    eng = SGLangServerEngine(cfg.engine, cfg.tiers[0])
    assert eng._spec_draft_gamma() == 7

    errs = _validate_offline_model_paths(
        cfg, env={"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(tmp_path / "empty_hf")}
    )
    assert any("thinkingmachines/Inkling-2-Mini" in e for e in errs)
    (tmp_path / "ok_hf" / "models--thinkingmachines--Inkling-2-Mini").mkdir(parents=True)
    assert _validate_offline_model_paths(
        cfg, env={"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(tmp_path / "ok_hf")}
    ) == []

    assert MODELS["inkling-2-mini"] is MODELS["inkling2-mini"]
    assert MODELS["inkling2_mini"] is MODELS["inkling2-mini"]
    h20_chip = HardwareProfile.load("profiles/h20_3e_hw_profile.json").to_chip_spec()
    m = MODELS["inkling2-mini"]
    admissible = [c for c in search_space(m, 8) if not prune(m, c, h20_chip)]
    assert {(c.attn_tp, c.attn_dp, c.moe_tp, c.moe_ep) for c in admissible} == {
        (1, 1, 1, 1),
        (2, 1, 1, 2),
        (4, 1, 1, 4),
        (8, 1, 1, 8),
    }

    rows = rank(
        m,
        h20_chip,
        Workload(isl=113280, osl=1024, cache_hit=0.75, ttft_sla_s=5.0, decode_tps_sla=30),
        max_chips=8,
    )
    assert {r["n"] for r in rows} == {2, 4, 8}


def test_qwen4_35b_a3b_h20_3e_and_b300_sglang_configs_and_costmodel(tmp_path: Path):
    from kiln.agents.launcher import _validate_offline_model_paths
    from kiln.costmodel.model import prune, search_space
    from kiln.costmodel.probe import HardwareProfile
    from kiln.engine.sglang_server import SGLangServerEngine, _sglang_cli_args

    h20 = RunConfig.load("configs/qwen4_35b_a3b_h20_3e_sglang.yaml")
    b300 = RunConfig.load("configs/qwen4_35b_a3b_b300_sglang.yaml")

    assert h20.engine.kind == "sglang_server"
    assert h20.engine.model == "Qwen/Qwen4-35B-A3B-FP8"
    assert h20.engine.tensor_parallel_size == 4
    assert h20.engine.max_model_len == 1048576
    assert h20.engine.env["NCCL_CUMEM_ENABLE"] == "1"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in h20.engine.env
    assert h20.resolve_hw_profile() == Path("profiles/h20_3e_hw_profile.json")
    assert h20.tiers[0].gpus == [0, 1, 2, 3]
    assert h20.tiers[1].gpus == [4, 5, 6, 7]
    assert h20.tiers[0].share_engine is None
    assert h20.tiers[1].lazy_baseline is True
    assert h20.tiers[1].idle_auto_promote_from == "fast"
    assert h20.tiers[1].idle_auto_promote_require_certified is True
    assert h20.agents.num_agents == 5
    for i in range(h20.agents.num_agents):
        assert h20.agents.resolve_slot(i).argv

    assert b300.engine.kind == "sglang_server"
    assert b300.engine.model == "RadixArk/Qwen4-35B-A3B-NVFP4"
    assert b300.engine.tensor_parallel_size == 2
    assert b300.engine.max_model_len == 1048576
    assert b300.engine.env["NCCL_CUMEM_ENABLE"] == "1"
    assert b300.engine.env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert b300.resolve_hw_profile() == Path("profiles/b300_hw_profile.json")
    assert b300.tiers[0].gpus == [0, 1]
    assert b300.tiers[1].gpus == [2, 3]
    assert b300.tiers[0].share_engine is None
    assert b300.tiers[1].lazy_baseline is True
    assert b300.tiers[1].idle_auto_promote_from == "fast"
    assert b300.tiers[1].idle_auto_promote_require_certified is True
    assert b300.agents.num_agents == 5
    for i in range(b300.agents.num_agents):
        assert b300.agents.resolve_slot(i).argv

    common_kv_flags = (
        ("--qsa-indexer-dtype", "fp8_e4m3"),
        ("--linear-attn-prefill-backend", "flashinfer"),
        ("--linear-attn-decode-backend", "flashinfer"),
        ("--mamba-ssm-dtype", "bfloat16"),
        ("--speculative-algorithm", "NEXTN"),
        ("--speculative-num-steps", "3"),
        ("--speculative-eagle-topk", "1"),
        ("--speculative-num-draft-tokens", "4"),
        ("--reasoning-parser", "qwen4"),
        ("--tool-call-parser", "qwen4"),
    )
    for cfg, ep_val in ((h20, "4"), (b300, "2")):
        argv = _sglang_cli_args(cfg.engine.extra_args)
        assert "--trust-remote-code" in argv
        assert "--no-ple-offload-embedding" in argv
        assert "--enable-cache-report" in argv
        ep_idx = argv.index("--ep-size")
        assert argv[ep_idx + 1] == ep_val
        for flag, val in common_kv_flags:
            idx = argv.index(flag)
            assert argv[idx + 1] == val
        eng = SGLangServerEngine(cfg.engine, cfg.tiers[0])
        assert eng._spec_draft_gamma() == 3

    for cfg, repo_id, cache_dir in (
        (h20, "Qwen/Qwen4-35B-A3B-FP8", "models--Qwen--Qwen4-35B-A3B-FP8"),
        (b300, "RadixArk/Qwen4-35B-A3B-NVFP4", "models--RadixArk--Qwen4-35B-A3B-NVFP4"),
    ):
        errs = _validate_offline_model_paths(
            cfg, env={"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(tmp_path / "empty_hf")}
        )
        assert any(repo_id in e for e in errs)
        (tmp_path / "ok_hf" / cache_dir).mkdir(parents=True, exist_ok=True)
        assert _validate_offline_model_paths(
            cfg, env={"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(tmp_path / "ok_hf")}
        ) == []

    assert MODELS["qwen4_35b_a3b"] is MODELS["qwen4-35b-a3b"]
    assert MODELS["qwen4-35b-a3b-fp8"] is MODELS["qwen4-35b-a3b"]

    h20_chip = HardwareProfile.load("profiles/h20_3e_hw_profile.json").to_chip_spec()
    b300_chip = HardwareProfile.load("profiles/b300_hw_profile.json").to_chip_spec()

    m_fp8 = MODELS["qwen4-35b-a3b"]
    h20_admissible = [c for c in search_space(m_fp8, 8) if not prune(m_fp8, c, h20_chip)]
    assert (4, 1, 1, 4) in {(c.attn_tp, c.attn_dp, c.moe_tp, c.moe_ep) for c in h20_admissible}
    h20_rows = rank(
        m_fp8,
        h20_chip,
        Workload(isl=113280, osl=1024, cache_hit=0.75, ttft_sla_s=5.0, decode_tps_sla=30),
        max_chips=8,
    )
    assert h20_rows and any(r["n"] == 4 for r in h20_rows)

    m_nvfp4 = MODELS["qwen4-35b-a3b-nvfp4"]
    b300_admissible = [c for c in search_space(m_nvfp4, 8) if not prune(m_nvfp4, c, b300_chip)]
    assert {(c.attn_tp, c.attn_dp, c.moe_tp, c.moe_ep) for c in b300_admissible} == {
        (1, 1, 1, 1),
        (2, 1, 1, 2),
        (4, 1, 1, 4),
        (8, 1, 1, 8),
    }
    b300_rows = rank(
        m_nvfp4,
        b300_chip,
        Workload(isl=113280, osl=1024, cache_hit=0.75, ttft_sla_s=2.0, decode_tps_sla=40),
        max_chips=8,
    )
    assert b300_rows and any(r["n"] == 2 for r in b300_rows)



