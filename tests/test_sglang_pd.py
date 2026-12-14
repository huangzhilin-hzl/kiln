from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import httpx
import pytest

from kiln.bench.agentx import AgentXResult
from kiln.bench.traffic import Request
from kiln.config import EngineConfig, PDClusterConfig, PDNodeConfig, RunConfig, TierConfig
from kiln.engine import make_engine
from kiln.engine.sglang_ext import decode_rpc
from kiln.engine.sglang_pd import (
    SGLangPDServerEngine,
    build_router_cmd,
    validate_sglang_pd_args,
)


def test_pd_config_yaml_and_pd_node_cli_dry_run(capsys):
    import kiln.cli as cli_mod

    cfg_path = "configs/dsv41_flash_h20_sglang_pd.yaml"
    run = RunConfig.load(cfg_path)
    assert [t.name for t in run.tiers] == ["fast_prefill", "fast_decode", "slow"]
    slow = run.tiers[2]
    assert slow.engine_kind == "sglang_pd_server"
    assert slow.pd is not None and slow.pd.transfer_backend == "mooncake"
    assert slow.pd.router_policy == "round_robin"

    eng = make_engine(run.engine, slow)
    assert isinstance(eng, SGLangPDServerEngine)
    assert eng.total_gpus == 16  # 1P (8 GPUs) + 1D (8 GPUs)
    assert eng.prefill_urls == ["http://kiln-prefill:31401"]
    assert eng.decode_urls == ["http://kiln-decode:31402"]

    cli_mod.main(["pd-node", "-c", cfg_path, "--role", "prefill", "--host", "0.0.0.0", "--dry-run"])
    p_spec = json.loads(capsys.readouterr().out)
    assert p_spec["role"] == "prefill"
    assert "--disaggregation-mode" in p_spec["cmd"]
    idx = p_spec["cmd"].index("--disaggregation-mode")
    assert p_spec["cmd"][idx + 1] == "prefill"
    assert p_spec["cmd"][p_spec["cmd"].index("--port") + 1] == "31401"
    assert p_spec["cmd"][p_spec["cmd"].index("--disaggregation-bootstrap-port") + 1] == "8998"
    assert p_spec["env_overrides"]["KILN_SGLANG_HOOK"] == "1"
    assert p_spec["env_overrides"]["KILN_PD_ROLE"] == "prefill"

    cli_mod.main(["pd-node", "-c", cfg_path, "--role", "decode", "--host", "0.0.0.0", "--dry-run"])
    d_spec = json.loads(capsys.readouterr().out)
    idx_d = d_spec["cmd"].index("--disaggregation-mode")
    assert d_spec["cmd"][idx_d + 1] == "decode"
    assert d_spec["cmd"][d_spec["cmd"].index("--port") + 1] == "31402"
    assert d_spec["env_overrides"]["KILN_PD_ROLE"] == "decode"


def test_deepseek_v41_pd_validation_and_router_cmd():
    base_p = {"tp_size": 8, "speculative_algorithm": "DSPARK", "speculative_dspark_block_size": 5}
    base_d = {"tp_size": 8, "speculative_algorithm": "DSPARK", "speculative_dspark_block_size": 5}
    validate_sglang_pd_args("/models/DeepSeek-V4.1-Flash", "mooncake", [base_p], [base_d])
    validate_sglang_pd_args("/models/DeepSeek-V4.1-Flash", "mooncake_tcp", [base_p], [base_d])

    # Non-mooncake backend with DSpark PD must fail
    with pytest.raises(ValueError, match="mooncake"):
        validate_sglang_pd_args("/models/DeepSeek-V4.1-Flash", "nixl", [base_p], [base_d])

    # Asymmetric DSpark enablement across P and D must fail
    with pytest.raises(ValueError, match="both prefill and decode"):
        validate_sglang_pd_args("/models/DeepSeek-V4.1-Flash", "mooncake", [{"tp_size": 8}], [base_d])

    # Mismatched block size or TP size must fail
    with pytest.raises(ValueError, match="block_size"):
        validate_sglang_pd_args(
            "/models/DeepSeek-V4.1-Flash",
            "mooncake",
            [base_p],
            [{**base_d, "speculative_dspark_block_size": 3}],
        )

    # Decode radix cache + speculative decoding must fail
    with pytest.raises(ValueError, match="disaggregation_decode_enable_radix_cache"):
        validate_sglang_pd_args(
            "/models/DeepSeek-V4.1-Flash",
            "mooncake",
            [base_p],
            [{**base_d, "disaggregation_decode_enable_radix_cache": True}],
        )

    # Encoder SWA bounded replay or trtllm dsv4 backend must fail
    with pytest.raises(ValueError, match="enable-encoder-swa-bounded-replay"):
        validate_sglang_pd_args(
            "/models/DeepSeek-V4.1-Flash",
            "mooncake",
            [{**base_p, "enable_encoder_swa_bounded_replay": True}],
            [base_d],
        )

    pd = PDClusterConfig(
        transfer_backend="mooncake",
        prefill=[PDNodeConfig(url="http://10.0.0.1:30000", bootstrap_port=8998)],
        decode=[PDNodeConfig(url="http://10.0.0.2:30000")],
        router_policy="cache_aware",
        router_command="sglang-router",
    )
    rcmd = build_router_cmd(pd, ["http://10.0.0.1:30000"], ["http://10.0.0.2:30000"], "0.0.0.0", 30080)
    assert rcmd == [
        "sglang-router",
        "--pd-disaggregation",
        "--host", "0.0.0.0",
        "--port", "30080",
        "--prefill", "http://10.0.0.1:30000", "8998",
        "--decode", "http://10.0.0.2:30000",
        "--policy", "cache_aware",
    ]


def test_sglang_pd_server_engine_broadcast_rollback_and_agentx(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lock = threading.Lock()
    rpcs_by_host: dict[str, list[dict]] = {}
    flushes_by_host: dict[str, int] = {}
    router_generates: list[dict] = []
    fail_host: dict[str, bool] = {"d2": False}

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/update_weights_from_disk":
            assert host in ("p1", "p2", "d1", "d2")  # never sent to router!
            rpc = decode_rpc(json.loads(request.content.decode())["model_path"])
            assert rpc is not None
            with lock:
                rpcs_by_host.setdefault(host, []).append(rpc)
            if rpc["method"] == "kiln_hot_reload_source" and fail_host.get(host):
                return httpx.Response(500, json={"success": False, "message": "simulated compile crash"})
            res = {"engine": "sglang", "pd_role": "prefill" if host.startswith("p") else "decode"}
            if rpc["method"] != "kiln_info":
                res = 0.15
            return httpx.Response(200, json={"success": True, "message": json.dumps({"ok": True, "result": res})})
        if path == "/flush_cache":
            assert host in ("p1", "p2", "d1", "d2")  # never sent to router!
            with lock:
                flushes_by_host[host] = flushes_by_host.get(host, 0) + 1
            return httpx.Response(200, json={"success": True})
        if path == "/generate":
            assert host == "router"  # inference traffic ALWAYS goes through router!
            body = json.loads(request.content.decode())
            with lock:
                router_generates.append(body)
            mx = int(body["sampling_params"]["max_new_tokens"])
            toks = [50 + i for i in range(mx)]
            return httpx.Response(
                200,
                json={
                    "output_ids": toks,
                    "meta_info": {
                        "completion_tokens": mx,
                        "output_token_logprobs": [[-0.05, t, "tok"] for t in toks],
                    },
                },
            )
        return httpx.Response(404)

    cfg = EngineConfig(kind="sglang_pd_server", model="dummy/dsv41", tensor_parallel_size=8)
    pd_cfg = PDClusterConfig(
        transfer_backend="mooncake",
        router_url="http://router:30080",
        spawn_router=False,
        prefill=[
            PDNodeConfig(url="http://p1:30000", num_gpus=8),
            PDNodeConfig(url="http://p2:30000", num_gpus=8),
        ],
        decode=[
            PDNodeConfig(url="http://d1:30000", num_gpus=8),
            PDNodeConfig(url="http://d2:30000", num_gpus=8),
        ],
    )
    tier = TierConfig(
        name="slow",
        engine_kind="sglang_pd_server",
        pd=pd_cfg,
        repeats=1,
        agentx={"benchmark_duration_s": 900},
    )
    eng = SGLangPDServerEngine(cfg, tier)
    eng.http = httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)
    assert eng.total_gpus == 32  # 2P * 8 + 2D * 8

    eng.start()
    assert eng.is_alive() is True
    for h in ("p1", "p2", "d1", "d2"):
        assert rpcs_by_host[h][-1]["method"] == "kiln_info"

    # Hot reload ships source inline with explicit role ('prefill' to p1/p2, 'decode' to d1/d2)
    cand = tmp_path / "cand_pd.py"
    cand.write_text("def make_forward(model):\n    return None\n")
    eng.hot_reload(str(cand))
    for p_host in ("p1", "p2"):
        last = rpcs_by_host[p_host][-1]
        assert last["method"] == "kiln_hot_reload_source"
        assert last["args"][2] == "prefill"
    for d_host in ("d1", "d2"):
        last = rpcs_by_host[d_host][-1]
        assert last["method"] == "kiln_hot_reload_source"
        assert last["args"][2] == "decode"

    # Greedy probe flushes all 4 backends directly and sends /generate via router
    ids, lps = eng.greedy_probe([[1, 2, 3]], 3)
    assert ids == [[50, 51, 52]]
    assert lps == [[{50: -0.05}, {51: -0.05}, {52: -0.05}]]
    assert len(router_generates) == 1

    # AgentX measurement passes total_gpus == 32 across all P + D instances
    seen_agentx: list[tuple[str, int]] = []

    def fake_agentx(url, model, tokenizer, ax_cfg, artifact_dir, num_gpus, timeout_s):
        seen_agentx.append((url, num_gpus))
        return AgentXResult(5120.0, 640.0, 4.2, 6.8, True, "pd_ok.json")

    monkeypatch.setattr("kiln.engine.sglang_pd.run_agentx_profile", fake_agentx)
    m = eng.measure([Request(prompt_ids=[1, 2, 3], output_len=8)], repeats=1, trace=False)
    assert seen_agentx == [("http://router:30080", 32)]
    assert m.decode_tps == 5120.0
    assert m.extra["pd_topology"]["total_gpus"] == 32
    assert m.extra["pd_topology"]["prefill_instances"] == 2
    assert m.extra["pd_topology"]["decode_instances"] == 2

    # Partial failure on d2 triggers automatic cluster-wide kiln_teardown rollback!
    fail_host["d2"] = True
    with pytest.raises(RuntimeError, match="simulated compile crash"):
        eng.hot_reload(str(cand))
    for h in ("p1", "p2", "d1", "d2"):
        assert rpcs_by_host[h][-1]["method"] == "kiln_teardown"

    eng.shutdown()
    eng.http.close()


def test_pd_router_fallback_and_2p1d_bootstrap_pairing(monkeypatch):
    import sys
    from fastapi.testclient import TestClient
    from kiln.engine.pd_router import create_pd_router_app

    pd_auto = PDClusterConfig(
        transfer_backend="mooncake_tcp",
        prefill=[
            PDNodeConfig(url="http://127.0.0.1:31500", bootstrap_port=31501),
            PDNodeConfig(url="http://127.0.0.1:31502", bootstrap_port=31503),
        ],
        decode=[PDNodeConfig(url="http://127.0.0.1:31504")],
        router_policy="round_robin",
    )
    monkeypatch.setattr("kiln.engine.sglang_pd._has_rust_sglang_router", lambda: False)
    monkeypatch.setattr("kiln.engine.sglang_pd.shutil.which", lambda _n: None)
    cmd_fb = build_router_cmd(
        pd_auto,
        ["http://127.0.0.1:31500", "http://127.0.0.1:31502"],
        ["http://127.0.0.1:31504"],
        "127.0.0.1",
        30080,
    )
    assert cmd_fb[:3] == [sys.executable, "-m", "kiln.engine.pd_router"]

    monkeypatch.setattr("kiln.engine.sglang_pd._has_rust_sglang_router", lambda: True)
    cmd_rs = build_router_cmd(
        pd_auto,
        ["http://127.0.0.1:31500", "http://127.0.0.1:31502"],
        ["http://127.0.0.1:31504"],
        "127.0.0.1",
        30080,
    )
    assert cmd_rs[:3] == [sys.executable, "-m", "sglang_router.launch_router"]

    seen: list[tuple[int, dict]] = []

    def backend_handler(request: httpx.Request) -> httpx.Response:
        port = request.url.port
        body = json.loads(request.content.decode()) if request.content else {}
        seen.append((port, body))
        if port == 31500:
            assert body["bootstrap_port"] == 31501
        elif port == 31502:
            assert body["bootstrap_port"] == 31503
        elif port == 31504:
            assert body["bootstrap_port"] in (31501, 31503)
        return httpx.Response(
            200,
            json={
                "output_ids": [101, 102],
                "meta_info": {
                    "completion_tokens": 2,
                    "input_token_logprobs": None,
                    "output_token_logprobs": [[-0.1, 101, "a"], [-0.2, 102, "b"]],
                },
            },
        )

    router_app = create_pd_router_app(
        [("http://127.0.0.1:31500", 31501), ("http://127.0.0.1:31502", 31503)],
        ["http://127.0.0.1:31504"],
        policy="round_robin",
        transport=httpx.MockTransport(backend_handler),
    )
    with TestClient(router_app) as tc:
        for _ in range(4):
            r = tc.post(
                "/generate",
                json={
                    "input_ids": [1, 2, 3],
                    "sampling_params": {"max_new_tokens": 2, "temperature": 0.0},
                    "return_logprob": True,
                    "stream": False,
                },
            )
            assert r.status_code == 200
            assert r.json()["output_ids"] == [101, 102]
        stats = tc.get("/router_stats").json()
        assert stats["policy"] == "round_robin"
        assert stats["prefill_counts"] == {
            "http://127.0.0.1:31500": 2,
            "http://127.0.0.1:31502": 2,
        }
        assert stats["decode_counts"] == {"http://127.0.0.1:31504": 4}


@pytest.mark.parametrize("failed_role,status", [("prefill", 429), ("decode", 503)])
def test_pd_stream_propagates_upstream_errors_without_waiting_for_peer(failed_role, status):
    from fastapi.testclient import TestClient
    from kiln.engine.pd_router import create_pd_router_app

    cancelled = []
    async def backend(request):
        role = request.url.host
        if role != failed_role:
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.append(role)
        return httpx.Response(status, json={"error": role}, headers={"Retry-After": "7"})

    app = create_pd_router_app([("http://prefill", 8998)], ["http://decode"], transport=httpx.MockTransport(backend))
    with TestClient(app) as tc:
        r = tc.post("/v1/chat/completions", json={"stream": True})
    assert r.status_code == status and r.json() == {"error": failed_role}
    assert r.headers["retry-after"] == "7"
    assert cancelled == ["decode" if failed_role == "prefill" else "prefill"]


@pytest.mark.parametrize("prefill_fails", [False, True])
def test_pd_stream_closes_decode_after_prefill_result(prefill_fails):
    from fastapi.testclient import TestClient
    from kiln.engine.pd_router import create_pd_router_app

    closed = []
    seen = {}

    class DecodeBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: hello\n\n"
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            closed.append(True)

    async def backend(request):
        role = request.url.host
        seen[role] = json.loads(request.content)
        if role == "decode":
            return httpx.Response(200, stream=DecodeBody(), headers={"content-type": "text/event-stream"})
        await asyncio.sleep(0)
        if prefill_fails:
            raise httpx.ConnectError("unavailable", request=request)
        return httpx.Response(200, json={})

    app = create_pd_router_app([("http://prefill", 8998)], ["http://decode"], transport=httpx.MockTransport(backend))
    with TestClient(app) as tc:
        r = tc.post("/v1/chat/completions", json={"stream": True, "stream_options": {"include_usage": True}})
    assert r.status_code == (502 if prefill_fails else 200)
    if not prefill_fails:
        assert r.text == "data: hello\n\ndata: [DONE]\n\n"
    assert seen["prefill"]["stream"] is False and "stream_options" not in seen["prefill"]
    assert seen["decode"]["stream"] and seen["decode"]["stream_options"] == {"include_usage": True}
    assert seen["decode"]["bootstrap_room"] == seen["prefill"]["bootstrap_room"]
    assert closed == [True]


def test_fallback_policy_validation_is_specific_to_fallback(monkeypatch):
    from kiln.engine.pd_router import create_pd_router_app, parse_pd_router_cli

    pd = PDClusterConfig(
        router_policy="cache_aware",
        prefill=[PDNodeConfig(url="http://p")],
        decode=[PDNodeConfig(url="http://d")],
    )
    router_args = (pd, ["http://p"], ["http://d"], "127.0.0.1", 31480)
    monkeypatch.setattr("kiln.engine.sglang_pd._has_rust_sglang_router", lambda: True)
    assert build_router_cmd(*router_args)[-2:] == ["--policy", "cache_aware"]
    monkeypatch.setattr("kiln.engine.sglang_pd._has_rust_sglang_router", lambda: False)
    monkeypatch.setattr("kiln.engine.sglang_pd.shutil.which", lambda _: None)
    with pytest.raises(ValueError, match="cache_aware"):
        build_router_cmd(*router_args)
    with pytest.raises(ValueError, match="power_of_two"):
        create_pd_router_app([("http://p", 8998)], ["http://d"], policy="power_of_two")
    with pytest.raises(SystemExit):
        parse_pd_router_cli(["--prefill-policy", "cache_aware"])


def test_fallback_random_policy_reports_and_uses_random_selection(monkeypatch):
    from fastapi.testclient import TestClient
    from kiln.engine.pd_router import create_pd_router_app

    app = create_pd_router_app([("http://p1", 8998), ("http://p2", 8999)], ["http://d1", "http://d2"], policy="random")
    monkeypatch.setattr("kiln.engine.pd_router.random.choice", lambda choices: choices[-1])
    assert app.state.pd.select_pair() == ("http://p2", 8999, "http://d2")
    with TestClient(app) as tc:
        stats = tc.get("/router_stats").json()
    assert stats["policy"] == "random"
    assert stats["prefill_counts"] == {"http://p1": 0, "http://p2": 1}
    assert stats["decode_counts"] == {"http://d1": 0, "http://d2": 1}


def test_deepseek_v41_dspark_allows_decode_dp_attention_v16_fix(capsys):
    import kiln.cli as cli_mod

    base_p = {
        "tp_size": 8,
        "dp_size": 1,
        "enable_prefill_cp": True,
        "cp_strategy": "interleave",
        "speculative_algorithm": "DSPARK",
        "speculative_dspark_block_size": 5,
    }
    base_d = {
        "tp_size": 8,
        "dp_size": 8,
        "enable_dp_attention": True,
        "enable_dp_lm_head": True,
        "speculative_algorithm": "DSPARK",
        "speculative_dspark_block_size": 5,
    }
    # Production v16-fix layout (2P TP8+CP + 1D TP8+DP8-attention + DSpark block_size=5) must pass
    validate_sglang_pd_args("/models/DeepSeek-V4.1-Flash-1017", "mooncake", [base_p, base_p], [base_d])

    # Prefill still forbids dp_size > 1
    with pytest.raises(ValueError, match="dp_size=1 on prefill"):
        validate_sglang_pd_args(
            "/models/DeepSeek-V4.1-Flash-1017",
            "mooncake",
            [{**base_p, "dp_size": 8}],
            [base_d],
        )

    # Decode forbids dp_size > 1 without enable_dp_attention
    with pytest.raises(ValueError, match="requires enable_dp_attention"):
        validate_sglang_pd_args(
            "/models/DeepSeek-V4.1-Flash-1017",
            "mooncake",
            [base_p],
            [{**base_d, "enable_dp_attention": False}],
        )

    # Decode requires dp_size dividing tp_size when enable_dp_attention is enabled
    with pytest.raises(ValueError, match="tp_size % dp_size == 0"):
        validate_sglang_pd_args(
            "/models/DeepSeek-V4.1-Flash-1017",
            "mooncake",
            [base_p],
            [{**base_d, "dp_size": 3}],
        )

    # Decode still forbids context parallelism
    with pytest.raises(ValueError, match="forbids context parallelism"):
        validate_sglang_pd_args(
            "/models/DeepSeek-V4.1-Flash-1017",
            "mooncake",
            [base_p],
            [{**base_d, "enable_prefill_cp": True}],
        )

    # Production-aligned v16-fix YAML loads and generates exact CLI/env for 2P1D (24 GPUs)
    cfg_path = "configs/dsv41_flash_h20_2p1d_v16_spec.yaml"
    run = RunConfig.load(cfg_path)
    slow_tier = next(t for t in run.tiers if t.name == "slow")
    assert slow_tier.pd is not None
    assert len(slow_tier.pd.prefill) == 2 and len(slow_tier.pd.decode) == 1
    total_gpus = sum(n.resolved_num_gpus(run.engine, slow_tier.engine_overrides) for n in slow_tier.pd.prefill) + sum(
        n.resolved_num_gpus(run.engine, slow_tier.engine_overrides) for n in slow_tier.pd.decode
    )
    assert total_gpus == 24

    cli_mod.main(["pd-node", "-c", cfg_path, "--role", "decode", "--host", "0.0.0.0", "--dry-run"])
    d_spec = json.loads(capsys.readouterr().out)
    d_cmd = d_spec["cmd"]
    assert "--enable-dp-attention" in d_cmd
    assert "--enable-dp-lm-head" in d_cmd
    assert d_cmd[d_cmd.index("--dp-size") + 1] == "8"
    assert d_cmd[d_cmd.index("--moe-runner-backend") + 1] == "humming"
    assert d_cmd[d_cmd.index("--speculative-algorithm") + 1] == "DSPARK"
    assert d_cmd[d_cmd.index("--speculative-dspark-block-size") + 1] == "5"
    assert d_spec["env_overrides"]["SGLANG_OPT_DSV41_SM90"] == "1"

    cli_mod.main(["pd-node", "-c", cfg_path, "--role", "prefill", "--index", "1", "--host", "0.0.0.0", "--dry-run"])
    p_spec = json.loads(capsys.readouterr().out)
    p_cmd = p_spec["cmd"]
    assert "--enable-prefill-cp" in p_cmd
    assert p_cmd[p_cmd.index("--cp-strategy") + 1] == "interleave"
    assert p_cmd[p_cmd.index("--dp-size") + 1] == "1"
    assert p_cmd[p_cmd.index("--port") + 1] == "31402"
    assert p_spec["env_overrides"]["KILN_PD_ROLE"] == "prefill"


def test_deepseek_v41_dspark_v24_3p2d_config_and_attn_dp_validation(capsys):
    import kiln.cli as cli_mod

    base_p = {
        "tp_size": 8,
        "dp_size": 1,
        "enable_prefill_cp": True,
        "cp_strategy": "interleave",
        "dsv4_prefill_backend": "flashmla_sparse_q8",
        "speculative_algorithm": "DSPARK",
        "speculative_dspark_block_size": 5,
        "speculative_draft_model_path": "/home/models/dsv41flash-dspark",
    }
    base_d = {
        "tp_size": 8,
        "attn_dp_size": 8,
        "enable_dp_lm_head": True,
        "speculative_algorithm": "DSPARK",
        "speculative_dspark_block_size": 5,
        "speculative_draft_model_path": "/home/models/dsv41flash-dspark",
        "speculative_dspark_align_verify_tokens_to_graph_tier": True,
    }
    validate_sglang_pd_args(
        "/home/models/DeepSeek-V4.1-Flash-1017",
        "mooncake",
        [base_p, base_p, base_p],
        [base_d, base_d],
    )

    with pytest.raises(ValueError, match="attn_dp_size=1 on prefill"):
        validate_sglang_pd_args(
            "/home/models/DeepSeek-V4.1-Flash-1017",
            "mooncake",
            [{**base_p, "attn_dp_size": 8}],
            [base_d],
        )

    with pytest.raises(ValueError, match="tp_size % attn_dp_size == 0"):
        validate_sglang_pd_args(
            "/home/models/DeepSeek-V4.1-Flash-1017",
            "mooncake",
            [base_p],
            [{**base_d, "attn_dp_size": 3}],
        )

    with pytest.raises(ValueError, match="speculative_draft_model_path"):
        validate_sglang_pd_args(
            "/home/models/DeepSeek-V4.1-Flash-1017",
            "mooncake",
            [{**base_p, "speculative_draft_model_path": None}],
            [base_d],
        )

    # resolved_num_gpus respects attn_dp_size without multiplying tp_size * dp_size
    node_attn_dp = PDNodeConfig(url="http://d0:31404", engine_overrides={"attn_dp_size": 8, "dp_size": 8})
    assert node_attn_dp.resolved_num_gpus(EngineConfig(tensor_parallel_size=8), {}) == 8

    cfg_path = "configs/dsv41_flash_h20_3p2d_v24_dspark.yaml"
    run = RunConfig.load(cfg_path)
    assert [t.name for t in run.tiers] == ["fast_decode", "fast_prefill", "slow"]
    fast_decode = run.tiers[0]
    assert fast_decode.env["SGLANG_RAGGED_VERIFY_MODE"] == "compact"
    assert fast_decode.engine_overrides["attn_dp_size"] == 8
    assert fast_decode.engine_overrides["speculative_dspark_align_verify_tokens_to_graph_tier"] is True

    slow_tier = run.tiers[2]
    assert slow_tier.pd is not None
    assert len(slow_tier.pd.prefill) == 3 and len(slow_tier.pd.decode) == 2
    eng = make_engine(run.engine, slow_tier)
    assert isinstance(eng, SGLangPDServerEngine)
    assert eng.total_gpus == 40  # 3P * 8 + 2D * 8

    cli_mod.main(["pd-node", "-c", cfg_path, "--role", "decode", "--index", "1", "--host", "0.0.0.0", "--dry-run"])
    d_spec = json.loads(capsys.readouterr().out)
    d_cmd = d_spec["cmd"]
    assert d_cmd[d_cmd.index("--port") + 1] == "31405"
    assert d_cmd[d_cmd.index("--attn-dp-size") + 1] == "8"
    assert "--dp-size" not in d_cmd
    assert "--enable-dp-attention" not in d_cmd
    assert "--enable-dp-lm-head" in d_cmd
    assert "--speculative-dspark-align-verify-tokens-to-graph-tier" in d_cmd
    assert d_cmd[d_cmd.index("--speculative-draft-model-path") + 1] == "/home/models/dsv41flash-dspark"
    assert d_cmd[d_cmd.index("--chunked-prefill-size") + 1] == "16384"
    assert d_cmd[d_cmd.index("--mem-fraction-static") + 1] == "0.85"
    assert d_spec["env_overrides"]["SGLANG_OPT_DSV41_SM90"] == "1"
    assert d_spec["env_overrides"]["SGLANG_RAGGED_VERIFY_MODE"] == "compact"
    assert "SGLANG_USE_CUDA_IPC_TRANSPORT" not in d_spec["env_overrides"]

    cli_mod.main(["pd-node", "-c", cfg_path, "--role", "prefill", "--index", "2", "--host", "0.0.0.0", "--dry-run"])
    p_spec = json.loads(capsys.readouterr().out)
    p_cmd = p_spec["cmd"]
    assert p_cmd[p_cmd.index("--port") + 1] == "31403"
    assert p_cmd[p_cmd.index("--dsv4-prefill-backend") + 1] == "flashmla_sparse_q8"
    assert p_cmd[p_cmd.index("--chunked-prefill-size") + 1] == "32768"
    assert p_cmd[p_cmd.index("--mem-fraction-static") + 1] == "0.78"
    assert p_cmd[p_cmd.index("--shortest-prefill-aging-factor") + 1] == "0.05"
    assert p_cmd[p_cmd.index("--speculative-draft-model-path") + 1] == "/home/models/dsv41flash-dspark"
    assert "--speculative-dspark-align-verify-tokens-to-graph-tier" not in p_cmd
    assert "SGLANG_RAGGED_VERIFY_MODE" not in p_spec["env_overrides"]
    assert p_spec["env_overrides"]["KILN_PD_ROLE"] == "prefill"
    assert p_spec["source_ref"] == "71116e5e7ddbdf2c8fe586991cc0ed576a367148"
    assert run.refs_dir == "refs/dsv41_v24"


def test_config_image_source_ref_refs_dir_and_draft_path_validation(tmp_path: Path):
    from kiln.agents.launcher import _validate_offline_model_paths, describe_slots
    from kiln.agents.refs_index import _model_stems

    # Collapsed `v41 -> v4` stem ranks above generic single-word `deepseek`
    stems = _model_stems("/home/models/DeepSeek-V4.1-Flash-1017")
    assert stems.index("deepseek_v4") < stems.index("deepseek")

    custom_refs = tmp_path / "refs_v24"
    custom_refs.mkdir()
    target_dir = tmp_path / "target_model"
    target_dir.mkdir()
    missing_draft = tmp_path / "missing_draft"

    run = RunConfig(
        name="v24-test",
        engine=EngineConfig(
            kind="sglang_server",
            model=str(target_dir),
            image="example/sglang:71116e5e",
            source_ref="71116e5e7ddbdf2c8fe586991cc0ed576a367148",
            extra_args={"speculative_draft_model_path": str(missing_draft)},
        ),
        refs_dir=str(custom_refs),
    )
    assert run.resolve_refs_dir() == custom_refs
    slots = describe_slots(run)
    assert str(custom_refs) in slots[0]["argv"]

    errs = _validate_offline_model_paths(run, env={})
    assert any("speculative_draft_model_path" in e for e in errs)
    missing_draft.mkdir()
    assert _validate_offline_model_paths(run, env={}) == []


def test_sglang_multi_dp_rank_window_delta_spec_metrics():
    from kiln.bench.traffic import Request
    from kiln.engine.base import compute_sglang_spec_metrics_delta

    # 8 DP ranks where 6 are idle (gauge=0.0) and 2 are active; both verify_steps_total and
    # verify_calls_total are exported simultaneously (must NOT double-sum denominator).
    before = "\n".join([
        'sglang:spec_generated_tokens_total{tp_rank="0"} 100',
        'sglang:spec_generated_tokens_total{tp_rank="1"} 50',
        'sglang:spec_verify_steps_total{tp_rank="0"} 25',
        'sglang:spec_verify_steps_total{tp_rank="1"} 15',
        'sglang:spec_verify_calls_total{tp_rank="0"} 25',
        'sglang:spec_verify_calls_total{tp_rank="1"} 15',
        'sglang:spec_accepted_draft_tokens_total{tp_rank="0"} 75',
        'sglang:spec_accepted_draft_tokens_total{tp_rank="1"} 35',
        'sglang:spec_proposed_draft_tokens_total{tp_rank="0"} 125',
        'sglang:spec_proposed_draft_tokens_total{tp_rank="1"} 75',
        'sglang:spec_accept_length{tp_rank="0"} 0.0',
        'sglang:spec_accept_length{tp_rank="1"} 0.0',
    ])
    # Window adds: +400 gen tokens across +100 verify steps -> exact AL = 4.00;
    # +300 accepted / +500 proposed drafts -> exact accept_rate = 0.60.
    after = "\n".join([
        'sglang:spec_generated_tokens_total{tp_rank="0"} 340',
        'sglang:spec_generated_tokens_total{tp_rank="1"} 210',
        'sglang:spec_verify_steps_total{tp_rank="0"} 85',
        'sglang:spec_verify_steps_total{tp_rank="1"} 55',
        'sglang:spec_verify_calls_total{tp_rank="0"} 85',
        'sglang:spec_verify_calls_total{tp_rank="1"} 55',
        'sglang:spec_accepted_draft_tokens_total{tp_rank="0"} 255',
        'sglang:spec_accepted_draft_tokens_total{tp_rank="1"} 155',
        'sglang:spec_proposed_draft_tokens_total{tp_rank="0"} 425',
        'sglang:spec_proposed_draft_tokens_total{tp_rank="1"} 275',
        'sglang:spec_accept_length{tp_rank="0"} 0.0',
        'sglang:spec_accept_length{tp_rank="1"} 3.9',
        'sglang:spec_accept_length{tp_rank="2"} 4.1',
        'sglang:spec_accept_length{tp_rank="3"} 0.0',
    ])
    delta = compute_sglang_spec_metrics_delta([before], [after], gamma=5)
    assert delta["spec_accept_length"] == pytest.approx(4.0)
    assert delta["spec_accept_rate"] == pytest.approx(0.6)

    # Gauge-only fallback averages ONLY positive active DP ranks (3.9 and 4.1 -> 4.0, ignoring 0.0)
    gauge_only = "\n".join([
        'sglang:spec_accept_length{tp_rank="0"} 0.0',
        'sglang:spec_accept_length{tp_rank="1"} 3.9',
        'sglang:spec_accept_length{tp_rank="2"} 4.1',
        'sglang:spec_accept_length{tp_rank="3"} 0.0',
    ])
    g = compute_sglang_spec_metrics_delta([], [gauge_only], gamma=5)
    assert g["spec_accept_length"] == pytest.approx(4.0)
    assert g["spec_accept_rate"] == pytest.approx(0.6)

    # End-to-end SGLangPDServerEngine.measure_requests scrapes decode /metrics window delta
    scrape_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/flush_cache":
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/metrics":
            scrape_count["n"] += 1
            return httpx.Response(200, text=before if scrape_count["n"] == 1 else after)
        if request.url.path == "/generate":
            body = json.loads(request.content)
            n_new = int(body["sampling_params"]["max_new_tokens"])
            return httpx.Response(200, json={"output_ids": list(range(n_new)), "meta_info": {"completion_tokens": n_new}})
        return httpx.Response(404)

    cfg = EngineConfig(
        kind="sglang_pd_server",
        model="/models/DeepSeek-V4.1-Flash-1017",
        tensor_parallel_size=8,
        extra_args={"speculative_algorithm": "DSPARK", "speculative_dspark_block_size": 5},
    )
    tier = TierConfig(
        name="slow",
        engine_kind="sglang_pd_server",
        pd=PDClusterConfig(
            transfer_backend="mooncake",
            router_url="http://router:31480",
            prefill=[PDNodeConfig(url="http://p0:31401", bootstrap_port=8998, spawn=False)],
            decode=[
                PDNodeConfig(
                    url="http://d0:31403",
                    spawn=False,
                    engine_overrides={"dp_size": 8, "enable_dp_attention": True},
                )
            ],
        ),
    )
    eng = SGLangPDServerEngine(cfg, tier)
    eng.http = httpx.Client(transport=httpx.MockTransport(handler))
    res = eng.measure_requests([Request([1, 2, 3], 16), Request([4, 5, 6], 16)], repeats=1, trace=False)
    assert scrape_count["n"] == 2
    assert res.extra["spec_accept_length"] == pytest.approx(4.0)
    assert res.extra["spec_accept_rate"] == pytest.approx(0.6)
    assert res.extra["effective_batch_tokens"] == 12
    assert res.extra["pd_topology"]["decode_instances"] == 1


def test_glm53_flash_4p1d_h20_tp8_and_h20_3e_tp4_configs_and_validation(capsys, tmp_path: Path):
    import kiln.cli as cli_mod
    from kiln.agents.refs_index import _model_stems, build_refs_index

    # --- 1) H20 4P1D TP8 config (40-GPU text slice of 41-GPU 1E4P1D) ---
    h20_cfg = "configs/glm53_flash_h20_4p1d_tp8.yaml"
    h20_run = RunConfig.load(h20_cfg)
    assert [t.name for t in h20_run.tiers] == ["fast_decode", "fast_prefill", "slow"]
    assert h20_run.engine.tensor_parallel_size == 8
    assert h20_run.engine.source_ref == "007613d69c9a027d97bc7b0b0bcb020a82a5c665"
    assert h20_run.refs_dir == "refs/glm53_flash"
    assert "enable_kv_cache_sharding" not in h20_run.tiers[1].engine_overrides

    h20_slow = h20_run.tiers[2]
    assert h20_slow.pd is not None
    assert len(h20_slow.pd.prefill) == 4 and len(h20_slow.pd.decode) == 1
    h20_eng = make_engine(h20_run.engine, h20_slow)
    assert isinstance(h20_eng, SGLangPDServerEngine)
    assert h20_eng.total_gpus == 40  # 4P * 8 + 1D * 8

    cli_mod.main(["pd-node", "-c", h20_cfg, "--role", "prefill", "--index", "3", "--host", "0.0.0.0", "--dry-run"])
    h20_p = json.loads(capsys.readouterr().out)
    p_cmd = h20_p["cmd"]
    assert p_cmd[p_cmd.index("--port") + 1] == "31404"
    assert p_cmd[p_cmd.index("--tp-size") + 1] == "8"
    assert p_cmd[p_cmd.index("--quantization") + 1] == "humming"
    assert p_cmd[p_cmd.index("--moe-runner-backend") + 1] == "humming"
    assert p_cmd[p_cmd.index("--attention-backend") + 1] == "dsa"
    assert p_cmd[p_cmd.index("--dsa-prefill-backend") + 1] == "flashmla_kv"
    assert p_cmd[p_cmd.index("--dsa-decode-backend") + 1] == "flashmla_kv"
    assert p_cmd[p_cmd.index("--kv-cache-dtype") + 1] == "fp8_e4m3"
    assert p_cmd[p_cmd.index("--page-size") + 1] == "256"
    assert "--enable-kv-cache-sharding" in p_cmd
    assert "--enable-prefill-cp" in p_cmd
    assert p_cmd[p_cmd.index("--attn-cp-size") + 1] == "8"
    assert p_cmd[p_cmd.index("--cp-strategy") + 1] == "interleave"
    assert p_cmd[p_cmd.index("--chunked-prefill-size") + 1] == "24576"
    assert p_cmd[p_cmd.index("--mem-fraction-static") + 1] == "0.81"
    assert p_cmd[p_cmd.index("--max-mamba-cache-size") + 1] == "1400"
    assert p_cmd[p_cmd.index("--radix-eviction-policy") + 1] == "mamba_tiered_lru"
    assert p_cmd[p_cmd.index("--hicache-ratio") + 1] == "1.3"
    assert p_cmd[p_cmd.index("--speculative-algorithm") + 1] == "NEXTN"
    assert p_cmd[p_cmd.index("--speculative-num-steps") + 1] == "5"
    assert p_cmd[p_cmd.index("--speculative-eagle-topk") + 1] == "1"
    assert p_cmd[p_cmd.index("--speculative-num-draft-tokens") + 1] == "6"
    assert p_cmd[p_cmd.index("--tokenizer-backend") + 1] == "fastokens"
    assert p_cmd[p_cmd.index("--tokenizer-worker-num") + 1] == "2"
    assert "--disaggregation-decode-extra-slots" not in p_cmd
    assert h20_p["env_overrides"]["SGLANG_GLM53_COMM_COMPUTE_FUSION"] == "1"
    assert h20_p["env_overrides"]["SGLANG_EXPERIMENTAL_FUSED_KDA_PREFILL"] == "1"
    assert h20_p["env_overrides"]["SGLANG_HICACHE_MAMBA_RATIO"] == "4.0"
    assert h20_p["env_overrides"]["SGLANG_SET_CPU_AFFINITY"] == "1"
    assert h20_p["env_overrides"]["SGLANG_DISAGG_PREFILL_PIPELINE_DEPTH"] == "3"
    assert "SGLANG_OPT_GLM53_V11_FAST_KDA_FOLD" not in h20_p["env_overrides"]

    cli_mod.main(["pd-node", "-c", h20_cfg, "--role", "decode", "--index", "0", "--host", "0.0.0.0", "--dry-run"])
    h20_d = json.loads(capsys.readouterr().out)
    d_cmd = h20_d["cmd"]
    assert d_cmd[d_cmd.index("--port") + 1] == "31405"
    assert d_cmd[d_cmd.index("--attn-dp-size") + 1] == "8"
    assert "--enable-dp-lm-head" in d_cmd
    assert "--enable-kv-cache-sharding" not in d_cmd
    assert d_cmd[d_cmd.index("--mem-fraction-static") + 1] == "0.79"
    assert d_cmd[d_cmd.index("--cuda-graph-max-bs-decode") + 1] == "32"
    assert d_cmd[d_cmd.index("--disaggregation-decode-extra-slots") + 1] == "8"
    assert d_cmd[d_cmd.index("--tokenizer-worker-num") + 1] == "4"
    assert d_cmd[d_cmd.index("--batch-notify-size") + 1] == "128"
    assert h20_d["env_overrides"]["SGLANG_GLM53_COMM_COMPUTE_FUSION"] == "1"
    assert h20_d["env_overrides"]["SGLANG_GLM53_DECODE_KDA_QKV_HUMMING"] == "1"
    assert h20_d["env_overrides"]["SGLANG_OPT_GLM53_V11_FAST_KDA_FOLD"] == "1"
    assert h20_d["env_overrides"]["SGLANG_OPT_GLM53_V11_FUSED_VERIFY_PROBS_BF16"] == "1"
    assert h20_d["env_overrides"]["SGLANG_OPT_GLM53_V11_DRAFT_SWAPAB_LM_HEAD"] == "1"

    # --- 2) H20-3E 4P1D TP4 config (20 GPUs + concurrent 4+4 fast tiers) ---
    e3_cfg = "configs/glm53_flash_h20_3e_4p1d_tp4.yaml"
    e3_run = RunConfig.load(e3_cfg)
    assert [t.name for t in e3_run.tiers] == ["fast_decode", "fast_prefill", "slow"]
    assert e3_run.engine.tensor_parallel_size == 4
    assert e3_run.tiers[0].gpus == [0, 1, 2, 3]
    assert e3_run.tiers[1].gpus == [4, 5, 6, 7]
    assert "enable_kv_cache_sharding" not in e3_run.tiers[1].engine_overrides

    e3_eng = make_engine(e3_run.engine, e3_run.tiers[2])
    assert isinstance(e3_eng, SGLangPDServerEngine)
    assert e3_eng.total_gpus == 20  # 4P * 4 + 1D * 4

    cli_mod.main(["pd-node", "-c", e3_cfg, "--role", "prefill", "--index", "0", "--host", "0.0.0.0", "--dry-run"])
    e3_p = json.loads(capsys.readouterr().out)
    e3_p_cmd = e3_p["cmd"]
    assert e3_p_cmd[e3_p_cmd.index("--tp-size") + 1] == "4"
    assert e3_p_cmd[e3_p_cmd.index("--attn-cp-size") + 1] == "4"
    assert "--enable-kv-cache-sharding" in e3_p_cmd
    assert e3_p_cmd[e3_p_cmd.index("--chunked-prefill-size") + 1] == "16384"
    assert e3_p_cmd[e3_p_cmd.index("--mem-fraction-static") + 1] == "0.83"
    assert e3_p_cmd[e3_p_cmd.index("--max-mamba-cache-size") + 1] == "1000"
    assert e3_p_cmd[e3_p_cmd.index("--hicache-ratio") + 1] == "1.6"
    assert e3_p_cmd[e3_p_cmd.index("--speculative-num-steps") + 1] == "3"
    assert e3_p_cmd[e3_p_cmd.index("--speculative-num-draft-tokens") + 1] == "4"
    assert e3_p["env_overrides"]["SGLANG_HICACHE_MAMBA_RATIO"] == "2.5"

    cli_mod.main(["pd-node", "-c", e3_cfg, "--role", "decode", "--index", "0", "--host", "0.0.0.0", "--dry-run"])
    e3_d = json.loads(capsys.readouterr().out)
    e3_d_cmd = e3_d["cmd"]
    assert e3_d_cmd[e3_d_cmd.index("--attn-dp-size") + 1] == "4"
    assert e3_d_cmd[e3_d_cmd.index("--mem-fraction-static") + 1] == "0.8"
    assert e3_d_cmd[e3_d_cmd.index("--cuda-graph-max-bs-decode") + 1] == "64"
    assert e3_d_cmd[e3_d_cmd.index("--disaggregation-decode-extra-slots") + 1] == "16"
    assert e3_d_cmd[e3_d_cmd.index("--batch-notify-size") + 1] == "128"
    assert "--enable-kv-cache-sharding" not in e3_d_cmd

    # --- 3) GLM-5.3 Flash page-sharded PD validation constraints ---
    base_p = {
        "tp_size": 4,
        "dp_size": 1,
        "enable_prefill_cp": True,
        "attn_cp_size": 4,
        "cp_strategy": "interleave",
        "enable_kv_cache_sharding": True,
        "kv_cache_dtype": "fp8_e4m3",
        "page_size": 256,
        "dsa_prefill_backend": "flashmla_kv",
        "dsa_decode_backend": "flashmla_kv",
        "speculative_algorithm": "NEXTN",
        "speculative_num_steps": 3,
        "speculative_eagle_topk": 1,
        "speculative_num_draft_tokens": 4,
        "speculative_draft_model_path": "/home/models/GLM-5.3-Flash-NextN",
    }
    base_d = {
        "tp_size": 4,
        "dp_size": 1,
        "attn_dp_size": 4,
        "enable_dp_lm_head": True,
        "kv_cache_dtype": "fp8_e4m3",
        "page_size": 256,
        "dsa_prefill_backend": "flashmla_kv",
        "dsa_decode_backend": "flashmla_kv",
        "speculative_algorithm": "NEXTN",
        "speculative_num_steps": 3,
        "speculative_eagle_topk": 1,
        "speculative_num_draft_tokens": 4,
        "speculative_draft_model_path": "/home/models/GLM-5.3-Flash-NextN",
    }
    validate_sglang_pd_args("/home/models/GLM-5.3-Flash", "mooncake", [base_p], [base_d])

    with pytest.raises(ValueError, match="enable_kv_cache_sharding is only supported on PD prefill"):
        validate_sglang_pd_args(
            "/home/models/GLM-5.3-Flash",
            "mooncake",
            [base_p],
            [{**base_d, "enable_kv_cache_sharding": True}],
        )
    with pytest.raises(ValueError, match="attn_cp_size == tp_size"):
        validate_sglang_pd_args(
            "/home/models/GLM-5.3-Flash",
            "mooncake",
            [{**base_p, "attn_cp_size": 2}],
            [base_d],
        )
    with pytest.raises(ValueError, match="page_size=256"):
        validate_sglang_pd_args(
            "/home/models/GLM-5.3-Flash",
            "mooncake",
            [{**base_p, "page_size": 64}],
            [{**base_d, "page_size": 64}],
        )
    with pytest.raises(ValueError, match="speculative_num_steps"):
        validate_sglang_pd_args(
            "/home/models/GLM-5.3-Flash",
            "mooncake",
            [base_p],
            [{**base_d, "speculative_num_steps": 5}],
        )

    # --- 4) Glm5Next stem resolution & sibling indexing in refs_index ---
    for hint in ("/home/models/GLM-5.3-Flash", "/home/models/prod_glm53_flash"):
        stems = _model_stems(hint)
        assert stems.index("glm5_next") < stems.index("glm53")

    syn_refs = tmp_path / "refs_glm53"
    models_dir = syn_refs / "sglang" / "srt" / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "glm5_next.py").write_text(
        "class Glm5NextForConditionalGeneration:\n    def forward(self, x):\n        return x\n"
    )
    (models_dir / "glm5_next_nextn.py").write_text(
        "class Glm5NextForConditionalGenerationNextN:\n    def forward(self, x):\n        return x\n"
    )
    (models_dir / "glm53_draft_fp8_lm_head.py").write_text(
        "def try_draft_fp8_lm_head(x):\n    return x\n"
    )
    for hint in ("/home/models/GLM-5.3-Flash", "/home/models/prod_glm53_flash"):
        md = build_refs_index(syn_refs, model_hint=hint, engine_hint="sglang_server")
        assert "sglang/srt/models/glm5_next.py" in md
        assert "sglang/srt/models/glm5_next_nextn.py" in md
        assert "sglang/srt/models/glm53_draft_fp8_lm_head.py" in md
        assert md.index("sglang/srt/models/glm5_next.py") < md.index("sglang/srt/models/glm53_draft_fp8_lm_head.py")
