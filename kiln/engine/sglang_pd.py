"""Composite SGLang Prefill-Decode (`xPyD`) Disaggregated Server Engine.

Architecture:
- Data plane (`greedy_probe`, `/generate` replay, `agentx profile`): targets `router_url`
  (`sglang_router --pd-disaggregation` or an external PD router).
- Control plane (`hot_reload_source`, `teardown_candidate`, `/flush_cache`, `/health`):
  bypasses the router and broadcasts directly in parallel to all `x` Prefill instances
  (`pd_role='prefill'`) and all `y` Decode instances (`pd_role='decode'`).
- Candidate source is shipped inline over HTTP JSON (`kiln_hot_reload_source`) so multi-pod
  Kubernetes deployments require no shared filesystem across Prefill and Decode nodes.
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import httpx

from kiln.bench.agentx import AgentXConfig, agentx_result_to_extra, run_agentx_profile
from kiln.bench.correctness import collect_probe_logprobs, validate_probe_logprobs
from kiln.bench.traffic import Request
from kiln.config import EngineConfig, PDClusterConfig, PDNodeConfig, RunConfig, TierConfig

from .base import (
    Engine,
    InvalidBenchmark,
    MeasureResult,
    bucket_tps_for_requests,
    build_server_replay_extra,
    compute_sglang_spec_metrics_delta,
    shutdown_process_group,
)
from .sglang_ext import (
    all_sglang_baseline_valid,
    any_sglang_rebuilt,
    bootstrap_env,
    encode_rpc,
    extract_output_ids,
    extract_output_logprobs,
    max_rpc_timing,
    merge_json_model_override_args,
    parse_rpc_message,
)
from .sglang_server import _sglang_cli_args
from .replay import time_http_prefill
from .vllm_profiler import build_trace_payload


def _looks_like_deepseek_v41(model_name: str, merged_args: dict) -> bool:
    low = model_name.lower()
    if "dsv41" in low or ("deepseek" in low and ("v4.1" in low or "v41" in low)):
        return True
    if str(merged_args.get("tool_call_parser") or "").lower() in ("deepseekv41", "deepseek_v41"):
        return True
    if str(merged_args.get("reasoning_parser") or "").lower() in ("deepseek-v41", "deepseek_v41"):
        return True
    return str(merged_args.get("attention_backend") or "").lower() == "dsv4"


def _looks_like_glm53_flash(model_name: str, merged_args: dict) -> bool:
    low = model_name.lower()
    if any(tok in low for tok in ("glm53", "glm-5.3", "glm_5_3", "glm5_next")):
        return True
    return str(merged_args.get("reasoning_parser") or "").lower() == "glm53"


def validate_sglang_pd_args(
    model_name: str,
    transfer_backend: str,
    prefill_args_list: list[dict],
    decode_args_list: list[dict],
) -> None:
    """Validate SGLang PD and DeepSeek-V4.1 disaggregation constraints upfront."""
    if transfer_backend == "fake":
        raise ValueError("SGLang PD prefill server does not support transfer_backend='fake'")

    all_nodes = [("prefill", i, a) for i, a in enumerate(prefill_args_list)] + [
        ("decode", i, a) for i, a in enumerate(decode_args_list)
    ]
    for role, idx, args in all_nodes:
        if args.get("enable_encoder_swa_bounded_replay"):
            raise ValueError(
                f"{role}[{idx}]: --enable-encoder-swa-bounded-replay does not support PD disaggregation"
            )
        if str(args.get("dsv4_attn_backend") or "").lower() == "trtllm":
            raise ValueError(
                f"{role}[{idx}]: --dsv4-attn-backend trtllm does not support PD disaggregation"
            )
        if role == "decode" and args.get("enable_kv_cache_sharding"):
            raise ValueError(
                f"decode[{idx}]: enable_kv_cache_sharding is only supported on PD prefill workers"
            )
        if role == "decode" and args.get("disaggregation_decode_enable_radix_cache"):
            if args.get("speculative_algorithm") is not None:
                raise ValueError(
                    f"decode[{idx}]: disaggregation_decode_enable_radix_cache is incompatible "
                    f"with speculative decoding ({args.get('speculative_algorithm')})"
                )

    is_dsv41 = any(_looks_like_deepseek_v41(model_name, a) for _, _, a in all_nodes)
    any_spec = any(a.get("speculative_algorithm") is not None for _, _, a in all_nodes)
    if is_dsv41 and any_spec:
        if transfer_backend not in ("mooncake", "mooncake_tcp"):
            raise ValueError(
                "DeepSeek-V4.1 DSpark PD requires transfer_backend='mooncake' or 'mooncake_tcp', "
                f"got {transfer_backend!r}"
            )
        spec_blocks: set[int] = set()
        draft_paths: set[str] = set()
        tp_sizes: set[int] = set()
        for role, idx, a in all_nodes:
            alg = str(a.get("speculative_algorithm") or "").upper()
            if alg != "DSPARK":
                raise ValueError(
                    f"DeepSeek-V4.1 DSpark PD requires both prefill and decode servers to enable "
                    f"speculative_algorithm='DSPARK' ({role}[{idx}] has {a.get('speculative_algorithm')!r})"
                )
            spec_blocks.add(int(a.get("speculative_dspark_block_size", 5)))
            draft_paths.add(str(a.get("speculative_draft_model_path") or "").strip())
            tp = int(a.get("tp_size", 1))
            dp = int(a.get("dp_size", 1))
            attn_dp = int(a.get("attn_dp_size", 1))
            tp_sizes.add(tp)
            if int(a.get("dcp_size", 1)) != 1:
                raise ValueError(
                    f"DeepSeek-V4.1 DSpark PD requires dcp_size=1 ({role}[{idx}])"
                )
            if role == "prefill":
                if dp != 1:
                    raise ValueError(
                        f"prefill[{idx}]: DeepSeek-V4.1 DSpark PD requires dp_size=1 on prefill workers"
                    )
                if attn_dp != 1:
                    raise ValueError(
                        f"prefill[{idx}]: DeepSeek-V4.1 DSpark PD requires attn_dp_size=1 on prefill workers"
                    )
                if a.get("enable_prefill_cp"):
                    cp_strat = str(a.get("cp_strategy") or "interleave")
                    if cp_strat != "interleave":
                        raise ValueError(
                            f"prefill[{idx}]: DeepSeek-V4.1 prefill CP only supports cp_strategy='interleave'"
                        )
                    if a.get("enable_dsa_cache_layer_split"):
                        raise ValueError(
                            f"prefill[{idx}]: disable enable_dsa_cache_layer_split with DSpark PD prefill CP"
                        )
                elif a.get("enable_dp_attention"):
                    raise ValueError(
                        f"prefill[{idx}]: DeepSeek-V4.1 DSpark PD forbids enable_dp_attention without prefill CP"
                    )
            else:
                if a.get("enable_prefill_cp") or int(a.get("attn_cp_size", 1)) != 1:
                    raise ValueError(
                        f"decode[{idx}]: DeepSeek-V4.1 DSpark PD forbids context parallelism (CP) on decode workers"
                    )
                if dp < 1:
                    raise ValueError(f"decode[{idx}]: invalid dp_size={dp}")
                if attn_dp < 1:
                    raise ValueError(f"decode[{idx}]: invalid attn_dp_size={attn_dp}")
                if attn_dp > 1 and (attn_dp > tp or tp % attn_dp != 0):
                    raise ValueError(
                        f"decode[{idx}]: attn_dp_size requires 1 <= attn_dp_size <= tp_size and "
                        f"tp_size % attn_dp_size == 0 (got tp_size={tp}, attn_dp_size={attn_dp})"
                    )
                if dp > 1 and not a.get("enable_dp_attention") and attn_dp <= 1:
                    raise ValueError(
                        f"decode[{idx}]: DeepSeek-V4.1 DSpark PD requires enable_dp_attention when dp_size > 1"
                    )
                if a.get("enable_dp_attention") and (dp > tp or tp % dp != 0):
                    raise ValueError(
                        f"decode[{idx}]: enable_dp_attention requires 1 <= dp_size <= tp_size and "
                        f"tp_size % dp_size == 0 (got tp_size={tp}, dp_size={dp})"
                    )
        if len(spec_blocks) > 1:
            raise ValueError(
                f"DeepSeek-V4.1 DSpark PD requires matching speculative_dspark_block_size across P and D, got {sorted(spec_blocks)}"
            )
        if len(draft_paths) > 1:
            raise ValueError(
                f"DeepSeek-V4.1 DSpark PD requires matching speculative_draft_model_path across P and D, got {sorted(draft_paths)}"
            )
        if len(tp_sizes) > 1:
            raise ValueError(
                f"DeepSeek-V4.1 DSpark PD requires matching tp_size across P and D, got {sorted(tp_sizes)}"
            )

    is_glm53 = any(_looks_like_glm53_flash(model_name, a) for _, _, a in all_nodes)
    any_kv_shard = any(bool(a.get("enable_kv_cache_sharding")) for _, _, a in all_nodes)
    if is_glm53 and any_kv_shard:
        if transfer_backend != "mooncake":
            raise ValueError(
                "GLM-5.3 Flash page-sharded PD requires transfer_backend='mooncake', "
                f"got {transfer_backend!r}"
            )
        tp_sizes_glm: set[int] = set()
        draft_paths_glm: set[str] = set()
        spec_steps_glm: set[int | None] = set()
        spec_draft_tokens_glm: set[int | None] = set()
        for role, idx, a in all_nodes:
            tp = int(a.get("tp_size", 1))
            dp = int(a.get("dp_size", 1))
            attn_dp = int(a.get("attn_dp_size", 1))
            attn_cp = int(a.get("attn_cp_size", 1))
            if tp not in (4, 8):
                raise ValueError(
                    f"{role}[{idx}]: GLM-5.3 Flash page-sharded PD requires tp_size in (4, 8), got {tp}"
                )
            tp_sizes_glm.add(tp)
            if int(a.get("pp_size", 1)) != 1:
                raise ValueError(
                    f"{role}[{idx}]: GLM-5.3 Flash page-sharded PD requires pp_size=1"
                )
            if int(a.get("dcp_size", 1)) != 1:
                raise ValueError(
                    f"{role}[{idx}]: GLM-5.3 Flash page-sharded PD requires dcp_size=1"
                )
            if a.get("kv_cache_dtype") != "fp8_e4m3":
                raise ValueError(
                    f"{role}[{idx}]: GLM-5.3 Flash page-sharded PD requires kv_cache_dtype='fp8_e4m3', "
                    f"got {a.get('kv_cache_dtype')!r}"
                )
            if int(a.get("page_size", 0) or 0) != 256:
                raise ValueError(
                    f"{role}[{idx}]: GLM-5.3 Flash page-sharded PD requires page_size=256, "
                    f"got {a.get('page_size')!r}"
                )
            if a.get("dsa_prefill_backend") != "flashmla_kv" or a.get("dsa_decode_backend") != "flashmla_kv":
                raise ValueError(
                    f"{role}[{idx}]: GLM-5.3 Flash page-sharded PD requires "
                    "dsa_prefill_backend='flashmla_kv' and dsa_decode_backend='flashmla_kv'"
                )
            if role == "prefill":
                if not a.get("enable_prefill_cp"):
                    raise ValueError(
                        f"prefill[{idx}]: GLM-5.3 Flash page-sharded PD requires enable_prefill_cp=True"
                    )
                if str(a.get("cp_strategy") or "") != "interleave":
                    raise ValueError(
                        f"prefill[{idx}]: GLM-5.3 Flash page-sharded PD requires cp_strategy='interleave'"
                    )
                if attn_cp != tp:
                    raise ValueError(
                        f"prefill[{idx}]: GLM-5.3 Flash page-sharded PD requires attn_cp_size == tp_size "
                        f"(got tp_size={tp}, attn_cp_size={attn_cp})"
                    )
                if dp != 1:
                    raise ValueError(
                        f"prefill[{idx}]: GLM-5.3 Flash page-sharded PD requires dp_size=1 on prefill workers"
                    )
                if attn_dp != 1:
                    raise ValueError(
                        f"prefill[{idx}]: GLM-5.3 Flash page-sharded PD requires attn_dp_size=1 on prefill workers"
                    )
                if a.get("enable_dsa_cache_layer_split"):
                    raise ValueError(
                        f"prefill[{idx}]: disable enable_dsa_cache_layer_split with GLM-5.3 Flash page-sharded PD"
                    )
                if a.get("enable_hierarchical_cache") and a.get("hicache_storage_backend") is not None:
                    raise ValueError(
                        f"prefill[{idx}]: GLM-5.3 Flash page-sharded PD does not support hicache_storage_backend"
                    )
            else:
                if a.get("enable_prefill_cp") or attn_cp != 1:
                    raise ValueError(
                        f"decode[{idx}]: GLM-5.3 Flash page-sharded PD forbids context parallelism (CP) on decode workers"
                    )
                if dp != 1:
                    raise ValueError(
                        f"decode[{idx}]: GLM-5.3 Flash page-sharded PD requires dp_size=1 on decode workers (use attn_dp_size)"
                    )
                if attn_dp < 1 or attn_dp > tp or tp % attn_dp != 0:
                    raise ValueError(
                        f"decode[{idx}]: attn_dp_size requires 1 <= attn_dp_size <= tp_size and "
                        f"tp_size % attn_dp_size == 0 (got tp_size={tp}, attn_dp_size={attn_dp})"
                    )
            if any_spec:
                alg = str(a.get("speculative_algorithm") or "").upper()
                if alg not in ("NEXTN", "EAGLE"):
                    raise ValueError(
                        f"{role}[{idx}]: GLM-5.3 Flash page-sharded PD speculative decoding requires "
                        f"speculative_algorithm in ('NEXTN', 'EAGLE'), got {a.get('speculative_algorithm')!r}"
                    )
                if int(a.get("speculative_eagle_topk", 1) or 1) != 1:
                    raise ValueError(
                        f"{role}[{idx}]: GLM-5.3 Flash page-sharded PD requires speculative_eagle_topk=1"
                    )
                if a.get("enable_multi_layer_eagle"):
                    raise ValueError(
                        f"{role}[{idx}]: GLM-5.3 Flash page-sharded PD forbids enable_multi_layer_eagle"
                    )
                draft_paths_glm.add(str(a.get("speculative_draft_model_path") or "").strip())
                spec_steps_glm.add(
                    int(a["speculative_num_steps"]) if a.get("speculative_num_steps") is not None else None
                )
                spec_draft_tokens_glm.add(
                    int(a["speculative_num_draft_tokens"])
                    if a.get("speculative_num_draft_tokens") is not None
                    else None
                )
        if len(tp_sizes_glm) > 1:
            raise ValueError(
                f"GLM-5.3 Flash page-sharded PD requires matching tp_size across P and D, got {sorted(tp_sizes_glm)}"
            )
        if any_spec:
            if len(draft_paths_glm) > 1:
                raise ValueError(
                    "GLM-5.3 Flash page-sharded PD requires matching speculative_draft_model_path across P and D, "
                    f"got {sorted(draft_paths_glm)}"
                )
            if len(spec_steps_glm) > 1:
                raise ValueError(
                    "GLM-5.3 Flash page-sharded PD requires matching speculative_num_steps across P and D, "
                    f"got {sorted(spec_steps_glm, key=lambda x: (-1 if x is None else x))}"
                )
            if len(spec_draft_tokens_glm) > 1:
                raise ValueError(
                    "GLM-5.3 Flash page-sharded PD requires matching speculative_num_draft_tokens across P and D, "
                    f"got {sorted(spec_draft_tokens_glm, key=lambda x: (-1 if x is None else x))}"
                )


def build_pd_node_server_args(
    cfg: EngineConfig,
    tier: TierConfig,
    pd: PDClusterConfig,
    node: PDNodeConfig,
    role: Literal["prefill", "decode"],
    default_port: int,
    *,
    host_override: str | None = None,
    port_override: int | None = None,
) -> dict:
    """Resolve `sglang.launch_server` arguments for one Prefill or Decode node."""
    args: dict = dict(
        model_path=cfg.model,
        tp_size=cfg.tensor_parallel_size,
        context_length=cfg.max_model_len,
        host=host_override or node.host,
        port=port_override or node.port or default_port,
    )
    if cfg.tokenizer:
        args["tokenizer_path"] = cfg.tokenizer
    args.update(cfg.extra_args)
    args.update(tier.engine_overrides)
    args["disaggregation_mode"] = role
    args["disaggregation_transfer_backend"] = pd.transfer_backend
    if pd.ib_device is not None:
        args["disaggregation_ib_device"] = pd.ib_device
    if node.bootstrap_port is not None:
        args["disaggregation_bootstrap_port"] = node.bootstrap_port
    args.update(node.engine_overrides)

    if host_override is not None:
        args["host"] = host_override
    if port_override is not None:
        args["port"] = port_override

    if tier.num_layers is not None:
        args["json_model_override_args"] = merge_json_model_override_args(
            args.get("json_model_override_args"),
            {"num_hidden_layers": tier.num_layers},
        )
    elif isinstance(args.get("json_model_override_args"), dict):
        args["json_model_override_args"] = json.dumps(args["json_model_override_args"])
    return args


def build_pd_node_launch_spec(
    run: RunConfig,
    tier_name: str,
    role: Literal["prefill", "decode"],
    index: int = 0,
    *,
    host_override: str | None = None,
    port_override: int | None = None,
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Build `(cmd, full_env, env_overrides)` to launch one SGLang PD node (`kiln pd-node`)."""
    tier = next((t for t in run.tiers if t.name == tier_name), None)
    if tier is None:
        raise KeyError(f"Unknown tier {tier_name!r}; available: {[t.name for t in run.tiers]}")
    if tier.pd is None:
        raise ValueError(f"Tier {tier_name!r} has no 'pd' configuration block")

    pd = tier.pd
    p_args = [
        build_pd_node_server_args(run.engine, tier, pd, n, "prefill", 30100 + i)
        for i, n in enumerate(pd.prefill)
    ]
    d_args = [
        build_pd_node_server_args(run.engine, tier, pd, n, "decode", 30200 + i)
        for i, n in enumerate(pd.decode)
    ]
    validate_sglang_pd_args(run.engine.model, pd.transfer_backend, p_args, d_args)

    nodes = pd.prefill if role == "prefill" else pd.decode
    if index < 0 or index >= len(nodes):
        raise IndexError(f"{role} index {index} out of range (have {len(nodes)})")
    node = nodes[index]
    default_port = (30100 if role == "prefill" else 30200) + index
    args = build_pd_node_server_args(
        run.engine,
        tier,
        pd,
        node,
        role,
        default_port,
        host_override=host_override,
        port_override=port_override,
    )
    cmd = [sys.executable, "-m", "sglang.launch_server", *_sglang_cli_args(args)]

    full_env = bootstrap_env(os.environ)
    overrides: dict[str, str] = {
        "PYTHONPATH": full_env["PYTHONPATH"],
        "KILN_SGLANG_HOOK": full_env["KILN_SGLANG_HOOK"],
        "TORCHINDUCTOR_FX_GRAPH_CACHE": full_env["TORCHINDUCTOR_FX_GRAPH_CACHE"],
        "KILN_PD_ROLE": role,
    }
    full_env["KILN_PD_ROLE"] = role
    if pd.transfer_backend == "mooncake_tcp":
        full_env.setdefault("MC_FORCE_TCP", "1")
        overrides["MC_FORCE_TCP"] = full_env["MC_FORCE_TCP"]
    if node.gpus:
        devs = ",".join(map(str, node.gpus))
        full_env["CUDA_VISIBLE_DEVICES"] = devs
        overrides["CUDA_VISIBLE_DEVICES"] = devs
    for k, v in {**run.engine.env, **tier.env, **node.env}.items():
        full_env[str(k)] = str(v)
        overrides[str(k)] = str(v)
    return cmd, full_env, overrides


def _has_rust_sglang_router() -> bool:
    """Return True when `sglang_router` has its native Rust `sglang_router_rs` extension installed."""
    try:
        if importlib.util.find_spec("sglang_router") is None:
            return False
        return (
            importlib.util.find_spec("sglang_router_rs") is not None
            or importlib.util.find_spec("sglang_router.sglang_router_rs") is not None
        )
    except (ImportError, ValueError):
        return False


def build_router_cmd(
    pd: PDClusterConfig,
    prefill_urls: list[str],
    decode_urls: list[str],
    host: str,
    port: int,
) -> list[str]:
    """Build CLI argv to launch `sglang_router` (or `kiln.engine.pd_router` fallback)."""
    if pd.router_command:
        cmd = shlex.split(pd.router_command)
    elif _has_rust_sglang_router():
        cmd = [sys.executable, "-m", "sglang_router.launch_router"]
    elif importlib.util.find_spec("sglang_router") is None and shutil.which("sglang-router"):
        cmd = [shutil.which("sglang-router")]
    else:
        # `sglang_router` is absent or only ships Python `MiniLB` (which mismatches
        # multi-prefill bootstrap ports and crashes on `return_logprob=True` without
        # input logprobs); use kiln's built-in async HTTP PD router.
        from .pd_router import validate_fallback_policy

        validate_fallback_policy(pd.router_policy or "round_robin")
        cmd = [sys.executable, "-m", "kiln.engine.pd_router"]

    cmd += ["--pd-disaggregation", "--host", host, "--port", str(port)]
    for node, url in zip(pd.prefill, prefill_urls):
        cmd += ["--prefill", url]
        if node.bootstrap_port is not None:
            cmd.append(str(node.bootstrap_port))
    for url in decode_urls:
        cmd += ["--decode", url]
    if pd.router_policy:
        cmd += ["--policy", pd.router_policy]
    cmd += list(pd.router_extra_args)
    return cmd


class SGLangPDServerEngine(Engine):
    """Persistent SGLang `xPyD` disaggregated cluster engine."""

    def __init__(self, cfg: EngineConfig, tier: TierConfig):
        if tier.pd is None:
            raise ValueError(f"Tier {tier.name!r} requires a 'pd' configuration for SGLangPDServerEngine")
        self.cfg, self.tier = cfg, tier
        self.pd: PDClusterConfig = tier.pd

        self.prefill_args = [
            build_pd_node_server_args(cfg, tier, self.pd, n, "prefill", 30100 + i)
            for i, n in enumerate(self.pd.prefill)
        ]
        self.decode_args = [
            build_pd_node_server_args(cfg, tier, self.pd, n, "decode", 30200 + i)
            for i, n in enumerate(self.pd.decode)
        ]
        validate_sglang_pd_args(cfg.model, self.pd.transfer_backend, self.prefill_args, self.decode_args)

        self.prefill_urls = [
            n.resolved_url(30100 + i) for i, n in enumerate(self.pd.prefill)
        ]
        self.decode_urls = [
            n.resolved_url(30200 + i) for i, n in enumerate(self.pd.decode)
        ]
        self.router_port = self.pd.router_port or tier.port or 30080
        if self.pd.router_url and not self.pd.should_spawn_router():
            self.url = self.pd.router_url.rstrip("/")
        else:
            r_host = "127.0.0.1" if self.pd.router_host in ("0.0.0.0", "::") else self.pd.router_host
            self.url = self.pd.router_url.rstrip("/") if self.pd.router_url else f"http://{r_host}:{self.router_port}"

        self.total_gpus = sum(
            n.resolved_num_gpus(cfg, tier.engine_overrides) for n in self.pd.prefill
        ) + sum(
            n.resolved_num_gpus(cfg, tier.engine_overrides) for n in self.pd.decode
        )

        self.http = httpx.Client(
            trust_env=False,
            timeout=tier.timeout_s,
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
        )
        self.agentx = AgentXConfig(**tier.agentx) if tier.agentx is not None else None
        self.served_name = (
            tier.engine_overrides.get("served_model_name")
            or cfg.extra_args.get("served_model_name")
            or cfg.model
        )
        admin_key = (
            tier.engine_overrides.get("admin_api_key")
            or cfg.extra_args.get("admin_api_key")
            or os.environ.get("SGLANG_ADMIN_API_KEY")
        )
        self._admin_headers = {"Authorization": f"Bearer {admin_key}"} if admin_key else {}
        self._trace_dir: str | None = None
        self._node_procs: list[tuple[str, subprocess.Popen]] = []
        self._router_proc: subprocess.Popen | None = None
        self._log_files: list = []
        self._started = False
        self._candidate_active: bool = False
        self._baseline_graphs_dirty: bool = False

    # ---------------------------------------------------------------- lifecycle
    def _spawn_local_node(
        self, role: Literal["prefill", "decode"], idx: int, node: PDNodeConfig, args: dict
    ) -> None:
        env = bootstrap_env(os.environ)
        env["KILN_PD_ROLE"] = role
        if self.pd.transfer_backend == "mooncake_tcp":
            env.setdefault("MC_FORCE_TCP", "1")
        if node.gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, node.gpus))
        if self._trace_dir:
            env["SGLANG_TORCH_PROFILER_DIR"] = self._trace_dir
        for k, v in {**self.cfg.env, **self.tier.env, **node.env}.items():
            env[str(k)] = str(v)

        cmd = [sys.executable, "-m", "sglang.launch_server", *_sglang_cli_args(args)]
        log_path = Path(f"sglang_pd_{self.tier.name}_{role}_{idx}.log")
        lf = open(log_path, "ab")
        self._log_files.append(lf)
        print(f"[kiln] {self.tier.name} {role}[{idx}]: {shlex.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._node_procs.append((f"{role}[{idx}]", proc))

    def _wait_healthy(self, label: str, url: str, deadline: float) -> None:
        while time.time() < deadline:
            for proc_label, proc in self._node_procs:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"SGLang PD {proc_label} exited ({proc.returncode}) while waiting for {label}"
                    )
            if self._router_proc is not None and self._router_proc.poll() is not None:
                raise RuntimeError(
                    f"sglang_router exited ({self._router_proc.returncode}) while waiting for {label}"
                )
            try:
                if self.http.get(f"{url}/health", timeout=5.0).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(2.0)
        raise TimeoutError(f"{label} ({url}) did not become healthy before timeout")

    def start(self) -> None:
        if self.tier.trace_kernels:
            directory = Path(
                os.environ.get("SGLANG_TORCH_PROFILER_DIR") or Path("runs/traces") / self.tier.name
            ).resolve()
            directory.mkdir(parents=True, exist_ok=True)
            self._trace_dir = str(directory)

        t0 = time.time()
        deadline = t0 + 3600.0
        for idx, (node, args) in enumerate(zip(self.pd.prefill, self.prefill_args)):
            if node.should_spawn():
                self._spawn_local_node("prefill", idx, node, args)
        for idx, (node, args) in enumerate(zip(self.pd.decode, self.decode_args)):
            if node.should_spawn():
                self._spawn_local_node("decode", idx, node, args)

        for idx, url in enumerate(self.prefill_urls):
            self._wait_healthy(f"prefill[{idx}]", url, deadline)
        for idx, url in enumerate(self.decode_urls):
            self._wait_healthy(f"decode[{idx}]", url, deadline)

        # Verify every P and D worker has the kiln SGLang hook active.
        infos = self._broadcast_rpc(
            [(url, "kiln_info", []) for url in (*self.prefill_urls, *self.decode_urls)]
        )

        if self.pd.should_spawn_router():
            rcmd = build_router_cmd(
                self.pd,
                self.prefill_urls,
                self.decode_urls,
                self.pd.router_host,
                self.router_port,
            )
            rlog = open(Path(f"sglang_pd_{self.tier.name}_router.log"), "ab")
            self._log_files.append(rlog)
            print(f"[kiln] {self.tier.name} router: {shlex.join(rcmd)}")
            r_env = dict(os.environ)
            pkg_root = str(Path(__file__).resolve().parents[2])
            existing_pp = [p for p in r_env.get("PYTHONPATH", "").split(os.pathsep) if p]
            if pkg_root not in existing_pp:
                r_env["PYTHONPATH"] = os.pathsep.join([pkg_root, *existing_pp])
            self._router_proc = subprocess.Popen(
                rcmd,
                env=r_env,
                stdout=rlog,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self._wait_healthy("router", self.url, deadline)
        self._started = True
        print(
            f"[kiln] {self.tier.name}: PD cluster ({len(self.prefill_urls)}P + {len(self.decode_urls)}D, "
            f"{self.total_gpus} GPUs) up in {time.time() - t0:.0f}s; nodes={infos}"
        )

    def is_alive(self) -> bool:
        if not self._started:
            return False
        if self._router_proc is not None and self._router_proc.poll() is not None:
            return False
        for _, proc in self._node_procs:
            if proc.poll() is not None:
                return False
        # Probe remote/external endpoints quickly
        probe_urls = [self.url]
        for node, url in zip(self.pd.prefill, self.prefill_urls):
            if not node.should_spawn():
                probe_urls.append(url)
        for node, url in zip(self.pd.decode, self.decode_urls):
            if not node.should_spawn():
                probe_urls.append(url)
        for url in probe_urls:
            try:
                if self.http.get(f"{url}/health", timeout=5.0).status_code != 200:
                    return False
            except httpx.HTTPError:
                return False
        return True

    def shutdown(self) -> None:
        self._started = False
        shutdown_process_group(self._router_proc, timeout=60.0)
        self._router_proc = None
        for _, proc in reversed(self._node_procs):
            shutdown_process_group(proc, timeout=120.0)
        self._node_procs.clear()
        for lf in self._log_files:
            try:
                if not lf.closed:
                    lf.close()
            except Exception:
                pass
        self._log_files.clear()

    # ---------------------------------------------------------------- control plane (bypasses router)
    def _rpc_one(self, node_url: str, method: str, *args):
        r = self.http.post(
            f"{node_url}/update_weights_from_disk",
            headers=self._admin_headers,
            json={"model_path": encode_rpc(method, *args)},
        )
        body = {}
        if r.content:
            try:
                body = r.json()
            except ValueError:
                body = {"message": r.text}
        if r.status_code >= 400 or not body.get("success", False):
            msg = body.get("message") or body.get("detail") or r.text or f"HTTP {r.status_code}"
            raise RuntimeError(f"SGLang PD {node_url} {method} failed: {msg}")
        return parse_rpc_message(body.get("message"))

    def _broadcast_rpc(self, calls: list[tuple[str, str, list]]) -> list:
        if not calls:
            return []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(calls)) as pool:
            futs = [pool.submit(self._rpc_one, url, method, *args) for url, method, args in calls]
            return [f.result() for f in futs]

    def _flush_one(self, node_url: str) -> None:
        for _ in range(30):
            r = self.http.post(f"{node_url}/flush_cache", headers=self._admin_headers)
            if r.status_code == 200:
                if not r.content:
                    return
                try:
                    data = r.json()
                    if not isinstance(data, dict) or data.get("success", True):
                        return
                except ValueError:
                    return
            time.sleep(1.0)
        raise RuntimeError(f"SGLang PD {node_url} /flush_cache kept failing")

    def _reset_all_caches(self) -> None:
        urls = [*self.prefill_urls, *self.decode_urls]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(urls))) as pool:
            futs = [pool.submit(self._flush_one, u) for u in urls]
            for f in futs:
                f.result()

    def hot_reload_source(self, source: str, label: str = "candidate.py") -> None:
        calls: list[tuple[str, str, list]] = [
            (u, "kiln_hot_reload_source", [source, label, "prefill"]) for u in self.prefill_urls
        ] + [
            (u, "kiln_hot_reload_source", [source, label, "decode"]) for u in self.decode_urls
        ]
        try:
            timings = self._broadcast_rpc(calls)
        except Exception:
            # Roll back all P and D instances so partial reloads never poison the cluster.
            try:
                self._broadcast_rpc(
                    [(u, "kiln_teardown", []) for u in (*self.prefill_urls, *self.decode_urls)]
                )
                self._reset_all_caches()
            except Exception:
                pass
            raise
        self._reset_all_caches()
        self._candidate_active = True
        self._baseline_graphs_dirty = True
        nums = [t for x in timings if (t := max_rpc_timing(x)) is not None]
        if nums:
            print(f"[kiln] {self.tier.name}: PD hot reload max {max(nums):.1f}s across {len(calls)} nodes")

    def hot_reload(self, candidate_path: str) -> None:
        p = Path(candidate_path)
        self.hot_reload_source(p.read_text(encoding="utf-8"), label=p.name)

    def teardown_candidate(self) -> None:
        self._broadcast_rpc(
            [(u, "kiln_teardown", []) for u in (*self.prefill_urls, *self.decode_urls)]
        )
        self._reset_all_caches()
        self._candidate_active = False
        self._baseline_graphs_dirty = False

    def teardown_candidate_lazy(self) -> None:
        if (
            "teardown_candidate" in self.__dict__
            or type(self).teardown_candidate is not SGLangPDServerEngine.teardown_candidate
        ):
            self.teardown_candidate()
            return
        results = self._broadcast_rpc(
            [(u, "kiln_teardown_lazy", []) for u in (*self.prefill_urls, *self.decode_urls)]
        )
        self._reset_all_caches()
        self._candidate_active = False
        self._baseline_graphs_dirty = not all_sglang_baseline_valid(results)

    def ensure_baseline(self) -> None:
        if not self._baseline_graphs_dirty and not self._candidate_active:
            return
        was_active = self._candidate_active
        results = self._broadcast_rpc(
            [(u, "kiln_ensure_baseline", []) for u in (*self.prefill_urls, *self.decode_urls)]
        )
        if was_active or any_sglang_rebuilt(results):
            self._reset_all_caches()
        self._candidate_active = False
        self._baseline_graphs_dirty = False

    def needs_baseline_rebuild(self) -> bool:
        return bool(self._baseline_graphs_dirty)

    # ---------------------------------------------------------------- data plane (via router)
    def _spec_draft_gamma(self) -> int | None:
        sources = [self.cfg.extra_args, self.tier.engine_overrides, *(self.decode_args or [])]
        for src in reversed(sources):
            if not isinstance(src, dict):
                continue
            dspark_bs = src.get("speculative_dspark_block_size")
            if isinstance(dspark_bs, (int, float)) and int(dspark_bs) >= 1:
                return int(dspark_bs)
            n_draft = src.get("speculative_num_draft_tokens")
            if isinstance(n_draft, (int, float)) and int(n_draft) > 1:
                return int(n_draft) - 1
        return None

    def _has_spec(self) -> bool:
        if self._spec_draft_gamma() is not None:
            return True
        sources = [self.cfg.extra_args, self.tier.engine_overrides, *(self.decode_args or [])]
        return any(bool(src.get("speculative_algorithm")) for src in sources if isinstance(src, dict))

    def _fetch_decode_metrics_texts(self) -> list[str]:
        texts: list[str] = []
        for u in self.decode_urls:
            txt = ""
            try:
                r = self.http.get(f"{u}/metrics", timeout=2.0)
                if r.status_code == 200 and r.text:
                    txt = r.text
            except Exception:
                pass
            texts.append(txt)
        return texts

    def _generate_one_stats(self, prompt_ids: list[int], max_tokens: int) -> dict:
        r = self.http.post(
            f"{self.url}/generate",
            json={
                "input_ids": prompt_ids,
                "sampling_params": {
                    "max_new_tokens": max_tokens,
                    "temperature": 0.0,
                    "ignore_eos": True,
                },
                "stream": False,
            },
        )
        r.raise_for_status()
        body = r.json()
        meta = body.get("meta_info") or {}
        if meta.get("completion_tokens") is not None:
            ntok = int(meta["completion_tokens"])
        else:
            ids = extract_output_ids(body)
            ntok = len(ids) if ids is not None else max_tokens
        out: dict = {"tokens": ntok}
        for key in (
            "spec_verify_ct",
            "spec_accept_length",
            "spec_accept_rate",
            "spec_num_correct_drafts",
            "spec_num_proposed_drafts",
        ):
            val = meta.get(key)
            if isinstance(val, (int, float)) and math.isfinite(val):
                out[key] = float(val)
        return out

    def _generate_one(self, prompt_ids: list[int], max_tokens: int) -> int:
        return int(self._generate_one_stats(prompt_ids, max_tokens)["tokens"])

    def _aggregate_spec_metrics(
        self, stats_list: list[dict], prom_fallback: dict[str, float] | None = None
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        verify_stats = [s for s in stats_list if s.get("spec_verify_ct", 0) > 0]
        if verify_stats:
            tot_tokens = sum(int(s["tokens"]) for s in verify_stats)
            tot_verify = sum(int(s["spec_verify_ct"]) for s in verify_stats)
            out["spec_accept_length"] = tot_tokens / tot_verify
        else:
            lens = [float(s["spec_accept_length"]) for s in stats_list if "spec_accept_length" in s]
            if lens:
                out["spec_accept_length"] = sum(lens) / len(lens)

        draft_stats = [
            s
            for s in stats_list
            if s.get("spec_num_proposed_drafts", 0) > 0 and "spec_num_correct_drafts" in s
        ]
        if draft_stats:
            tot_corr = sum(float(s["spec_num_correct_drafts"]) for s in draft_stats)
            tot_prop = sum(float(s["spec_num_proposed_drafts"]) for s in draft_stats)
            out["spec_accept_rate"] = max(0.0, min(1.0, tot_corr / tot_prop))
        elif "spec_accept_length" in out and (gamma := self._spec_draft_gamma()):
            out["spec_accept_rate"] = max(0.0, min(1.0, (out["spec_accept_length"] - 1.0) / gamma))
        else:
            rates = [float(s["spec_accept_rate"]) for s in stats_list if "spec_accept_rate" in s]
            if rates:
                out["spec_accept_rate"] = max(0.0, min(1.0, sum(rates) / len(rates)))

        if prom_fallback:
            for key in ("spec_accept_length", "spec_accept_rate"):
                if key not in out and key in prom_fallback:
                    out[key] = prom_fallback[key]
        return out

    def _kernel_report(
        self, pool: concurrent.futures.ThreadPoolExecutor, requests: list[Request]
    ) -> tuple[str | None, dict | None]:
        if not self._trace_dir or not requests:
            return None, None
        all_nodes = [*self.prefill_urls, *self.decode_urls]
        try:
            for u in all_nodes:
                self.http.post(
                    f"{u}/start_profile",
                    headers=self._admin_headers,
                    json={"output_dir": self._trace_dir},
                ).raise_for_status()
            try:
                list(pool.map(lambda req: self._generate_one(req.prompt_ids, 32), requests[:4]))
            finally:
                for u in all_nodes:
                    self.http.post(f"{u}/stop_profile", headers=self._admin_headers).raise_for_status()
            return build_trace_payload(self._trace_dir)
        except Exception:
            return None, None

    def measure_requests(self, requests: list[Request], repeats: int, trace: bool) -> MeasureResult:
        """Measure concurrent requests end-to-end through the PD router."""
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()
        isl = sum(len(r.prompt_ids) for r in requests)
        workers = min(max(len(requests), 1), 32)
        gamma = self._spec_draft_gamma()
        has_spec = self._has_spec()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda r: self._generate_one(r.prompt_ids, 1), requests))
            self._reset_all_caches()
            prefill_s, ttft_s = time_http_prefill(pool, requests, self._generate_one)

            metrics_before = self._fetch_decode_metrics_texts() if (has_spec and repeats > 0) else []
            decode_runs = []
            decode_stats: list[dict] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                batch_stats = list(pool.map(lambda r: self._generate_one_stats(r.prompt_ids, r.output_len), requests))
                dt = max(time.perf_counter() - t0, 1e-9)
                ntok = sum(int(s["tokens"]) for s in batch_stats)
                decode_runs.append(ntok / dt)
                decode_stats.extend(batch_stats)
            metrics_after = self._fetch_decode_metrics_texts() if (has_spec and repeats > 0) else []

            report, trace_analysis = self._kernel_report(pool, requests) if trace else (None, None)
        decode_tps = sum(decode_runs) / len(decode_runs) if decode_runs else 0.0
        prefill_tps = isl / prefill_s
        prom_delta = (
            compute_sglang_spec_metrics_delta(metrics_before, metrics_after, gamma=gamma)
            if (has_spec and repeats > 0)
            else None
        )
        spec_metrics = self._aggregate_spec_metrics(decode_stats, prom_fallback=prom_delta) if repeats > 0 else {}
        spec_toks = (gamma + 1) if gamma else 1
        extra = build_server_replay_extra(
            requests, decode_tps, prefill_tps, [], spec_metrics, spec_tokens_per_req=spec_toks
        )
        extra["pd_topology"] = self.topology_summary()
        return MeasureResult(
            decode_tps=decode_tps,
            prefill_tps=prefill_tps,
            ttft_s=ttft_s,
            runs_decode_tps=decode_runs,
            kernel_report=report,
            trace_analysis=trace_analysis,
            extra=extra,
        )

    def topology_summary(self) -> dict:
        return {
            "prefill_instances": len(self.prefill_urls),
            "decode_instances": len(self.decode_urls),
            "total_gpus": self.total_gpus,
            "transfer_backend": self.pd.transfer_backend,
            "router_url": self.url,
        }

    def measure(self, requests: list[Request], repeats: int, trace: bool) -> MeasureResult:
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()
        if self.agentx is None:
            return self.measure_requests(requests, repeats, trace)
        artifact_root = Path("runs") / "agentx"
        artifact_root.mkdir(parents=True, exist_ok=True)
        runs: list[float] = []
        extra: dict = {"metric": "agentx_total_tput_per_gpu", "repeats": []}
        for _ in range(repeats):
            self._reset_all_caches()
            artifact_dir = tempfile.mkdtemp(prefix=f"{self.tier.name}_pd_", dir=artifact_root)
            last = run_agentx_profile(
                self.url,
                self.served_name,
                self.cfg.tokenizer or self.cfg.model,
                self.agentx,
                artifact_dir,
                self.total_gpus,
                timeout_s=max(self.tier.timeout_s, (self.agentx.benchmark_duration_s or 7200) * 3),
            )
            result = asdict(last)
            for key, value in result.items():
                if isinstance(value, float) and not math.isfinite(value):
                    result[key] = None
            extra["repeats"].append(result)
            require_valid = not self.agentx.unsafe_override
            if (require_valid and last.submission_valid is not True) or not (
                math.isfinite(last.total_tput_per_gpu) and last.total_tput_per_gpu > 0
            ):
                extra["submission_valid"] = False
                extra["pd_topology"] = self.topology_summary()
                raise InvalidBenchmark(f"Invalid AgentX PD measurement: {last.raw_path}", extra)
            runs.append(last.total_tput_per_gpu)
        extra = agentx_result_to_extra(last, extra["repeats"], self.agentx.unsafe_override)
        extra["pd_topology"] = self.topology_summary()
        return MeasureResult(
            decode_tps=sum(runs) / len(runs),
            prefill_tps=0.0,
            ttft_s=0.0,
            runs_decode_tps=runs,
            extra=extra,
        )

    def greedy_probe(
        self, prompts: list[list[int]], max_new_tokens: int
    ) -> tuple[list[list[int]], list[list[dict[int, float]]] | None]:
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()
        if "greedy_outputs" in self.__dict__:
            return self.greedy_outputs(prompts, max_new_tokens), None
        self._reset_all_caches()
        out_ids: list[list[int]] = []
        out_lps: list[list[dict[int, float]] | None] = []
        for p in prompts:
            payload = {
                "input_ids": p,
                "sampling_params": {
                    "max_new_tokens": max_new_tokens,
                    "temperature": 0.0,
                    "ignore_eos": True,
                },
                "return_logprob": True,
                "stream": False,
            }
            r = self.http.post(f"{self.url}/generate", json=payload)
            r.raise_for_status()
            data = r.json()
            ids = extract_output_ids(data)
            if ids is None:
                raise RuntimeError("SGLang PD router did not return output_ids for correctness probe")
            out_ids.append(ids)
            lps = extract_output_logprobs(data)
            out_lps.append(lps)
        return out_ids, collect_probe_logprobs(out_lps)

    def greedy_outputs(self, prompts: list[list[int]], max_new_tokens: int) -> list[list[int]]:
        return self.greedy_probe(prompts, max_new_tokens)[0]

    def extra_correctness_probe(
        self,
        prompts: list[list[int]],
        *,
        check_single_token: bool = True,
        check_sampled_speculative: bool = True,
        baseline_meta: dict | None = None,
        spec_probe_seed: int = 42,
    ) -> tuple[bool, str, dict]:
        """Run T=1 single-token and temperature=1.0 speculative smoke probes against SGLang PD."""
        if "greedy_outputs" in self.__dict__ or not prompts or not prompts[0]:
            return True, "", {}
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()
        meta: dict = {}

        if check_single_token:
            try:
                self._reset_all_caches()
                r = self.http.post(
                    f"{self.url}/generate",
                    json={
                        "input_ids": [int(prompts[0][0])],
                        "sampling_params": {
                            "max_new_tokens": 2,
                            "temperature": 0.0,
                            "ignore_eos": True,
                        },
                        "return_logprob": True,
                        "stream": False,
                    },
                )
                r.raise_for_status()
                data = r.json()
                ids = extract_output_ids(data)
                if not ids:
                    return False, "T=1 single-token probe failed: empty output_ids", meta
                lps = extract_output_logprobs(data)
                lp_err = validate_probe_logprobs([ids], collect_probe_logprobs([lps]))
                if lp_err:
                    return False, f"T=1 single-token probe failed: {lp_err}", meta
            except Exception as exc:
                return False, f"T=1 single-token probe failed: {exc}", meta

        if check_sampled_speculative and self._has_spec():
            try:
                self._reset_all_caches()
                sampled_stats: list[dict] = []
                for p in prompts[:2]:
                    r = self.http.post(
                        f"{self.url}/generate",
                        json={
                            "input_ids": p,
                            "sampling_params": {
                                "max_new_tokens": 16,
                                "temperature": 1.0,
                                "top_p": 0.95,
                                "ignore_eos": True,
                            },
                            "return_logprob": True,
                            "stream": False,
                        },
                    )
                    r.raise_for_status()
                    data = r.json()
                    ids = extract_output_ids(data)
                    if not ids:
                        return False, "Sampled speculative probe failed: empty output_ids", meta
                    lps = extract_output_logprobs(data)
                    lp_err = validate_probe_logprobs([ids], collect_probe_logprobs([lps]))
                    if lp_err:
                        return False, f"Sampled speculative probe failed: {lp_err}", meta
                    mi = data.get("meta_info") or {}
                    stat: dict = {"tokens": len(ids)}
                    for k in ("spec_verify_ct", "spec_accept_length", "spec_accept_rate"):
                        v = mi.get(k)
                        if isinstance(v, (int, float)) and math.isfinite(v):
                            stat[k] = float(v)
                    sampled_stats.append(stat)

                agg = self._aggregate_spec_metrics(sampled_stats)
                acc_len = agg.get("spec_accept_length")
                if isinstance(acc_len, (int, float)) and math.isfinite(acc_len):
                    meta["sampled_spec_accept_length"] = round(float(acc_len), 4)
                    base_len = (baseline_meta or {}).get("sampled_spec_accept_length")
                    if (
                        isinstance(base_len, (int, float))
                        and math.isfinite(base_len)
                        and float(base_len) > 1.15
                        and (float(acc_len) <= 1.01 or float(acc_len) < 0.35 * float(base_len))
                    ):
                        return (
                            False,
                            f"Sampled speculative probe collapsed: accept_length={acc_len:.3f} vs baseline {base_len:.3f}",
                            meta,
                        )
            except Exception as exc:
                return False, f"Sampled speculative probe failed: {exc}", meta

        return True, "", meta
