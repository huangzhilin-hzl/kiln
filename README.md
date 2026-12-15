# kiln 🔥

**Continual agentic compilation for LLM inference** — a DIY implementation of [Together Compiler (TKCC)](https://cdn.prod.website-files.com/69654e88dce9154b5f1206dd/6aeb3e27b0a7e915c3091fde_Together-AI_Together-Compiler.pdf).

Parallel coding agents rewrite a model's forward pass; each candidate is **hot-reloaded into a persistent vLLM or SGLang engine**, checked for greedy correctness, and benchmarked on **real traffic** across two tiers.

```
             ┌──────────── kiln agents (N in parallel) ─────────────┐
             │ agent_1   agent_2   agent_3 ...   ⇄  shared board    │
             └──────┬──────────────────────────────────────────────┘
                    │ kiln submit forward.py --tier fast|slow
             ┌──────▼──────────── kiln serve (job server) ──────────┐
             │  fast tier queue           slow tier queue           │
             │  ┌────────────────┐        ┌────────────────┐        │
             │  │ persistent eng │        │ persistent eng │        │
             │  │ N layers+trace │        │ all layers     │        │
             │  └────────────────┘        └────────────────┘        │
             │  hot_reload → correctness → measure → teardown       │
             └──────────────────────────────────────────────────────┘
   kiln probe / costmodel ──> calibrates hardware & picks TP/EP/DP config
```

## Quickstart (laptop, mock engine)

```bash
uv venv && uv pip install -e '.[dev]'
.venv/bin/kiln synth-traffic
.venv/bin/kiln serve -c configs/mock.yaml &
echo 'SPEEDUP = 1.08' > /tmp/c.py
.venv/bin/kiln submit /tmp/c.py --tier fast --title "Mock speedup check" --wait
.venv/bin/kiln status && .venv/bin/kiln leaderboard --tier fast
.venv/bin/pytest -q
```

Describe an experiment with three optional fields, for example
`--base-version v44 --title "Fuse decode QK norm and RoPE" --experiment-type shadow`.
Use `--base-version` for the starting version, `--title` for the change, and `--experiment-type` for how you test it.
Chinese and English labels are supported. Keep the rationale, evidence, and plan in `--note`. Use `--parent` or `checkout` to record actual job lineage.

`submit`, `merge --submit`, and `micro` accept these fields. `micro --promote-fast` and tier promotions carry them forward.
`promote` accepts individual overrides. The HTTP fields are `base_version`, `title`, and `experiment_type`.

## GPU Workflow

### 1. Install

```bash
uv venv --python 3.12
# vLLM engine
uv pip install --extra-index-url https://wheels.vllm.ai/20d8574efbca8d3e22ab1bc497c71f31ad2a7153 -e '.[gpu,dev]'
# or SGLang engine
uv pip install -e '.[sglang,dev]'

# AgentX harness in a separate venv (pinned `agentx-harness==1.0.12` conflicts with vLLM's Pillow)
uv venv --python 3.12 .venv-agentx
uv pip install --python .venv-agentx/bin/python -e '.[agentx]'
export PATH="$PWD/.venv/bin:$PWD/.venv-agentx/bin:$PATH"
```

Keep `.venv-agentx/bin` on `PATH` (or set `agentx.binary` in the slow tier config) so the server can invoke `agentx`.

### 2. Pick a config & workload

| Config | Setup |
|---|---|
| `configs/mock.yaml` | CPU dry run (no GPU) |
| `configs/mock_diffusion.yaml` | CPU dry run for Diffusion/Omni (`e2e_latency_s`, no GPU) |
| `configs/minimax_h3_vllm_omni.yaml` | Generic 4-GPU vLLM-Omni MiniMax-H3 (`fl2va`, USP=4, FP8, `tile` VAE, 2 GiB AdaLN cache) |
| `configs/minimax_h3_b300_vllm_omni.yaml` | 1×8 B300 concurrent 4+4 vLLM-Omni MiniMax-H3 (BF16 no-offload, USP=4, `TRTLLM_ATTN`, regional compile, `tile` VAE, 2 GiB AdaLN cache) |
| `configs/minimax_h3_h20_3e_vllm_omni.yaml` | 1×8 H20-3e concurrent 4+4 vLLM-Omni MiniMax-H3 (online FP8 no-offload, USP=4, `FLASH_ATTN`, regional compile, `tile` VAE) |
| `configs/minimax_h3_2gpu_vllm_omni.yaml` | 2-GPU 80 GB (A100/H100) TP2 + `text_encoder` layerwise offload (w/ drop-in 2× RTX 5090/4090 DLO override notes) |
| `configs/minimax_h3_sglang_diffusion.yaml` | 4-GPU SGLang Diffusion MiniMax-H3 (`MiniMaxH3Pipeline`, SP=4/Ulysses=4, FP8, 8-step `fast` + full-step `slow` + cold retest) |
| `configs/llama1b_vllm.yaml` / `configs/llama1b_sglang.yaml` | 2-GPU vLLM or SGLang (`fast` + `slow`) |
| `configs/dsv41_flash_h20_1node.yaml` | 1×8 H20-3e, shared TP8 `vllm serve` (recommended single-node) |
| `configs/dsv41_flash_h20_1node_tp4.yaml` | 1×8 H20-3e, concurrent TP4+TP4 w/ Engram CPU offload (≥400 GB free RAM) |
| `configs/dsv41_flash_h20.yaml` | 2×8 H20-3e, parallel TP8 `fast` (Node 0) + TP8 `slow` (Node 1) |
| `configs/dsv41_flash_h20_sglang_pd.yaml` | SGLang PD disaggregation (`fast_prefill` + `fast_decode` + `1P1D` Mooncake + `sglang_router`) |
| `configs/glm53_flash_h20_4p1d_tp8.yaml` | 40-GPU H20 `4P1D` (`language_only` slice of 41-GPU `1E4P1D`), SGLang `GLM-5.3-Flash` (`32P` TP8/CP8 page-sharded + `8D` TP8/DP8, Humming W4A8 + `flashmla_kv` + `mamba_tiered_lru` HiCache + NEXTN `5/1/6`) |
| `configs/glm53_flash_h20_3e_4p1d_tp4.yaml` | 20-GPU H20-3e `4P1D` (plus 1×8 concurrent 4+4 `fast_decode`/`fast_prefill`), SGLang `GLM-5.3-Flash` (`16P` TP4/CP4 page-sharded + `4D` TP4/DP4, Humming W4A8 + `flashmla_kv` + `mamba_tiered_lru` HiCache + NEXTN `3/1/4`) |
| `configs/ergo_b300.yaml` | 1×8 B300 (or 2×8), Amazon Ergo (`Amazon-FMR/Ergo`) TP8+EP8 `deep_gemm_mega_moe` + selective FP8 KV + DSpark K=8 |
| `configs/ergo_h20_3e.yaml` | 1×8 H20-3e (or 2×8), Amazon Ergo (`Amazon-FMR/Ergo` MXFP4) TP8+EP8 `marlin` + BF16 KV + DSpark K=8 |
| `configs/inkling2_mini_h20_3e_sglang.yaml` | 1×8 H20-3e, SGLang `Inkling-2-Mini` concurrent TP4+EP4 (`fast` GPUs 0–3 + `slow` GPUs 4–7) `fa4` + SM90 `marlin` + DSpark |
| `configs/qwen4_35b_a3b_h20_3e_sglang.yaml` | 1×8 H20-3e, SGLang `Qwen4-35B-A3B-FP8` concurrent TP4+EP4 (`fast` GPUs 0–3 + `slow` GPUs 4–7), FlashInfer GDN + FP8 QSA indexer + on-HBM PLE + `NEXTN` MTP |
| `configs/qwen4_35b_a3b_b300_sglang.yaml` | 4× B300 (on 1×8 B300), SGLang `Qwen4-35B-A3B-NVFP4` concurrent TP2+EP2 (`fast` GPUs 0–1 + `slow` GPUs 2–3), FlashInfer GDN + FP8 QSA indexer + on-HBM PLE + `NEXTN` MTP |

Both engines share the AgentX workload (`semianalysisai/cc-traces-weka-062126`, seed 42): `fast` replays offline requests exported with `kiln agentx-export`, while `slow` runs live `agentx profile` against `vllm_server` or `sglang_server`.

```bash
kiln agentx-export --tokenizer /path/to/model --max-context 262144
```

### 3. Smoke-test hot reload

```bash
python -m scripts.smoke_vllm -c configs/dsv41_flash_h20_1node.yaml --tier fast
python -m scripts.smoke_sglang -c configs/llama1b_sglang.yaml --tier fast
```

### 4. Serve & launch agents

```bash
# Single-node (serves both tiers)
kiln serve -c configs/dsv41_flash_h20_1node.yaml

# Or 2-node (Node 0 runs fast + server; Node 1 runs slow worker)
kiln serve -c configs/dsv41_flash_h20.yaml --tiers fast --host 0.0.0.0
kiln worker -c configs/dsv41_flash_h20.yaml --tier slow --server http://<NODE0_IP>:8765

# Verify readiness, run baseline, and launch parallel agents
kiln status
kiln submit candidates/baseline_forward.py --tier fast --wait
kiln agents -c configs/dsv41_flash_h20_1node.yaml
```

- Multi-node requires a shared `KILN_TOKEN` on a private network (submissions execute Python over HTTP).
- `agents.slots` mixes `agy`, `codex`, `claude`, and custom CLIs (or use `agents.command` + `models`, with `synthesizer_slot: true` or `role: synthesizer` for dedicated ensembling); preview with `kiln agents -c <config> --dry-run`. Agents coordinate via `kiln submit / status / board / leaderboard / archive / checkout / merge / micro / hw`, and run state persists under `runs/<name>/`.

## Lock-Free Micro Sandbox, Lineage & Orthogonal Ensembling

```bash
# 1. Pre-screen custom kernels without waiting on the fast/slow engine lock
kiln micro-snapshots
kiln micro forward.py --snapshot moe --ncu --promote-fast --wait

# 2. Multi-island archive (regimes M<=48 / 65..256 / M>512 & submodule islands) + lineage
kiln archive --tier fast
kiln checkout <job_id> -o forward.py
kiln diff <child_job_id>
kiln lineage <job_id>

# 3. Synthesize orthogonal winners (or asymmetric Prefill + Decode winners) into one composite forward.py
kiln merge <job_a> <job_b> -o forward.py --submit --tier fast --wait
kiln merge --prefill <prefill_job> --decode <decode_job> -o forward.py --submit --tier slow --wait
```

## Prefill-Decode (PD) Disaggregation (SGLang + Mooncake)

The four-pod example uses three DNS names. Point `kiln-control` at the Kiln server on port 18765, `kiln-prefill` at the prefill pod on ports 31401 and 8998, and `kiln-decode` at the decode pod on port 31402. Use a separate name per replica when scaling. The launch commands in the config can also use your own pod addresses.

The example selects `round_robin`, which both the native SGLang router and the built-in fallback support. The fallback also supports `random`. Install the native router for `cache_aware` or `power_of_two`.

```bash
# Launch hook-enabled Prefill and Decode servers on their respective GPU pods
kiln pd-node -c configs/dsv41_flash_h20_sglang_pd.yaml --role prefill --host 0.0.0.0
kiln pd-node -c configs/dsv41_flash_h20_sglang_pd.yaml --role decode  --host 0.0.0.0

# Search asymmetric xPyD topologies & KV transfer overhead before deployment
kiln costmodel --model deepseek-v4.1-flash -p profiles/h20_3e_hw_profile.json --disagg --cluster-gpus 16
```

## vLLM-Omni & SGLang Diffusion Tuning

Kiln supports continual agentic optimization of Diffusion and Omni pipelines (`vllm_omni_server` and `sglang_diffusion_server`), with offload-safe hot reload via `OmniContext`, diffusion kernel attribution, large-sequence/5D `kiln micro` snapshots, and latency/FPS/RTF tracking.

### CPU mock diffusion quickstart

```bash
.venv/bin/kiln synth-traffic --kind diffusion --out traffic/sample_diffusion.jsonl
.venv/bin/kiln serve -c configs/mock_diffusion.yaml &
.venv/bin/kiln submit candidates/baseline_diffusion_forward.py --tier fast --wait
.venv/bin/kiln leaderboard --tier fast --sort e2e_latency_s
```

### MiniMax-H3 configs, smoke tests & cost model

```bash
# Optional Diffusion/Omni extras
uv pip install -e '.[vllm-omni,media,dev]'          # vLLM-Omni
uv pip install -e '.[sglang-diffusion,media,dev]'   # SGLang Diffusion

# Smoke-test hot reload, probe parity, and teardown before `kiln serve`
python -m scripts.smoke_vllm_omni -c configs/minimax_h3_vllm_omni.yaml --tier fast
python -m scripts.smoke_sglang_diffusion -c configs/minimax_h3_sglang_diffusion.yaml --tier fast

# Rank Ulysses/Ring SP, TP, and layerwise-offload topologies for MiniMax-H3
kiln costmodel --model minimax-h3 -p profiles/h20_3e_hw_profile.json --max-chips 8
```

- Production MiniMax-H3 recipes (`configs/minimax_h3_vllm_omni.yaml`, `configs/minimax_h3_sglang_diffusion.yaml`) use 4-GPU USP/SP4 FP8 with 8-step `fast` screening and full-step `slow` verification (`final_cold_retest: true`). Never enable `--use-fsdp-inference true` on MiniMax-H3 (known silent corruption) or layerwise CPU offload on unified-memory nodes (e.g. GB10).
- `kiln agents -c <diffusion_config>` automatically switches agent workspaces to `kiln/agents/prompt_diffusion.md`, diffusion role prompts, and `candidates/baseline_diffusion_forward.py`.

### Lossless vs `KILN_ALLOW_LOSSY` gating

Diffusion candidates implement `make_forward(model, omni_ctx=None)` and optional `restore(model, omni_ctx=None)` (see `candidates/baseline_diffusion_forward.py`) plus modular `@kiln_patch(..., phase="denoise|dit_attn|text_encode|vae_decode|audio_vae|cache_policy|offload_policy")`.

- **Lossless (default):** deterministic seeded probes enforce latent cosine/RMSE/max-abs parity, exact media contract (`width`, `height`, `fps`, `frames`), video SSIM (`min_ssim`) + PSNR (`min_psnr_db`) + two-sided sharpness/temporal/luma bounds, and audio RMS/SNR/Mel-L1.
- **Lossy opt-in (`KILN_ALLOW_LOSSY = True` or `phase="cache_policy"`):** intended for deliberate caching/sparsity schedule changes (Cache-DiT/TaylorSeer, SubBlock/VSA/RainFusion). Enforces non-collapse latent floor, two-sided video sharpness/temporal/luma bounds + `lossy_min_ssim`, and audio RMS/SNR/Mel-L1 while treating PSNR as diagnostic (the same diagnostic-PSNR rule applies to cross-layout parallel trajectories).

## Hardware Probe & Cost Model

```bash
kiln probe -o runs/hw_profile.json --md runs/HARDWARE.md
kiln costmodel --model deepseek-v4.1-flash -p profiles/h20_3e_hw_profile.json --isl 8192 --osl 1024 --tps 40
kiln hw
```

Pre-measured profiles live in `profiles/` (`h20_3e_hw_profile.json`, `b300_hw_profile.json`).

## Candidate Contract & Results

Candidates implement `make_forward(model)` returning a replacement forward callable (or `None` when patching submodules in place) and an optional `restore(model)` for extra state; never mutate weights or buffers in place. See `candidates/baseline_forward.py`.

Archived winner `candidates/dsv41_flash_h20_tp8_forward.py` (DeepSeek-V4.1-Flash, 8× H20-3e TP8) reached `1.20x` peak on fast tier, `1.115x` on 180s slow AgentX, and `+16.7%` P90 user interactivity (`1.026x` total throughput/GPU) on official 900s InferenceX AgentX.

## Layout

| Path | Role | TKCC |
|---|---|---|
| `kiln/engine/` | Hot-reloadable vLLM (`vllm_offline`, `vllm_server`), vLLM-Omni (`vllm_omni_server`), SGLang (`sglang_offline`, `sglang_server`, `sglang_pd_server`), SGLang Diffusion (`sglang_diffusion_server`), out-of-lock C++/CUDA `prebuild`, offload-safe `OmniContext`, lazy baseline teardown, CPU `mock`, and trace diff / roofline attribution | §4.2, Fig. 3 |
| `kiln/server/` | FastAPI job queues, remote workers, token auth, crash recovery, multi-island archive (LLM M-regimes & diffusion shape buckets), cold retest, lineage, and shared board | §4.2, Fig. 5c |
| `kiln/micro/` | Lock-free isolated kernel sandbox, cold-boot layer tensor snapshots (including large-sequence & 5D diffusion tensors), `ptxas` spill & `ncu` bank-conflict counters | — |
| `kiln/patches.py` | `@kiln_patch` modular patch contract (LLM & Diffusion/Omni phases), static AST target/conflict analysis, and orthogonal candidate composer | — |
| `kiln/bench/` | LLM & media traffic replay, AgentX export & harness runner, greedy-token + logprob and Diffusion/Omni latent/video/audio correctness gates | §3, §4.1 |
| `kiln/costmodel/` | Hardware roofline prober (`kiln probe`) and LLM / Diffusion SP + offload parallelism ranker (`kiln costmodel`) | §4.3, App. D |
| `kiln/agents/` | Parallel CLI agent supervisor (respawn, 429 backoff, synthesizer slot), LLM & Diffusion prompts (`prompt.md`, `prompt_diffusion.md`), and `refs/INDEX.md` generator | §4.4 |
| `configs/`, `profiles/` | Ready-to-run LLM and MiniMax-H3 Diffusion/Omni YAML configs and measured H20-3e / B300 hardware profiles | §4.3 |
| `candidates/`, `scripts/` | LLM & Diffusion baseline contracts, archived DeepSeek-V4.1-Flash winner, and vLLM / vLLM-Omni / SGLang / SGLang Diffusion smoke tests | — |

## Limitations

- **Engines:** vLLM (checked against `20d8574`), vLLM-Omni, SGLang, and SGLang Diffusion are supported; TRT-LLM is not yet implemented.
- **Final verification:** greedy-token + logprob matching gates LLM candidates and deterministic latent/video/audio probes gate Diffusion/Omni candidates (lossless by default, or perceptual bounds under `KILN_ALLOW_LOSSY = True`); run full eval suites, KV-cache checks, or human perceptual reviews before deploying.
- **Cost model:** `kiln probe` calibrates Level 2 hardware curves; Level 3 end-to-end forward calibration is manual.
- **Ensembling:** static AST target inspection + `@kiln_patch` composition merges disjoint winners automatically (`kiln merge`), while overlapping targets still require `--allow-overlap` or manual conflict resolution.
