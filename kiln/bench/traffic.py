"""Traffic profiles.

TKCC's key fidelity point: measure on REAL traffic, not random tensors (random data
activates 13-38% more MoE experts than real traffic). Record a sample of production
requests as JSONL: {"prompt_ids": [...], "output_len": 700}  or {"prompt": "...", "output_len": 700}.

For Diffusion/Omni workloads, record media requests as JSONL with fields such as
{"task": "fl2va", "prompt": "...", "width": 768, "height": 512, "num_frames": 49, "fps": 24}.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Request:
    prompt_ids: list[int]
    output_len: int


@dataclass
class MediaRequest:
    """One Diffusion/Omni generation request (video, image, audio, or joint audio-video)."""

    task: str = "fl2va"
    prompt: str = ""
    negative_prompt: str = ""
    width: int = 768
    height: int = 512
    num_frames: int = 49
    fps: int = 24
    duration_s: float | None = None
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    seed: int | None = None
    first_frame_path: str | None = None
    last_frame_path: str | None = None
    ref_images: list[str] = field(default_factory=list)
    ref_video: str | None = None
    ref_audio: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_duration_s(self) -> float:
        """Return target media duration in seconds, derived from `duration_s` or `num_frames / fps`."""
        if self.duration_s is not None and self.duration_s > 0:
            return float(self.duration_s)
        if self.fps > 0 and self.num_frames > 0:
            return float(self.num_frames) / float(self.fps)
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task": self.task,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "width": self.width,
            "height": self.height,
            "num_frames": self.num_frames,
            "fps": self.fps,
            "duration_s": self.duration_s,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "seed": self.seed,
            "first_frame_path": self.first_frame_path,
            "last_frame_path": self.last_frame_path,
            "ref_images": list(self.ref_images),
            "ref_video": self.ref_video,
            "ref_audio": self.ref_audio,
            "extra": dict(self.extra),
        }
        return out


_MEDIA_TRAFFIC_KEYS: frozenset[str] = frozenset(
    {
        "task",
        "negative_prompt",
        "width",
        "height",
        "num_frames",
        "fps",
        "duration_s",
        "num_inference_steps",
        "guidance_scale",
        "first_frame_path",
        "last_frame_path",
        "ref_images",
        "ref_video",
        "ref_audio",
    }
)

_KNOWN_MEDIA_ROW_KEYS: frozenset[str] = _MEDIA_TRAFFIC_KEYS | frozenset(
    {"prompt", "seed", "steps", "extra"}
)

_SYNTH_MEDIA_SCENES: tuple[str, ...] = (
    "A cinematic dolly shot through a rain-lit Tokyo alleyway with neon reflections and distant street ambience",
    "Slow aerial tracking shot over misty mountain ridges at sunrise with gentle wind and birdsong",
    "Close-up of waves crashing against volcanic basalt cliffs in golden hour light with ocean roar",
    "A jazz quartet performing inside a warm candlelit studio with upright bass and brushed snare drums",
    "Time-lapse of cumulus clouds sweeping across a desert canyon as shadows lengthen across red sandstone",
    "A kinetic paper lantern floating down a quiet river at dusk with soft rippling water sounds",
)


def load_traffic(path: str | Path, limit: int | None = None, tokenizer=None,
                 model_name: str | None = None) -> list[Request]:
    reqs: list[Request] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ids = row.get("prompt_ids")
        if ids is None:
            if tokenizer is None and model_name:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            if tokenizer is None:
                raise ValueError("text prompts need a tokenizer")
            ids = tokenizer.encode(row["prompt"])
        reqs.append(Request(prompt_ids=ids, output_len=int(row["output_len"])))
        if limit and len(reqs) >= limit:
            break
    return reqs


def synth_traffic(path: str | Path, n: int = 32, isl: int = 1024, osl: int = 256,
                  shared_prefix: int = 256, seed: int = 0) -> None:
    """Synthetic placeholder only. Replace with recorded traffic for real runs."""
    rng = random.Random(seed)
    prefix = [rng.randrange(1000, 30000) for _ in range(shared_prefix)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for _ in range(n):
            body = [rng.randrange(1000, 30000) for _ in range(max(isl - shared_prefix, 1))]
            f.write(json.dumps({"prompt_ids": prefix + body,
                                "output_len": max(1, int(rng.gauss(osl, osl * 0.2)))}) + "\n")


def is_media_traffic_file(path: str | Path) -> bool:
    """Return True if `path` is a JSONL file whose first non-empty record is a media request."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                if not isinstance(row, dict):
                    return False
                if any(k in row for k in _MEDIA_TRAFFIC_KEYS):
                    return True
                if "prompt_ids" in row or "output_len" in row:
                    return False
                return False
    except (OSError, ValueError):
        return False
    return False


def load_media_traffic(path: str | Path, limit: int | None = None) -> list[MediaRequest]:
    """Load Diffusion/Omni `MediaRequest` items from a JSONL file."""
    if limit is not None and limit <= 0:
        return []
    reqs: list[MediaRequest] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object in media traffic file, got {type(row).__name__}")
        raw_steps = row.get("num_inference_steps")
        if raw_steps is None and "steps" in row:
            raw_steps = row.get("steps")
        raw_extra = row.get("extra")
        extra: dict[str, Any] = dict(raw_extra) if isinstance(raw_extra, dict) else {}
        for k, v in row.items():
            if k not in _KNOWN_MEDIA_ROW_KEYS:
                extra.setdefault(k, v)
        ref_imgs = row.get("ref_images")
        reqs.append(
            MediaRequest(
                task=str(row.get("task") or "fl2va"),
                prompt=str(row.get("prompt") or ""),
                negative_prompt=str(row.get("negative_prompt") or ""),
                width=int(row.get("width", 768)),
                height=int(row.get("height", 512)),
                num_frames=int(row.get("num_frames", 49)),
                fps=int(row.get("fps", 24)),
                duration_s=float(row["duration_s"]) if row.get("duration_s") is not None else None,
                num_inference_steps=int(raw_steps) if raw_steps is not None else None,
                guidance_scale=float(row["guidance_scale"]) if row.get("guidance_scale") is not None else None,
                seed=int(row["seed"]) if row.get("seed") is not None else None,
                first_frame_path=str(row["first_frame_path"]) if row.get("first_frame_path") is not None else None,
                last_frame_path=str(row["last_frame_path"]) if row.get("last_frame_path") is not None else None,
                ref_images=[str(x) for x in ref_imgs] if isinstance(ref_imgs, (list, tuple)) else [],
                ref_video=str(row["ref_video"]) if row.get("ref_video") is not None else None,
                ref_audio=str(row["ref_audio"]) if row.get("ref_audio") is not None else None,
                extra=extra,
            )
        )
        if limit is not None and len(reqs) >= limit:
            break
    return reqs


def synth_media_traffic(
    path: str | Path,
    n: int = 6,
    task: str = "fl2va",
    width: int = 768,
    height: int = 512,
    num_frames: int = 49,
    fps: int = 24,
    steps: int = 20,
    seed: int = 42,
) -> None:
    """Write deterministic synthetic Diffusion/Omni JSONL traffic for dry runs and smoke tests."""
    rng = random.Random(seed)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    duration_s = round(float(num_frames) / float(fps), 4) if (fps > 0 and num_frames > 1) else None
    camera_moves = ("steady tracking", "slow push-in", "subtle pan left", "orbital sweep")
    lighting_tags = ("natural daylight", "warm dusk", "overcast softbox", "high-contrast moonlight")
    with p.open("w", encoding="utf-8") as f:
        for i in range(max(0, int(n))):
            base = _SYNTH_MEDIA_SCENES[i % len(_SYNTH_MEDIA_SCENES)]
            cam = rng.choice(camera_moves)
            light = rng.choice(lighting_tags)
            row = {
                "task": task,
                "prompt": f"{base}, {cam}, {light}",
                "negative_prompt": "blurry, distorted, low quality, flickering artifacts",
                "width": int(width),
                "height": int(height),
                "num_frames": int(num_frames),
                "fps": int(fps),
                "duration_s": duration_s,
                "num_inference_steps": int(steps),
                "guidance_scale": 5.0,
                "seed": int(seed) + i,
            }
            f.write(json.dumps(row) + "\n")


def media_request_bucket_label(req: MediaRequest) -> str:
    """Build a canonical shape/task bucket label for grouping media latency telemetry."""
    raw_task = (req.task or "media").strip().lower()
    task = re.sub(r"[^a-z0-9_]+", "_", raw_task).strip("_") or "media"
    if req.width > 0 and req.height > 0:
        if req.num_frames > 1:
            return f"{task}_{req.width}x{req.height}_{req.num_frames}f"
        return f"{task}_{req.width}x{req.height}"
    dur = req.effective_duration_s
    if dur > 0:
        return f"{task}_{dur:g}s"
    return task
