"""AnimateDiff-based video generation on top of the Nubjuki SDXL LoRA."""

from __future__ import annotations

import gc
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
from diffusers import AnimateDiffSDXLPipeline, DDIMScheduler
from diffusers.models import MotionAdapter

from .generation import DEFAULT_NEGATIVE_PROMPT
from .paths import (
    DEFAULT_LORA_DIR,
    DEFAULT_LORA_WEIGHTS,
    DEFAULT_SDXL_MODEL,
    ARTIFACTS_DIR,
    ensure_artifact_dirs,
)

DEFAULT_MOTION_ADAPTER = "guoyww/animatediff-motion-adapter-sdxl-beta"
DEFAULT_VIDEO_NEGATIVE = (
    DEFAULT_NEGATIVE_PROMPT
    + ", extra limbs, extra arms, extra legs, multiple heads, disfigured, mutated, "
    + "motion blur, ghosting, stretched, melting, glitch, jpeg artifacts"
)


@dataclass
class KeyframeSpec:
    name: str
    prompt: str
    negative_prompt: str
    seed: int
    overrides: Dict[str, Any] = field(default_factory=dict)


def _normalize_entry(entry: dict, base_negative: str) -> KeyframeSpec:
    key = (
        entry.get("name")
        or entry.get("keyframe")
        or entry.get("keyframe_number")
        or entry.get("frame")
        or entry.get("id")
    )
    if key is None:
        raise ValueError(f"Missing keyframe name/id in entry: {entry}")

    prompt = entry.get("prompt") or entry.get("text")
    if not prompt:
        raise ValueError(f"Missing prompt in entry: {entry}")

    negative = entry.get("negative_prompt") or entry.get("negative") or base_negative
    seed = int(entry.get("seed", 0))

    overrides = entry.get("overrides", {}) or {}

    return KeyframeSpec(
        name=str(key),
        prompt=str(prompt),
        negative_prompt=str(negative),
        seed=seed,
        overrides=overrides,
    )


def load_keyframes(path: Path) -> tuple[list[KeyframeSpec], dict]:
    """Load keyframes from JSON/JSONL with optional defaults and global negative prompt."""
    path = path.expanduser()
    suffix = path.suffix.lower()
    defaults: dict = {}
    base_negative = DEFAULT_VIDEO_NEGATIVE
    raw_entries: Iterable[dict]

    if suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            defaults = data.get("defaults", {}) or {}
            base_negative = data.get("negative_prompt", base_negative)
            raw_entries = data.get("keyframes") or data.get("frames") or []
        elif isinstance(data, list):
            raw_entries = data
        else:
            raise ValueError("JSON must be an object with keyframes or an array of entries.")
    elif suffix in {".jsonl", ".ndjson"}:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
        raw_entries = [json.loads(line) for line in lines]
    else:
        raise SystemExit(f"Unsupported keyframe file type: {path.suffix}. Use .json or .jsonl")

    specs = [_normalize_entry(item, base_negative) for item in raw_entries]

    def _order(spec: KeyframeSpec) -> tuple[int, str]:
        try:
            return (int(spec.name), spec.name)
        except ValueError:
            return (0, spec.name)

    specs.sort(key=_order)
    return specs, defaults


def build_pipeline(
    base_model_path: Path | str = DEFAULT_SDXL_MODEL,
    motion_adapter_id: str = DEFAULT_MOTION_ADAPTER,
    lora_path: Path | str | None = None,
    lora_scale: float = 0.8,
    device: str = "cuda",
) -> AnimateDiffSDXLPipeline:
    """Load SDXL base + AnimateDiff motion adapter + Nubjuki LoRA."""
    lora_path = lora_path or DEFAULT_LORA_WEIGHTS
    base_model_str = str(base_model_path)
    motion_adapter_id = str(motion_adapter_id)
    torch_dtype = torch.float16 if ("cuda" in device or "mps" in device) else torch.float32

    adapter = MotionAdapter.from_pretrained(
        motion_adapter_id,
        torch_dtype=torch_dtype,
    )

    scheduler = DDIMScheduler.from_pretrained(
        base_model_str,
        subfolder="scheduler",
        clip_sample=False,
        timestep_spacing="linspace",
        beta_schedule="linear",
        steps_offset=1,
    )

    pipe = AnimateDiffSDXLPipeline.from_pretrained(
        base_model_str,
        motion_adapter=adapter,
        scheduler=scheduler,
        torch_dtype=torch_dtype,
        variant="fp16" if torch_dtype == torch.float16 else None,
        use_safetensors=True,
    )

    # Use model CPU offloading for better memory management
    # This moves models to CPU when not in use, freeing GPU memory
    pipe.enable_model_cpu_offload(device=device if device != "cuda" else 0)

    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()

    lora_dir = str(Path(lora_path).parent)
    lora_name = Path(lora_path).name
    pipe.load_lora_weights(
        lora_dir,
        weight_name=lora_name,
        adapter_name="nubjuki",
    )
    pipe.fuse_lora(lora_scale=lora_scale)
    return pipe


def _resolve_override(
    keyframe: KeyframeSpec,
    key: str,
    cli_default: Any,
    file_defaults: dict,
) -> Any:
    return keyframe.overrides.get(key, file_defaults.get(key, cli_default))


def write_video_if_possible(shot_dir: Path, fps: int) -> None:
    """Call ffmpeg to encode frames into anim.mp4 if available."""
    png_pattern = str(shot_dir / "frame_%04d.png")
    out_video = shot_dir / "anim.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-r",
        str(fps),
        "-i",
        png_pattern,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_video),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        print(f"[WARN] ffmpeg not found; skipping video encode for {shot_dir}")
    except subprocess.CalledProcessError as exc:
        print(f"[WARN] ffmpeg failed for {shot_dir}: {exc}")


def generate_animation(
    keyframes_file: Path,
    output_dir: Path,
    fps: int = 8,
    frames_per_shot: int = 16,
    width: int = 1024,
    height: int = 1024,
    steps: int = 20,
    guidance: float = 7.0,
    device: str = "cuda",
    base_model: Path | str = DEFAULT_SDXL_MODEL,
    motion_adapter: str = DEFAULT_MOTION_ADAPTER,
    lora_path: Path | str | None = None,
    lora_scale: float = 0.8,
    make_video: bool = True,
) -> list[Path]:
    """Generate per-keyframe shots using AnimateDiff + Nubjuki LoRA."""
    ensure_artifact_dirs()
    specs, file_defaults = load_keyframes(keyframes_file)
    output_dir = output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = build_pipeline(
        base_model_path=base_model,
        motion_adapter_id=motion_adapter,
        lora_path=lora_path,
        lora_scale=lora_scale,
        device=device,
    )

    written: list[Path] = []
    for idx, spec in enumerate(specs):
        shot_frames = _resolve_override(spec, "frames", frames_per_shot, file_defaults)
        shot_steps = _resolve_override(spec, "steps", steps, file_defaults)
        shot_guidance = _resolve_override(spec, "guidance", guidance, file_defaults)
        shot_width = _resolve_override(spec, "width", width, file_defaults)
        shot_height = _resolve_override(spec, "height", height, file_defaults)
        shot_fps = _resolve_override(spec, "fps", fps, file_defaults)

        shot_dir = output_dir / f"shot_{idx:02d}_{spec.name}"
        shot_dir.mkdir(parents=True, exist_ok=True)

        gen = torch.Generator(device=device).manual_seed(spec.seed)
        result = pipe(
            prompt=spec.prompt,
            negative_prompt=spec.negative_prompt,
            num_inference_steps=shot_steps,
            guidance_scale=shot_guidance,
            width=shot_width,
            height=shot_height,
            num_frames=shot_frames,
            generator=gen,
        )
        frames = result.frames[0]
        for frame_idx, frame in enumerate(frames):
            frame_path = shot_dir / f"frame_{frame_idx:04d}.png"
            frame.save(frame_path)
            written.append(frame_path)

        if make_video:
            write_video_if_possible(shot_dir, fps=shot_fps)

        print(
            f"✓ shot {idx:02d} ({spec.name}): {len(frames)} frames at {shot_width}x{shot_height}, steps={shot_steps}, guidance={shot_guidance}"
        )

        # Aggressive memory cleanup between shots
        del result, frames, gen
        gc.collect()
        if torch.cuda.is_available() and "cuda" in device:
            torch.cuda.empty_cache()

    return written


def cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate animated shots from keyframe prompts using AnimateDiff + Nubjuki LoRA."
    )
    parser.add_argument("--keyframes", required=True, type=Path, help="Path to keyframe JSON/JSONL.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for outputs.")
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--frames-per-shot", type=int, default=16)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=7.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--base-model", type=Path, default=DEFAULT_SDXL_MODEL)
    parser.add_argument("--motion-adapter", default=DEFAULT_MOTION_ADAPTER)
    parser.add_argument("--lora-path", type=Path, default=DEFAULT_LORA_WEIGHTS)
    parser.add_argument("--lora-scale", type=float, default=0.8)
    parser.add_argument("--no-video", action="store_true", help="Skip mp4 encoding (pngs only).")

    args = parser.parse_args()
    generate_animation(
        keyframes_file=args.keyframes,
        output_dir=args.output_dir,
        fps=args.fps,
        frames_per_shot=args.frames_per_shot,
        width=args.width,
        height=args.height,
        steps=args.steps,
        guidance=args.guidance,
        device=args.device,
        base_model=args.base_model,
        motion_adapter=args.motion_adapter,
        lora_path=args.lora_path,
        lora_scale=args.lora_scale,
        make_video=not args.no_video,
    )


if __name__ == "__main__":
    cli()
