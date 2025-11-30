AnimateDiff Planning Brief
==========================

Context
-------
- Project trains/uses an SDXL LoRA for the Nubjuki mascot. Repo layout:
  - `src/visual_contest/` (augmentation, captions, single-image generation, batch keyframes, CLI dispatcher)
  - `scripts/` (thin wrappers, `train.sh`)
  - `config/train_nubjuki_lora.toml` (outputs to `artifacts/output/nubjuki_lora`, logs to `artifacts/logs`)
  - `artifacts/` (gitignored outputs/logs/samples/keyframes)
  - `sd-scripts/` vendored; installed editable via uv.
- Entry points (`pyproject.toml`): `visual-contest-{augment,captions,generate,batch}` plus `scripts/train.sh`.
- Base SDXL path assumed cached at `/home/al/.cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/462165984030d82259a11f4367a4eed129e94a7b`. LoRA weights expected at `artifacts/output/nubjuki_lora/nubjuki_lora.safetensors`.

Keyframes
---------
- `artifacts/keyframes.json` holds prompt/seeds for frames: 1,5,7,10,14,15,22. Anchor phrase is always `nubjuki mascot, small blue plush mascot wearing a white KAIST sweater`. Negative prompt: `low quality, blurry, distorted, deformed, blurry background, blank background`. Seeds chosen per frame (101,105,107,110,114,115,122).
- Batch CLI: `uv run visual-contest-batch --keyframes artifacts/keyframes.json --output-dir <dir> [--width --height --steps --guidance --device]`.

Goal for GPT-5 Pro
------------------
- Propose a concrete plan to run AnimateDiff on top of the trained Nubjuki SDXL LoRA, generating smooth video shots from the keyframe prompts (or an extended schedule).

Open Decisions / Inputs Needed
------------------------------
- Motion module choice: which SDXL AnimateDiff/MotionLoRA checkpoint to use (path or download helper); how to load alongside existing LoRA.
- Pipeline wiring: diffusers-based flow that loads SDXL base -> motion module -> Nubjuki LoRA; reuse pipeline across frames.
- Prompt scheduling: how to use `artifacts/keyframes.json` (hold per-shot prompts vs. interpolate text/CFG/steps/seed over a frame range).
- Temporal params: FPS, total frames, motion strength, step/guidance defaults; recommended low-res preview settings (e.g., 512–768px, 20–30 steps, guidance 5–7).
- Negative prompts for motion artifacts (e.g., duplicated limbs, jitter, melting).
- Output handling: frame stack to `artifacts/output/anim/<shot>/keyframe_XX.png` + optional ffmpeg encode to mp4; keep heavy outputs gitignored.
- Per-frame overrides: should schema accept per-frame width/height/steps/guidance/seed overrides?
- Validation loop: short preview clip before full render; suggested tests or sanity checks.

What we want built
------------------
- A new module/CLI (e.g., `visual_contest.animate` and `visual-contest-animate`) that:
  - Accepts keyframe JSON/JSONL, fps, total frames, resolution, steps/guidance, device.
  - Loads SDXL base, AnimateDiff motion module, then Nubjuki LoRA.
  - Generates frames to an output dir (e.g., `artifacts/output/anim/<name>/frame_%04d.png`); optionally calls ffmpeg to encode video.
  - Respects seeds/negative prompts from keyframes; optional interpolation between keyframes.
- Clear instructions for where to place/download the motion module and how to reference it in the CLI.

Notes
-----
- Data/artifacts are gitignored; do not commit motion checkpoints or renders.
- Prefer reuse of a single pipeline per run to avoid reload overhead.
- Existing batch generator is a good template for reading keyframe specs and naming outputs (`keyframe_%02d.png`).***
