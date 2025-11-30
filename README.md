Visual Contest — Nubjuki LoRA
=============================

This repo trains and uses an SDXL LoRA to generate the Nubjuki mascot. It includes small helper CLIs for data prep (captions, background augmentation) and generation.

Quick start
-----------
- Install dependencies (uses uv): `uv sync` (installs `rembg` for augmentation)
- Run helpers with uv: `uv run visual-contest-augment --help`, `uv run visual-contest-generate --help`
- Train the LoRA: `uv run scripts/train.sh`
- Generate a sample: `uv run visual-contest-generate --output artifacts/samples/demo.png`

Repository layout
-----------------
- `src/visual_contest/` — Python package with data prep and generation utilities
- `scripts/` — Thin CLI wrappers and training shell script
- `config/` — Training config (`train_nubjuki_lora.toml`) and sample prompts
- `data/` — Raw and augmented datasets (ignored by git)
- `artifacts/` — Training outputs, logs, and generated samples (ignored by git)
- `sd-scripts/` — Vendored training tooling, installed as an editable dependency via uv

Data prep
---------
- Create captions next to each PNG: `uv run visual-contest-captions --image-dir data/nubjuki/frames`
- Remove backgrounds and recolor: `uv run visual-contest-augment --input-dir data/nubjuki_train/10_nubjuki --output-dir data/nubjuki_train_augmented/10_nubjuki`

Training
--------
- Config: `config/train_nubjuki_lora.toml` (outputs to `artifacts/output/nubjuki_lora`, logs to `artifacts/logs`)
- Launch: `uv run scripts/train.sh`
- Sample prompts for validation during training: `config/sample_prompts.txt`

Generation
----------
- Default settings live in `visual_contest/generation.py`; outputs land in `artifacts/samples/` by default.
- Example: `uv run visual-contest-generate --prompt "nubjuki mascot driving a red convertible on the coast"`
- Batch keyframes: provide a JSON/JSONL file with objects `{ "keyframe": 0, "prompt": "...", "negative_prompt": "...", "seed": 42 }` and run `uv run visual-contest-batch --keyframes path/to/keyframes.json --output-dir artifacts/samples/keyframes`

Animation (AnimateDiff)
-----------------------
- Uses AnimateDiff SDXL motion adapter + Nubjuki LoRA to generate short shots per keyframe.
- Example:
  ```
  uv run visual-contest-animate \
    --keyframes artifacts/keyframes.json \
    --output-dir artifacts/output/anim/nubjuki_preview \
    --fps 8 --frames-per-shot 16 \
    --width 768 --height 768 \
    --steps 20 --guidance 7.0 \
    --motion-adapter guoyww/animatediff-motion-adapter-sdxl-beta \
    --lora-scale 0.8
  ```
- Generates `shot_XX_<name>/frame_0000.png` stacks and, if ffmpeg is available, `anim.mp4` per shot. Honors per-keyframe overrides if present in the JSON (`overrides.frames`, `overrides.guidance`, `overrides.width`, `overrides.height`, `overrides.fps`, `overrides.steps`).

Notes
-----
- Large assets (`data/`, `artifacts/`, `temp/`, generated media) are ignored by git to keep handoffs small.
- The base SDXL model defaults to `stabilityai/stable-diffusion-xl-base-1.0`; override via `SDXL_MODEL_PATH` env if you have a local path/cache.
- Use the CLIs (`uv run visual-contest-augment`, etc.) instead of `python -m src...`; the package name is `visual_contest`.
