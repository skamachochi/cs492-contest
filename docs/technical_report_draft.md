Title: Nubjuki on the Highway to Hell — SDXL LoRA + AnimateDiff Pipeline  
Team: _Team ID / names / student IDs_  
Course: CS492(C) Diffusion and Flow Models (Fall 2025)  
Submission: Write-up (≤4 pages, ≤10 MB); Poster separate (`Team_{ID}_poster.pdf`)

## Abstract
We fine-tune Stable Diffusion XL (SDXL) with a LoRA on a custom Nubjuki mascot dataset and pair it with an SDXL AnimateDiff motion adapter to produce music‑video style visuals for AC/DC’s “Highway to Hell.” Our goal is to create a coherent set of performance and symbolic shots featuring the Nubjuki mascot (a small blue plush goose in a white KAIST sweater) that can be cut to the song’s structure. Technically, we (1) construct a training pipeline based on sd-scripts to obtain a Nubjuki LoRA on top of SDXL, (2) build reproducible CLIs for data preparation, still image generation, and batched keyframe rendering, and (3) wire AnimateDiff SDXL motion adapters with our LoRA to generate short animated shots with per-shot overrides. Qualitatively, we find that wide and environment‑only shots are temporally stable and preserve identity well, while extreme close‑ups and complex multi‑character scenes remain challenging and prone to morphing. All code is open and reproducible via `uv` scripts, and we strictly follow the contest requirement of using only SDXL/SD2 bases and self‑provided data.

## 1. Introduction & Creative Goal
The visual generation contest asks us to explore modern diffusion‑based generative models and produce an eye‑catching visual artifact using only SDXL or SD2 as pretrained bases. Our team’s concept is a short music‑video style sequence for AC/DC’s “Highway to Hell,” starring the Nubjuki mascot. Visually, we combine:

- Performance A‑roll: Nubjuki playing guitar, drums, and vocals on stage.
- Symbolic B‑roll: convertible on desert highways, speed shots, hellfire environments, and dramatic skies.

From a technical perspective, we are constrained to SDXL/SD2, but are allowed to use LoRA, ControlNet, and other guidance networks, and to fine‑tune on our own data. We therefore focus on the following questions:

1. How far can a relatively small Nubjuki dataset be pushed via LoRA fine‑tuning on SDXL to achieve a strong, recognizable mascot at 1024×1024 resolution?  
2. How well can AnimateDiff SDXL motion adapters preserve character and scene coherence over short clips when combined with a style‑specific LoRA?  
3. What shot types (angles, framing, motion patterns) are most robust under these constraints, and which ones fail?

Our approach is to (i) collect and preprocess Nubjuki images, (ii) fine‑tune a LoRA on SDXL for the mascot, (iii) design a shot plan aligned with the music’s structure, (iv) generate keyframes and variations, and (v) animate selected shots with AnimateDiff using a flexible keyframe specification file. All tooling is implemented as command‑line utilities to make the project easily reproducible.

## 2. Data

### 2.1 Raw Data
- The `data/nubjuki/movies/` directory contains 5 short phone videos (`IMG_1481.MOV`–`IMG_1485.MOV`) that serve as the original capture of the Nubjuki mascot.  
- We extract still frames from these videos into `data/nubjuki/frames/` and manually curate them to remove obvious blurs or redundant frames.
- The curated frames directory contains 70 PNG+TXT pairs, which we treat as our base captioned image set for experimentation and analysis.

> _Note for final write‑up: briefly describe how the videos were captured (e.g., self‑recorded footage of the physical Nubjuki plush mascot) and confirm that no external IP‑protected content is used._

### 2.2 Training Subset and Augmentation
For LoRA training, we select a subset focused on clean, centered views of the mascot:

- We copy 35 representative frames (covering multiple poses, angles, and lighting conditions) into `data/nubjuki_train/10_nubjuki/`, each with an associated `.txt` caption file.
- We then apply background removal and solid background augmentation using `src/visual_contest/augmentation.py`:
  - Backgrounds: `white`, `gray`, `light`, `dark`, mapped to RGB colors in `DEFAULT_BACKGROUNDS`.
  - For each source PNG, we generate four variants with different solid backgrounds and propagate the cleaned caption text.
  - The augmented dataset resides in `data/nubjuki_train_augmented/10_nubjuki/` with 280 files, corresponding to 35 base images × 4 backgrounds × (PNG + TXT).

Caption handling:

- `src/visual_contest/captions.py` creates caption sidecars next to PNGs (if missing) using a base caption describing Nubjuki’s pose, clothing, and environment.
- `src/visual_contest/augmentation.py` includes `_clean_caption`, which removes phrases like “indoor lighting” / “studio lighting” to avoid over‑specifying lighting in the caption and encourage the model to generalize.

### 2.3 Dataset Summary
- Raw frames (`data/nubjuki/frames`): 70 frames (PNG+TXT), mixed backgrounds, used for diagnostics and experiment prompts.  
- Training set (`data/nubjuki_train/10_nubjuki`): 35 images + 35 captions selected for LoRA training.  
- Augmented training set (`data/nubjuki_train_augmented/10_nubjuki`): 140 PNGs (4 backgrounds × 35 base images) + 140 TXT captions; this is the dataset used for sd‑scripts training.
- All images are at or resized to 1024×1024 resolution via sd‑scripts bucketing.

We do not use any third‑party image datasets or reference images at inference time. All Nubjuki content originates from our own captures and augmentations.

## 3. Methods

### 3.1 System Overview
The project is implemented as a Python package `visual_contest` with CLI entrypoints:

- `visual-contest-captions` → caption creation for training data.  
- `visual-contest-augment` → background removal + solid background variants.  
- `visual-contest-generate` → single‑image SDXL+LoRA generation.  
- `visual-contest-batch` → batch keyframe rendering from JSON/JSONL specs.  
- `visual-contest-animate` → AnimateDiff‑based shot generation from keyframe specs.

The core paths and defaults are defined in `src/visual_contest/paths.py` (e.g., `DEFAULT_SDXL_MODEL`, `DEFAULT_LORA_DIR`, and `DEFAULT_LORA_WEIGHTS`), ensuring consistent use of artifacts across all scripts.

### 3.1 Models and Checkpoints
- Base: `stabilityai/stable-diffusion-xl-base-1.0` (overridable via `SDXL_MODEL_PATH`).
- LoRA: trained weights `artifacts/output/nubjuki_lora/nubjuki_lora.safetensors`.
- Motion: AnimateDiff SDXL motion adapter `guoyww/animatediff-motion-adapter-sdxl-beta`.

### 3.2 Training (LoRA)
We use sd‑scripts’ SDXL LoRA training pipeline, configured via `config/train_nubjuki_lora.toml`. Important hyperparameters:

- Base model: `stabilityai/stable-diffusion-xl-base-1.0`.  
- Resolution and bucketing:
  - Target resolution: `1024,1024`, matching SDXL’s native size.
  - Bucketing: enabled (`enable_bucket=true`) with min 256, max 2048, step 64 to handle small deviations in image size without distortion.
- Dataset:
  - `train_data_dir = "data/nubjuki_train_augmented"`, using all augmented frames.
  - `caption_extension = ".txt"` instructs sd‑scripts to use our text captions.
- Training duration:
  - `max_train_steps = 650`, chosen as a balance between underfitting (weak identity) and overfitting (loss of generalization across prompts).
- LoRA configuration (`[network_arguments]`):
  - `network_dim = 16`, `network_alpha = 16`: low‑rank LoRA to reduce overfitting on a small dataset while still allowing stylistic adaptation.
  - `network_dropout = 0.2`: adds regularization given the limited data.
  - Both UNet and text encoder are trained, allowing the LoRA to specialize both visual appearance and text conditioning.
- Optimization:
  - `learning_rate = 5e-5`, `lr_scheduler = "constant_with_warmup"`, `lr_warmup_steps = 100`.  
  - Optimizer: `AdamW8bit`, which reduces memory usage and allows training on limited VRAM GPUs.
- Mixed precision and memory:
  - `mixed_precision = "fp16"`, `no_half_vae = true` (float32 VAE to avoid NaNs).
  - `gradient_checkpointing = true`, `gradient_accumulation_steps = 1`.

We launch training with:

```bash
uv run scripts/train.sh
```

This script invokes:

```bash
uv run python sd-scripts/sdxl_train_network.py --config_file=config/train_nubjuki_lora.toml
```

The primary output is `artifacts/output/nubjuki_lora/nubjuki_lora.safetensors`, which we use for all subsequent generations.

### 3.3 Stills Generation
- Module: `src/visual_contest/generation.py`.
- Pipeline creation:
  - `create_pipeline()` loads SDXL via `DiffusionPipeline.from_pretrained` with `torch_dtype=torch.float16`, `variant="fp16"`, and `use_safetensors=True`.
  - It then calls `pipe.load_lora_weights(lora_dir, weight_name)` where `weight_name` defaults to `nubjuki_lora.safetensors`.
  - The pipeline is moved to the requested device (`cuda` by default).
- Generation:
  - `generate_image()` uses a fixed negative prompt (`low quality, blurry, distorted, deformed, blurry background, blank background`) and seeds the `torch.Generator` for reproducibility.
  - Typical settings for stills: 50 diffusion steps, guidance scale 7.5, 1024×1024 resolution.

Our default Nubjuki concert prompt encodes the mascot’s identity and context:

> “a concert stage at night, cinematic lighting, smoke and sparks, nubjuki mascot, small blue plush mascot wearing a white KAIST sweater, center stage, holding a microphone, stylized white goose with orange beak, playing an electric guitar, standing to the left”

We generate demo stills with:

```bash
uv run visual-contest-generate \
  --prompt "nubjuki mascot driving a red convertible on the coast" \
  --output artifacts/samples/demo.png \
  --steps 50 --guidance 7.5 --width 1024 --height 1024 --seed 42 \
  --lora-dir artifacts/output/nubjuki_lora
```

### 3.4 Batch Keyframes
To efficiently explore prompts for multiple planned shots, we implement `src/visual_contest/batch_generate.py`:

- Input: JSON or JSONL file containing objects with fields:
  - `keyframe` (or `frame`/`id`), `prompt`, `negative_prompt` (optional, defaults to the standard negative), and `seed`.
- Loading:
  - `_load_from_json()` and `_load_from_json_lines()` parse the file and normalize entries via `_normalize_entry()`.
  - `load_keyframes()` sorts the resulting list by keyframe index.
- Generation:
  - `generate_keyframes()` creates a shared SDXL+LoRA pipeline via `create_pipeline()` and reuses it across all keyframes to avoid reload overhead.
  - For each spec, it calls `generate_image()` and writes `keyframe_XX.png` into the given output directory.

Example command:

```bash
uv run visual-contest-batch \
  --keyframes artifacts/keyframes.json \
  --output-dir artifacts/output/keyframes \
  --steps 50 --guidance 7.5 --width 1024 --height 1024
```

This design lets us quickly iterate on shot prompts and seeds with a single command, facilitating the selection work summarized in `docs/shot_selections.md`.

### 3.5 Animation (AnimateDiff)
- Module: `src/visual_contest/animate.py`.
- Pipeline: `build_pipeline()` constructs an `AnimateDiffSDXLPipeline` as follows:
  - Load motion adapter: `MotionAdapter.from_pretrained(motion_adapter_id, torch_dtype=...)`.
  - Configure scheduler: `DDIMScheduler.from_pretrained(base_model_str, subfolder="scheduler", ...)` with linear beta schedule and `timestep_spacing="linspace"`.
  - Instantiate the AnimateDiff SDXL pipeline: `AnimateDiffSDXLPipeline.from_pretrained(base_model_str, motion_adapter=adapter, ...)`, using fp16 when running on CUDA/MPS.
  - Memory management: `enable_model_cpu_offload()`, `enable_vae_slicing()`, and `enable_vae_tiling()` to reduce GPU memory usage for multi‑frame inference.
  - LoRA: load Nubjuki LoRA from `lora_path` (defaults to `DEFAULT_LORA_WEIGHTS`) with an adapter name `"nubjuki"`, then call `pipe.fuse_lora(lora_scale)` to bake in the LoRA at a chosen scale (default 0.8).
- Negative prompt for video:
  - Start from the still‑image negative prompt and append motion‑specific terms:
    - `"extra limbs, extra arms, extra legs, multiple heads, disfigured, mutated, motion blur, ghosting, stretched, melting, glitch, jpeg artifacts"`.
- Keyframe specification:
  - `load_keyframes()` reads a JSON/JSONL file that may contain a top‑level `defaults` object and a global `negative_prompt`.
  - Each entry is normalized into a `KeyframeSpec` with fields `name`, `prompt`, `negative_prompt`, `seed`, and `overrides`.
  - Per‑shot overrides may include `frames`, `steps`, `guidance`, `width`, `height`, and `fps`.
- Frame generation:
  - `generate_animation()` loops over keyframes, resolves each hyperparameter via `_resolve_override()` using CLI defaults, file‑level defaults, and per‑shot overrides.
  - For each shot, it creates a deterministic `torch.Generator` seeded with the keyframe seed, then calls `pipe(...)` with parameters:
    - `num_frames`, `num_inference_steps`, `guidance_scale`, `width`, `height`, and prompts.
  - The resulting frame list is saved as `frame_0000.png`, `frame_0001.png`, … in `shot_XX_<name>/`.
  - If `make_video=True` and `ffmpeg` is installed, `write_video_if_possible()` encodes the PNG sequence to `anim.mp4` using H.264 (`libx264`).
  - GPU memory is aggressively reclaimed between shots via `gc.collect()` and `torch.cuda.empty_cache()`.

CLI example:

  ```bash
  uv run visual-contest-animate \
    --keyframes artifacts/final_shots_hq.json \
    --output-dir artifacts/output/anim/nubjuki_preview \
    --fps 8 --frames-per-shot 16 \
    --width 768 --height 768 \
    --steps 20 --guidance 6.8 \
    --motion-adapter guoyww/animatediff-motion-adapter-sdxl-beta \
    --lora-path artifacts/output/nubjuki_lora/nubjuki_lora.safetensors \
    --lora-scale 0.8
  ```
  Produces `shot_XX_<name>/frame_0000.png` stacks and, if `ffmpeg` is present, `anim.mp4` per shot.

## 4. Shot Planning and Prompts
Our shot design follows the music structure documented in `docs/song_structure.md` and the storyboard in `docs/highway_to_hell_shot_plan.md`. We plan 10 primary shots distributed across intro, verses, choruses, and finale:

- Performance A‑roll (Shots 1, 3, 5, 8, 9): Nubjuki on stage, singing, playing guitar, and drums.
- Symbolic B‑roll (Shots 2, 4, 6, 7, 10): car interior, highway POV, speed/dash details, literal “highway to hell,” and a cliff‑edge finale.

We create multiple JSON files in `artifacts/` (e.g., `shot01_variations_v3.json`, `shot02_variations.json`, `shot_hellfire_variations.json`, etc.). Each file contains dozens of prompt/seed combinations exploring:

- Different camera angles (wide / medium / close‑up).  
- Presence or absence of Nubjuki vs. pure environments.  
- Accessories (sunglasses, scarf), lighting (spotlights, hellfire, sunsets), and motion hints.

`docs/shot_selections.md` records the final decisions and detailed observations for each shot, including which variations were approved and which were rejected due to artifacts or storytelling issues.

Key observations from the selection process:

- **Guidance & frames:** A guidance scale around 6.2–6.5 and 16–22 frames per shot provided the best trade‑off between fidelity and stability.
- **Framing:** Wide and medium‑wide shots (band on stage, car in environment) are much more stable than extreme close‑ups of faces or instruments.
- **Elements:** Environment‑only shots (road, flames, skies, speed lines) are extremely stable and visually strong; multi‑character scenes or heavy accessories often break coherence.

## 5. Experiments & Results

### 5.1 Approved Shot Configurations
From `docs/shot_selections.md`, we summarize the most successful sequences:

- **Shot 1: Wide Band on Stage**
  - File: `shot01_variations_v3.json`, keyframe `01b_refined`, seed 2001.
  - Settings: guidance ≈6.3, frames ≈16.
  - Notes: artifacts appear in the first half, but the second half is excellent; Nubjuki playing guitar looks coherent with strong rock stage atmosphere.

- **Shot 2: Convertible Freedom (Wide)**
  - File: `shot02_variations.json`, keyframe `02d_wide`, seed 3004.
  - Settings: guidance ≈6.3, frames ≈18.
  - Notes: wide shot is stable and visually appealing; interior close‑ups from the same series suffer from color jumping and instability.

- **Shot 4: Highway POV (Endless Road)**
  - File: `shot04_variations.json`, variations 04a–04e, seeds 5001–5005.
  - Settings: guidance 6.2–6.5; frames 18–22.
  - Notes: all 5 environment‑only variations are approved; the absence of characters makes these shots extremely stable and cinematic.

- **Shot 6: Dashboard / Speedometer**
  - File: `shot06_variations.json`, variations 06a, 06b, 06d, seeds 6001, 6002, 6004.
  - Settings: guidance 6.3–6.5; frames 18–20.
  - Notes: some instability but acceptable for high‑energy rock aesthetics; extreme close‑ups are worse, while medium detail shots work better.

- **Shot 7: Highway to Hell (Centerpiece)**
  - File: `shot07_variations.json`, keyframes 07a, 07c, seeds 8001, 8003.
  - Settings: guidance 6.2–6.4; frames 20–22.
  - Notes: 07c, with the car driving toward the camera amid flames, is one of the strongest shots; wide framing with car embedded in the environment works best.

- **Shot 9f / 9h: Drummer & Hell Drums**
  - File: `shot09_variations_v2.json`, keyframes `09f_drums_wide` (seed 7006) and `09h_just_drums` (seed 7008).
  - Settings: guidance ≈6.3–6.4; frames ≈16.
  - Notes: 09f keeps Nubjuki coherent behind a moving drum set; 09h is an environment‑only “hell drums” shot, excellent for symbolic cutaways.

- **Shot 10a: Cliff Finale**
  - File: `shot10_variations.json`, keyframe `10a_cliff_wide`, seed 10001.
  - Settings: guidance ≈6.2; frames ≈16.
  - Notes: parked car on a cliff overlooking fire, strong final tableau; other finale variations are rejected due to car direction flips or incoherent morphing.

In addition, entire packs of B‑roll were approved:

- **Hellfire environments** (`shot_hellfire_variations.json`): flames, lava, gates, road, and sky shots all stable and usable.
- **Speed/motion** (`shot_speed_variations.json`): wheel, lines, asphalt, exhaust, tunnel effects all work well.
- **Stage lights** (`shot_stage_lights_variations.json`) and **dramatic skies** (`shot_sky_variations.json`) provide abundant cutaways.

### 5.2 Failure Modes
The rejected shots highlight model limitations:

- **Studio band rehearsal (Shot 8)**:
  - Multiple Nubjukis form/merge/disappear; instruments appear and vanish.
  - Conclusion: multi‑character performance scenes are highly unstable.

- **Vocals & instrument close‑ups**:
  - Vocal close‑ups show mic‑character intersections and facial artifacts.
  - Instrument close‑ups often fail to maintain consistent shapes and positions.

- **Other finale and drummer variants**:
  - Some include cars that flip direction mid‑shot, or characters with extra eyes/limbs.

Despite adding motion‑specific negatives (e.g., `extra limbs`, `ghosting`, `melting`), some of these artifacts persist, implying that either stronger regularization, more training data, or more specialized temporal constraints would be needed to fully fix them.

### 5.3 Overall Assessment
- **Technology score (self‑assessment)**:
  - Building a full SDXL LoRA training + AnimateDiff SDXL pipeline with per‑shot override support and CLIs demonstrates non‑trivial engineering effort.
  - Memory‑aware configuration (CPU offload, tiling, low‑rank LoRA) allows realistically running on limited hardware.
- **Creativity score (self‑assessment)**:
  - The pairing of a cute campus mascot with a classic rock song and a coherent shot plan (band performance + symbolic highway/hell motifs) creates a distinctive and memorable visual concept.
  - The final set of approved shots is sufficient to cut together a compelling short music video, especially when leaning on the strongest environment and wide shots.

Representative frames and videos are stored under gitignored paths such as `artifacts/final_hq` and `artifacts/output/anim/...` and are referenced in the poster.

## 6. Reproducibility
1) Environment: Python ≥3.13; install via `uv sync` (dependencies in `pyproject.toml`); GPU with fp16 support recommended.  
2) Data prep: place training PNGs under `data/nubjuki/...`; run captioning and augmentation:
   ```bash
   uv run visual-contest-captions --image-dir data/nubjuki/frames
   uv run visual-contest-augment --input-dir data/nubjuki_train/10_nubjuki --output-dir data/nubjuki_train_augmented/10_nubjuki
   ```
3) Train LoRA: `uv run scripts/train.sh` (writes to `artifacts/output/nubjuki_lora`).  
4) Generate keyframes: `uv run visual-contest-batch --keyframes artifacts/keyframes.json --output-dir artifacts/output/keyframes`.  
5) Animate shots: `uv run visual-contest-animate --keyframes artifacts/final_shots_hq.json --output-dir artifacts/output/anim/nubjuki_hq --lora-path artifacts/output/nubjuki_lora/nubjuki_lora.safetensors --motion-adapter guoyww/animatediff-motion-adapter-sdxl-beta --fps 8 --frames-per-shot 16 --width 768 --height 768 --steps 20 --guidance 6.8`.  
6) Optional: ensure `ffmpeg` in PATH for mp4s; otherwise PNG stacks are produced.

## 7. Compliance & Ethics
- Only SDXL base and SDXL AnimateDiff motion adapter are used; no other pretrained generators or commercial services.
- Training data are free/allowed; no external reference inputs at inference; outputs are purely from the trained LoRA.
- All checkpoints/datasets/tools to be cited: SDXL, AnimateDiff SDXL adapter, sd-scripts, diffusers, torch, rembg, any dataset sources (list explicitly).

## 8. Future Work
- Improve close-up coherence (experiment with higher steps, lower guidance, face-specific negative prompts, or temporal consistency tricks).
- Explore alternative motion adapters or motion LoRAs; test lower resolution previews before full-res renders.
- Add automated selection/quality filtering (e.g., aesthetic/face consistency scores) for batch runs.

## References (to include with proper citations)
- Stable Diffusion XL (paper + Hugging Face repo by Stability AI).  
- AnimateDiff: Guo et al., “AnimateDiff: Animate Your Personalized Text‑to‑Image Diffusion Models without Specific Tuning.”  
- diffusers library (Hugging Face).  
- sd-scripts (Kohya’s SDXL LoRA training scripts).  
- rembg for background removal.  
- PyTorch / torchvision.  
- Any Nubjuki data capture description and licensing (to be filled in with the final report).
