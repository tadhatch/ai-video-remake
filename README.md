# ai-video-remake

A local Python CLI/API client for ComfyUI. The initial milestone creates a project, extracts a video frame with ffmpeg, runs SDXL image-to-image, and saves generated images with YAML metadata. Inference runs entirely in your ComfyUI backend; the client has no PyTorch dependency.

## Install the client

Use Python 3.9+ and install ffmpeg separately (`brew install ffmpeg` on macOS). From this checkout:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
cp .env.example .env
ai-video-remake --help
```

The editable installation uses this checkout's `config/` and `workflows/`. For a non-editable installation, set `AI_CONFIG_DIR` to the checkout's config directory. Workflow paths resolve relative to its parent. Environment variables override `.env`; command-line profile/model selections override environment defaults. Global options go before the subcommand.

## Mac development backend

Install native ComfyUI in a separate environment using its [manual installation guide](https://docs.comfy.org/installation/manual_install). Use an Apple Silicon PyTorch build with MPS support. Start it locally with `python main.py --listen 127.0.0.1`. Do not use Docker for macOS inference.

Place your separately obtained SDXL base checkpoint at `ComfyUI/models/checkpoints/sd_xl_base_1.0.safetensors`, or edit `checkpoint` in `config/models.yaml` to the name ComfyUI lists. Checkpoints stay outside this repository. You can also configure ComfyUI's own `extra_model_paths.yaml` for external model storage.

`mac-dev` is the default profile. The workflow uses built-in ComfyUI nodes, encodes the source image into a latent, samples with the selected denoise strength, and decodes/saves the result. It center-crops/resizes to the configured dimensions. The preserved defaults are 1024×1024; start with 512×512 and fewer steps on the 16 GB M1 Pro if memory or iteration time is a problem. Hardware/device fields document the backend configuration; the client does not select a PyTorch device or launch ComfyUI.

## Run the milestone

```sh
ai-video-remake create-project demo --source '/absolute/path/to/original.mov'
ai-video-remake extract-frame demo --at 2.5
# Paste the printed frame path below:
ai-video-remake generate demo \
  --frame '/absolute/path/to/projects/demo/frames/FRAME_ID.png' \
  --prompt 'cinematic watercolor, warm sunset lighting' \
  --negative-prompt 'blurry, artifacts' \
  --strength 0.45 --seed 42 --steps 20 --cfg 6 \
  --width 512 --height 512
```

The generate command prints its unique job directory. It contains `job.yaml`, `image-000.png`, and `image-000.yaml` (plus additional images if the configured workflow returns more). Metadata includes prompt/negative prompt, actual seed, strength, steps, CFG, dimensions, sampler/scheduler, profile/model settings, input SHA-256, frame provenance, exact submitted workflow, backend prompt ID, timestamps, and returned history. Omitted seeds are randomized and recorded; seed zero is valid. Identical settings do not guarantee identical pixels across backend versions or hardware. Checkpoint names are recorded, not hashes of backend model weights.

Failed attempts retain `job.yaml`. Timeouts retain an `unknown` status and the prompt ID when available: they do not cancel backend work. The default wait is 1800 seconds; override with `--timeout`. Inspect ComfyUI history/queue before retrying an uncertain submission to avoid duplicate work.

Projects default to the ignored `projects/` directory. Set `AI_PROJECTS_DIR` to external private storage if preferred. Project manifests reference original source files; extraction never overwrites them. Mount the original media read-only at the OS level when possible. Only the extracted frame is uploaded to ComfyUI, which also stores its own input/output copies. Keep both the project directory and backend storage private. The shell helpers offer independent frame/clip extraction; the CLI frame command additionally writes provenance.

## Windows / WSL2 backend scaffold

Use Docker Desktop with the WSL2 backend and NVIDIA GPU passthrough; see [Docker GPU support](https://docs.docker.com/compose/how-tos/gpu-support/). Run the client and ffmpeg in WSL2 for consistent paths. This Docker scaffold is for NVIDIA only.

Create external model, input, output, and original-media directories and set the four Docker path variables in `.env` (use paths visible to Docker). The model directory is the full ComfyUI models tree, including `checkpoints/`, `vae/`, etc. Then, from the repository root:

```sh
docker compose --env-file .env -f docker/comfyui-nvidia/compose.yaml up --build -d
```

The container publishes only `127.0.0.1:8188`, mounts model weights and original media read-only, and persists input/output in the configured external directories. The backend uses low-VRAM mode. The Dockerfile pins ComfyUI v0.3.50 and a CUDA 12.6/PyTorch 2.7.1 base for the Turing GPU; its build and GPU execution still require validation on the Windows machine. It does not install Wan custom nodes or weights.

`AI_PROFILE=pc-video` selects the future Wan model, which is deliberately disabled. `wan_video.json` is a labeled placeholder, not an executable workflow. No Wan quality, speed, or 8 GB VRAM fit is claimed. SDXL transport can be exercised on the PC with `--profile pc-video --model sdxl-dev` once its checkpoint is present.

## Extend and test

Profiles select endpoint/runtime/model; models select capabilities, defaults, workflow files, parameter-to-node bindings, and output nodes. Workflows use **API-format JSON**, not the editor's normal export. Transport follows the [ComfyUI server routes](https://docs.comfy.org/development/comfyui-server/comms_routes): upload, submit, poll history, download output. Python callers can use `app.config.load_settings` and `app.jobs` directly.

To add Wan later, supply a validated quantized API graph and custom-node/runtime setup, configure its bindings/output handling, and add the video job orchestration. The existing HTTP client and profile selection remain reusable. Full video generation, temporal consistency, audio handling, and stitching are outside this milestone.

```sh
pytest -q
```

Tests cover workflow binding, project isolation, parameter validation, mocked ComfyUI upload/submission/download, errors/timeouts, metadata, and real ffmpeg extraction when available. Real inference requires your separately running backend and checkpoint.
