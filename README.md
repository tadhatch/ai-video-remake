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

Create external model, input, output, and original-media directories and copy `docker/comfyui-nvidia/.env.example` to `docker/comfyui-nvidia/.env` and set its four Docker path variables (use paths visible to Docker). The model directory is the full ComfyUI models tree, including `checkpoints/`, `vae/`, etc. Then, from the repository root:

```sh
docker compose --env-file docker/comfyui-nvidia/.env -f docker/comfyui-nvidia/compose.yaml up --build -d
```

The container publishes only `127.0.0.1:8188`, mounts model weights and original media read-only, and persists input/output in the configured external directories. The backend uses low-VRAM mode. The Dockerfile pins ComfyUI v0.3.50 and a CUDA 12.6/PyTorch 2.7.1 base for the Turing GPU; its build and GPU execution still require validation on the Windows machine. It does not install Wan custom nodes or weights.

`AI_PROFILE=pc-video` selects the future Wan model, which is deliberately disabled. `wan_video.json` is a labeled placeholder, not an executable workflow. No Wan quality, speed, or 8 GB VRAM fit is claimed. For this legacy deployment on port 8188, use `COMFY_URL=http://127.0.0.1:8188` to exercise SDXL with `--profile pc-video --model sdxl-dev`. The separate `video-native` command uses the pinned Wan VACE profile.

## Extend and test

Profiles select endpoint/runtime/model; models select capabilities, defaults, workflow files, parameter-to-node bindings, and output nodes. Workflows use **API-format JSON**, not the editor's normal export. Transport follows the [ComfyUI server routes](https://docs.comfy.org/development/comfyui-server/comms_routes): upload, submit, poll history, download output. Python callers can use `app.config.load_settings` and `app.jobs` directly.

To add Wan later, supply a validated quantized API graph and custom-node/runtime setup, configure its bindings/output handling, and add the video job orchestration. The existing HTTP client and profile selection remain reusable. Full video generation, temporal consistency, audio handling, and stitching are outside this milestone.

```sh
pytest -q
```

Tests cover workflow binding, project isolation, parameter validation, mocked ComfyUI upload/submission/download, errors/timeouts, metadata, and real ffmpeg extraction when available. Real inference requires your separately running backend and checkpoint.

## Repair a still image with a manual mask

Inpainting accepts single-frame 8-bit RGB or RGBA PNG source images and same-size,
opaque binary PNG masks. Save the mask as 1-bit, grayscale, or RGB. White pixels
authorize repair and black pixels preserve the original. Use hard edges and include
as many disconnected white regions as needed. Fully black masks are valid.

The mask registry loads providers from `config/mask_providers.yaml`. The default
provider, `manual`, takes a PNG path from `--mask`. Select a configured provider
with `--provider`. Each provider entry specifies a registered `type` and optional
constructor `options`. Provider code implements the `MaskProvider` protocol and
registers its factory with `app.masks.registry` at application startup. Acquisition
takes a source identifier and dimensions, with optional frame index, presentation
timestamp and rational time base. The resulting report includes provider and version,
mask location, coverage, duration, status, and optional confidence and diagnostics.
Future segmentation and damage detectors can implement this same interface and
return a candidate pending review. The mask commands run with provider configuration alone.

The repair job validates and snapshots the mask, fits the source and mask into
the requested inference canvas with padding, and uses ComfyUI's built-in
`ImageToMask` and `SetLatentNoiseMask` nodes to constrain SDXL sampling. Local
compositing maps the generated image back to source coordinates and replaces only
approved pixels. The app validates the saved PNG pixel by pixel outside the mask
before publishing it. RGBA output retains the original alpha channel.

### First acceptance test on a 16 GB M1 Pro

1. In your existing virtual environment, run `python -m pip install -e '.[dev]'`
   to install Pillow. Start native ComfyUI on `127.0.0.1:8188` using your
   Apple Silicon PyTorch environment. The existing
   `juggernautXL_ragnarok.safetensors` checkpoint works with the
   `sdxl-photo-inpaint` profile. The default `sdxl-inpaint` profile uses
   `sd_xl_base_1.0.safetensors`. The profiles share the built-in node workflow.
2. Pick a small RGB or RGBA PNG and create a same-size PNG mask with two small
   disconnected white areas on black. Set `frame` and `mask` to their paths.
   Use an unused project name or substitute an existing project for `repair-demo`.

   ```sh
   frame=/absolute/path/to/source.png
   mask=/absolute/path/to/mask.png
   ai-video-remake create-project repair-demo --source "$frame"
   ai-video-remake validate-mask --frame "$frame" --mask "$mask"
   ai-video-remake analyze-mask repair-demo --frame "$frame" --mask "$mask"
   preview_job=$(ai-video-remake preview-mask repair-demo --frame "$frame" --mask "$mask")
   open "$preview_job/preview.png"
   ```

3. Inspect the overlay, then pass the saved mask snapshot to inference. Start at
   512×512 and 12 steps to keep the acceptance run small.

   ```sh
   repair_job=$(ai-video-remake --profile mac-dev --model sdxl-photo-inpaint \
     inpaint repair-demo --frame "$frame" --mask "$preview_job/mask.png" \
     --prompt 'repair the damaged areas, matching the surrounding texture and lighting' \
     --width 512 --height 512 --steps 12 --seed 42)
   open "$repair_job/image-000.png"
   cat "$repair_job/job.yaml"
   ai-video-remake inpaint-stats repair-demo
   ```

4. Check the repaired areas and confirm the job reports `completed`. Repeat
   with a fully black mask and confirm the new job reports `skipped` with
   `skip_reason: empty_mask`, emits a byte-for-byte copy, and adds one successful
   job to the project statistics. The black-mask run also works with ComfyUI stopped.

### Configuration, job records, and limits

Set `inpaint_model_profile` on a runtime profile in `config/profiles.yaml` to change
its default inpainting model, or select one with global `--model`. Model profiles
in `config/models.yaml` define the checkpoint, workflow, output node, bindings, and
sampling defaults. Set canvas dimensions, sampler, scheduler, denoise strength,
CFG, seed, and steps with the same flags as `generate`. Inpainting requires a
loopback ComfyUI endpoint. Runtime profiles continue to control how you connect to
native macOS or a local CUDA backend.

Each project stores jobs in `inpainting/<job-id>/` under the configured projects
directory. The folder contains `job.yaml`, the normalized mask snapshot and hash,
and, where applicable, preview, inference inputs, and the output PNG and sidecar.
Inference records include the input hash, runtime and model, canvas mapping, exact
submitted workflow, prompt ID and history. The flow records pending, analyzed,
queued and processing states. Processing covers the wait for backend completion.
A review-required provider result stops before inference. Invalid masks and provider
failures both fail the job and retain distinct mask statuses. An empty mask skips
model selection and inference and counts as successful alongside completed repair
jobs. Analysis and preview jobs are excluded from repair statistics. A timeout
after submission can leave ComfyUI work active and records an unknown job status.
Keep the projects directory and ComfyUI's input and output storage private.

The supplied workflow uses general-purpose SDXL checkpoints with a latent noise
mask. Repair quality depends on the checkpoint, mask, and prompt. Very small
regions can lose detail on the inference canvas or at latent resolution. Hard mask
edges can leave seams. Increase canvas dimensions when necessary and within your
memory budget. PNG output preserves pixel values outside the mask. Ancillary PNG
metadata may differ.

A future video pipeline should index frames with their original presentation times,
group frames by scene, track per-frame mask and skip states, and use a dedicated
temporally conditioned inference strategy per scene or window. A resumable
manifest should retain the original timing and audio references for reassembly.

## Regional inference, feathering, and mask caching

Phase 2A adds an optional `regional` strategy. The default `full-frame` strategy
still sends one aspect-fitted source image at the requested canvas dimensions.
Both use the same ComfyUI workflow, runtime profile, and checkpoint.

### Planning and previews

The planner finds eight-connected white components, including irregular and
single-pixel-wide shapes. It groups components transitively when their bounding
boxes are within `group_gap` source pixels on both axes. A gap of zero disables
grouping. Grouping uses bounding boxes, so a long or concave shape may group
with another component whose box is close. Separate groups can have overlapping
context crops. Each inference mask contains only the components assigned to
that request.

Regional crops extend by `context_padding` source pixels, clipped at image
boundaries. The planner retains the crop's aspect ratio, scales down only when
needed to fit the requested width and height, and pads to the model's
`inference_dimensions.multiple` and `minimum`. The supplied SDXL profiles use
multiples of 8, with a minimum of 8 pixels per dimension. Regional width and
height are caps. A small crop can use a much smaller canvas, which can reduce
detail or context for an SDXL checkpoint. Increase context padding or use
`full-frame` for comparison.

```sh
frame=/absolute/path/to/source.png
mask=/absolute/path/to/mask.png

plan_job=$(ai-video-remake --model sdxl-photo-inpaint preview-mask pvrs \
  --frame "$frame" --mask "$mask" --strategy regional --plan)
open "$plan_job/plan-preview.png"
cat "$plan_job/job.yaml"

ai-video-remake --model sdxl-photo-inpaint analyze-mask pvrs \
  --frame "$frame" --mask "$mask" --strategy regional

ai-video-remake --profile mac-dev --model sdxl-photo-inpaint inpaint pvrs \
  --frame "$frame" --mask "$mask" --strategy regional \
  --context-padding 32 --group-gap 16 --feather-radius 6 \
  --prompt 'repair damage and match the surrounding texture' \
  --width 512 --height 512 --steps 12 --seed 42
```

The annotated preview shows the source, red approved mask overlay, yellow mask
outlines and component boxes, and cyan crops labeled with their request IDs and
inference dimensions. Analysis and preview require no backend connection. The
`region_plan` sidecar section records component count, coverage, planned requests,
crop dimensions, group membership, canvas padding and scale, and total estimated
inference pixels. Coordinates are source pixels with exclusive right and bottom
bounds. Inference jobs record request timings and prompt IDs separately. Several
small requests can spend more time on sampling, queueing, and transfer overhead
than one larger request. Estimated pixels and measured elapsed time are separate
fields.

### Blend and cache settings

The approved binary mask governs which pixels may change. Inference uses a
separate resampled binary mask for each request. The optional blend mask
smooths the transition inside the approved region at source resolution.
`--feather-radius 0` preserves the hard-edge composite. A positive radius applies
a Gaussian blend clipped to the approved mask, with a quarter-opacity floor to
keep narrow and small regions visible. A wider radius can retain more damaged
source pixels near the inner edge. The saved image is checked again for exact
pixel preservation outside the approved mask. An incomplete regional job
retains individual request records and publishes no final composite.

Defaults live in `config/inpainting.yaml`: `strategy: full-frame`,
`context_padding: 32`, `group_gap: 16`, `feather_radius: 0`, and
`cache_enabled: true`. Older config directories can omit this file and use
the same defaults. Model-specific dimension limits are optional in the model
profile. Older job sidecars remain readable without migration.

The cache lives in `.mask-cache/` inside the configured projects root. It is
shared by jobs under that root and stores one atomic PNG with embedded
provenance per identity. The key includes the cache schema, source content hash
and dimensions, provider name, version, normalized configuration, and hashes
of input dependencies such as the supplied manual mask. Source, mask, and
provider changes invalidate reuse. Sampling, prompts, resolution, and
checkpoint changes reuse the same mask entry. Providers can opt into caching
with a `cache_dependencies(source, mask_path)` method returning JSON-compatible
dependency fingerprints. Providers with unavailable or untracked dependencies
are acquired directly.

The cache validates metadata and mask pixels on reads and reacquires missing
or corrupt entries. It stores validated empty and nonempty masks. Failures
and candidates awaiting approval are acquired again on subsequent calls.
Per-job mask snapshots remain linked to their provenance even after clearing
the cache. Git ignores `.mask-cache/` directories. Keep other private project
media under an ignored or external projects directory.

```sh
ai-video-remake mask-cache inspect
ai-video-remake validate-mask --frame "$frame" --mask "$mask" --no-cache
ai-video-remake validate-mask --frame "$frame" --mask "$mask" --refresh-cache
ai-video-remake mask-cache clear
```

`--no-cache` bypasses reads and writes. `--refresh-cache` reacquires before
replacing a valid cache result. `clear` removes cache entries under the current
projects root.

### Reproducible acceptance comparison

Run from the repository root with the virtual environment active and the
`pvrs` project available. The first command generates deterministic synthetic
damaged textures and plan previews with no GPU. The second runs the same
cases against native ComfyUI and your existing Juggernaut XL checkpoint.

```sh
python scripts/inpaint-acceptance.py --project pvrs
python scripts/inpaint-acceptance.py --project pvrs --live
```

The comparison runs both strategies with equivalent generation settings for
an irregular patch, nearby and distant pairs, an edge repair, and an empty
mask. It also compares the irregular regional repair at feather radii 0 and
6. The script independently verifies outside-mask pixels and source
immutability for generated outputs. The report lists mask coverage, planned
and submitted requests, dimensions, estimated pixels, measured job and request
wall times, cache outcome, output dimensions, pixel verification, and final
status. Request wall time includes local preparation, transfer and queueing
in addition to backend execution. The live mode also
reports mean absolute RGB change from the source along the one-pixel inner
mask boundary for comparing the two feather settings. Check the labeled
jobs under `pvrs/inpainting/` to inspect the previews and compare seams.

The region planner and compositor operate on a single source and approved
mask without a backend dependency. When a frame's YAML sidecar supplies
`frame_index`, `pts` and `time_base` (a numerator and denominator), mask
providers receive those fields and can include them in cache dependencies.
A later video planner can
reuse these pieces across variable-rate frames and skip untouched frames
while delegating scene-level consistency to a temporal inference strategy.

### Regional resolution and visual quality benchmark

`regional_min_edge` in `config/inpainting.yaml`, or `--regional-min-edge` on
`inpaint`, `analyze-mask` and `preview-mask`, targets the **longest edge of the
crop content** in inference pixels. The default `0` keeps native crop resolution
when it fits. A positive target upscales a smaller crop uniformly. Crops already
larger than the target keep their native scale when possible. The existing
`--width` and `--height` settings remain hard canvas caps and take priority if
the target will not fit. The planner aligns the canvas to the model's dimensions
using padding around the scaled crop. Final output stays at source resolution.
The setting applies to regional inference only.

For an experimental regional starting point, try a 384-pixel longest edge,
64 source pixels of context, no feathering, 0.85 denoise, 12 steps, and CFG
5.5. Use the contact sheets to judge texture and edge continuity for each
fixture. Higher resolutions can improve a particular edge and still produce
worse results on others.

```sh
ai-video-remake --profile mac-dev --model sdxl-photo-inpaint inpaint pvrs \
  --frame "$frame" --mask "$mask" --strategy regional \
  --regional-min-edge 384 --width 512 --height 512 --context-padding 64 \
  --prompt 'repair the damage and continue the surrounding texture and edges' \
  --steps 12 --strength 0.85 --cfg 5.5 --seed 42
```

Run the offline plan first to see the request count and summed inference pixel
estimate. Start the local ComfyUI runtime before running with `--live`. The
benchmark uses the configured profile and model, submits jobs sequentially,
and reuses the local mask cache. A new backend process can amortize checkpoint
loading across the sequence. Pass `--cold-start` only when starting against a
fresh backend. The first submitted job is then labeled separately from warm
sequence jobs. Measured times include local preparation, transfer, queueing,
and generation.

```sh
python -m app.benchmark --project pvrs --name regional-quick
python -m app.benchmark --project pvrs --name regional-quick --live --cold-start
python -m app.benchmark --project pvrs --name regional-quick --live
python -m app.benchmark --project pvrs --name regional-quick --report-only
python -m app.benchmark --project pvrs --mode extended --name regional-extended
```

Quick mode sweeps five resolutions on brick and adds one comparison each for
context, feathering and denoise. The interior and landscape fixtures each run
the baseline. Extended mode runs one-parameter-at-a-time sweeps for resolution,
context, feathering, denoise, steps and CFG on all three fixtures. The built-in
fixtures are procedural ground truth with irregular masks, scratches, wood and
fabric grain, recognizable edges, edge-touching repairs, and disconnected
damage. Copy `config/regional-benchmark.yaml` and use `--config path/to/file.yaml`
to tune the matrix. A `references` mapping can point fixture names at local
photographs, with paths relative to the benchmark configuration. Each photograph
is center-cropped to the fixture dimensions before the same damage mask is
applied. Use the optional `prompts` mapping to match the selected photographs.
For a 1024-pixel experiment, add the target to the sweep and raise the canvas
caps when the backend's memory budget permits.

Results are stored under `projects/pvrs/benchmarks/<name>/` with fixture PNGs,
an input fingerprint and attempt history in `benchmark.yaml`, and a
self-contained `report.html`. Rerun the same command to preserve completed
jobs and retry unfinished or failed ones. Use a new name when benchmark inputs
change. The HTML contact sheets include source-pixel repair crops, a 2× toggle,
a before/after slider and masked differences against ground truth. Masked MAE,
PSNR, tiled SSIM, and boundary gradient error measure agreement with the
reference. A plausible replacement texture can score differently from a
pixel-faithful repair. Compare texture and line continuity in the contact sheets
when choosing settings. Larger canvases increase work and can change the
generated geometry.

### Dedicated SDXL inpainting comparison

The opt-in `sdxl-dedicated-inpaint` model loads the official SDXL Inpainting
0.1 FP16 UNet from ComfyUI's `models/diffusion_models/` directory as
`sdxl-inpainting-0.1-fp16.safetensors`. It reuses the two SDXL text encoders
and VAE from `juggernautXL_ragnarok.safetensors`. The model profile pins the
official source revision, file size, and SHA-256. ComfyUI conditions on the
masked source and binary mask through `InpaintModelConditioning`. Application
compositing still uses the approved source-resolution mask and verifies saved
pixels outside it. The dedicated profile checks the local server's loader
and conditioner schemas before submitting its first request.

```sh
ai-video-remake --profile mac-dev --model sdxl-dedicated-inpaint inpaint pvrs \
  --frame "$frame" --mask "$mask" --strategy regional \
  --regional-min-edge 384 --width 512 --height 512 --context-padding 64 \
  --prompt 'repair the damage and continue the surrounding texture and edges' \
  --steps 12 --strength 0.85 --cfg 5.5 --seed 42
```

The paired benchmark uses the saved Phase 2A.1 brick and photographic
landscape fixtures in `pvrs`. It checks fixture hashes and compares identical
crop plans and generation settings. Start each model's 384-pixel sequence
against a fresh local ComfyUI process. Set `backend_pid` to that process ID
and `checkpoint_file` to the local Juggernaut checkpoint path to record its
hash. Pass `--backend-log` to collect weight-load events from a timestamped
ComfyUI log with Unix epoch seconds at the start of each line.

```sh
python -m app.inpaint_comparison --project pvrs
python -m app.inpaint_comparison --project pvrs --live latent --cold-start \
  --backend-pid "$backend_pid" --checkpoint-file "$checkpoint_file"
# Restart ComfyUI and update backend_pid for the dedicated arm.
python -m app.inpaint_comparison --project pvrs --live dedicated --cold-start \
  --backend-pid "$backend_pid" --checkpoint-file "$checkpoint_file"
python -m app.inpaint_comparison --project pvrs --report-only
```

After a model's completed 384-pixel run, `--edge 512` can be measured
against the same running process. The live benchmark checks that the
384-pixel jobs had at least 20% free memory on the macOS pressure query and
that swap use rose by at most 256 MiB per job. Keep the desktop load similar
across models. Measurements use sampled backend RSS and system swap, so short
memory spikes may fall between samples. The paired report and its manifest
are saved in `projects/pvrs/benchmarks/dedicated-inpainting/`.

On the 16 GB M1 Pro, all six matched 384-pixel jobs completed and preserved
every pixel outside the masks. The dedicated workflow added a blue patch on
brick and lost the landscape ridge. Its lower landscape pixel error came
with higher boundary error and visible shoreline artifacts. Juggernaut XL
remains the preferred default. The dedicated profile is experimental.

The dedicated cold brick job took 199 s versus 104 s for the latent-mask
workflow. The warm-process brick jobs took 182 s and 18 s respectively.
ComfyUI reloaded the dedicated UNet under memory pressure. The minimum
system-free reading reached 11% during dedicated inference, and swap rose
by up to 7.4 GiB within a job. The comparison stopped at 384 pixels.
CUDA was not tested.

## Resumable video frame inventory

Phase 3A uses local FFmpeg and FFprobe. Inventory, extraction, mask analysis,
and planning run without a ComfyUI connection. The existing still-image
commands and model defaults apply independently.

```sh
python scripts/video-acceptance.py --project pvrs --name phase3a-verified

# Use an existing local video or the synthetic fixture created above.
video=projects/pvrs/fixtures/phase3a/fixture.mkv
masks=projects/pvrs/fixtures/phase3a/masks
ai-video-remake probe-video "$video" --timestamps
ai-video-remake video-init pvrs repair-video --source "$video"
ai-video-remake video-extract pvrs repair-video --all --estimate
ai-video-remake video-extract pvrs repair-video --frame 1
ai-video-remake video-extract pvrs repair-video --frames 1 4
ai-video-remake video-extract pvrs repair-video --times 0.04 0.18
ai-video-remake video-analyze pvrs repair-video --masks "$masks"
ai-video-remake video-status pvrs repair-video --frame 1
ai-video-remake video-resume pvrs repair-video
ai-video-remake video-plan pvrs repair-video --strategy regional --regional-min-edge 384
open projects/pvrs/videos/repair-video/report.html
```

Omit `--source` from `video-init` to use the project's source. Extraction
requires an explicit selection. `--all` decodes the entire stream. Frame
indices are zero-based and both ranges are half-open. Timestamp ranges use
source presentation time in seconds, which can start at an offset. Use
`probe-video --timestamps` for short clips or inspect the SQLite inventory for
long videos. Frame timing comes from FFprobe PTS or its best-effort timestamp
when PTS is missing. The manifest stores integer ticks with the original
stream time base. Source rotation, color, audio, and subtitle metadata stay
with the inventory.

Each video uses `projects/<project>/videos/<name>/manifest.sqlite3`. The
schema version is stored in SQLite's `user_version`. A settings table holds
source identity and stream metadata, the last resumable operation, and
measured extraction counters. The frame table stores stable IDs, indices,
PTS and duration, coded dimensions, extracted PNG paths and hashes, mask
results and cache identities, coverage, independent extraction, analysis and
repair states, and fields for future inference jobs and output paths. SQLite
keeps per-frame updates atomic and supports indexed time and frame ranges
without rewriting a large manifest. An independent writer lock prevents
overlapping operations on one video.

Inventory creation writes no images. Extraction publishes PNGs and timing
sidecars incrementally. It preserves coded orientation and uses lossless
PNG at the RGB(A) layout selected for decoding by FFmpeg. Sources with
alpha retain it, and sources deeper than eight bits use 16-bit PNG where
supported by FFmpeg. YUV sources are converted to RGB during decoding. The
original video remains the reference for its native color representation,
container metadata, and other streams. Extraction currently requires stable
coded dimensions within the selected video stream. The still-image inference
path currently accepts eight-bit PNGs.

Manual masks use names such as `frame-000000001.png` in the supplied mask
directory. Analysis lazily extracts selected frames. A valid empty mask marks
a successful analysis and a skipped repair. The extracted frame remains in
the timeline for future assembly. Missing or invalid masks, provider failures,
and review-required results have separate states. `video-status --frame`
shows the mask receipt and cache key. `--no-cache` bypasses the shared cache
for new acquisitions. `--refresh-cache` explicitly reacquires masks.

`video-resume` repeats the most recent extraction or analysis selection after
checking the source hash. It validates saved PNGs against their stored hashes,
recovers missing or corrupt files, and reuses completed mask analyses when
the provider inputs and stored snapshots still validate. Failed analyses can
be retried individually with `video-analyze --frame`. An interrupted refresh
retains the frames already refreshed in that operation. Recovery does not
delete old snapshots or source media.

`video-plan` regenerates a self-contained `report.html` with a timeline,
status counts, sampled frame and mask thumbnails, and unresolved records.
The planner estimates requests and inference pixels from approved masks.
For a rough time estimate, pass `--benchmark` with an existing local
`benchmark.yaml` from a comparable backend and geometry. The estimate scales
the median warm wall time per inference pixel. It is sensitive to queue and
model overhead. Storage estimates use a raw RGB(A) proxy before extraction
and observed compression after extraction. Reports distinguish recorded PNG
sizes, observed active masks, and available storage from these estimates.

Sparse selections decode from the start of the stream to preserve index
mapping. PNG compression and source decode speed depend on the clip. Preview
sampling does not limit inventory size. Frame extraction, mask analysis and
planning in this phase do not perform video reassembly.

## Resumable video frame repair

Phase 3B connects approved video frames to the existing still-image engine.
Video repair selects Juggernaut XL (`sdxl-photo-inpaint`) by default. Existing
still-image defaults and runtime profiles are unchanged. Use global
`--model` or `--profile` before the video subcommand to override them.

Prepare the approval records with `video-analyze` first. The repair runner
uses the exact mask snapshot and cache receipt saved by analysis. To approve a
changed manual mask, rerun analysis for that frame. A changed approval
invalidates the current output reference and retains earlier job records.
Empty masks keep the original extracted PNG as the output reference and
submit zero prompts. Pending analysis, provider failures, invalid masks,
16-bit repair inputs, and unresolved review results stay out of inference.

The settings in this example are experimental settings for the synthetic
acceptance fixtures. The first repair command limits its work to one frame,
and resume continues the saved selection at the same settings.

```sh
python scripts/video-repair-acceptance.py --project pvrs prepare

ai-video-remake --profile mac-dev video-repair pvrs phase3b-vfr --limit 1 \
  --strategy regional --regional-min-edge 384 --context-padding 64 \
  --feather-radius 0 --width 512 --height 512 --strength 0.85 --steps 12 \
  --cfg 5.5 --seed 42 \
  --prompt 'Restore the small damaged textured area, following the surrounding color and grain.'

ai-video-remake video-repair-resume pvrs phase3b-vfr
ai-video-remake video-repair-status pvrs phase3b-vfr --frames 0 6
ai-video-remake video-validate-outputs pvrs phase3b-vfr

# Optional live test. Wait for a submitted prompt, interrupt its client, then resume.
python scripts/video-repair-acceptance.py --project pvrs interrupt-motion
python scripts/video-repair-acceptance.py --project pvrs verify
```

Use `video-repair-plan` or `video-repair --dry-run` with the settings you intend
to run. Both calculate eligible frames and request estimates without contacting
ComfyUI. Selections can use `--frame`, `--frames START END`, `--times START END`,
or `--all`. Ranges are half-open. Without a selection, repair considers all
eligible frames. `--limit` caps the number of frames newly attempted per
invocation. A video seed defaults to 0 so repeated calls with the same
settings can reuse completed work. Progress counts prompts acknowledged by
ComfyUI. Timing estimates use observed job time from previous attempts with
matching effective settings when available.

The manifest upgrades to schema 2 on open. Its attempt table keeps each
job reference, the approved input identities, effective settings and workflow
fingerprint, elapsed time, request count, and output hash. A frame moves from
`ready` to `running`, then to `completed`, `failed`, `corrupt`, or `uncertain`.
A pre-submission interruption returns the frame to `ready`. A completed
output is published by the still-image pipeline and independently verified
before the manifest records its path. Validation rechecks source and mask
identity, dimensions, output hash, and outside-mask pixels.

`video-repair-resume` can adopt an already published output or recover a
fully submitted job from available ComfyUI history and retained backend
output images. This recovery issues no replacement prompts. If identifiers
or artifacts are missing, or the interruption happened before all regions
were submitted, the frame can remain uncertain. Confirm backend work has
finished before explicitly using `video-repair-retry --retry-uncertain`.
`video-repair-retry` retries only confirmed failed or corrupt rows by default.
Pass `--replace-stale` with the intended settings to rerun a completed frame
whose inference settings changed. Use `--frame` to restrict either retry.
Old attempt records remain available for inspection.

The persistent local report is `projects/pvrs/videos/<name>/report.html`.
It shows consecutive output frames, including repaired-to-skipped transitions,
with source, mask and repaired crops, original timestamps, timing, and
verification. Skipped and repaired outputs retain the original frame indices.
This phase runs independent still-image repairs and does not encode an
output video.

## Timeline-preserving video assembly

Phase 3C assembles existing frame outputs locally with FFmpeg and verifies
them with FFprobe. It reads the existing repair receipts and never calls the
inference backend. The commands below use the already repaired VFR and
sailboat fixtures in `pvrs`.

```sh
ai-video-remake video-assembly-plan pvrs phase3b-vfr --output-profile preview
ai-video-remake video-assemble pvrs phase3b-vfr --output-profile preview
ai-video-remake video-assemble pvrs phase3b-vfr --output-profile master
ai-video-remake video-assemble pvrs phase3b-motion --output-profile comparison
ai-video-remake video-assemble pvrs phase3b-motion --output-profile comparison \
  --output-name diagnostic --magnify --show-masks --annotate
ai-video-remake video-assembly-verify pvrs phase3b-vfr --output-name master
ai-video-remake video-assembly-status pvrs phase3b-motion
open projects/pvrs/videos/phase3b-motion/playback.html
```

The **preview** is H.264 MP4 at the coded source resolution with CRF and
preset defaults from `config/assembly.yaml`. Override them with `--crf`
and `--preset`. The preview copies supported audio, transcodes unsupported
audio to AAC, and carries supported text subtitles as MP4 timed text.
`--audio auto|copy|aac|omit` selects the audio policy. The **master** is
FFV1 in Matroska. It copies compatible audio and subtitles and verifies
decoded RGB(A) samples against the selected PNGs. When MP4 gapless audio
trim would be lost in Matroska, `auto` preserves the decoded interval as PCM.
The **comparison** is a
labeled side-by-side H.264 MP4 using one synchronized audio track. Its
diagnostic flags add a fixed crop around the mask union, a mask overlay,
or the frame index and source presentation timestamp. Ordinary previews and
masters have no overlays. Every receipt lists stream actions and reasons
for omissions, plus timing and payload checks where applicable.

Strict assembly requires a current verified repair or a successful empty
mask for every frame. It checks output, source-image and approval identities.
`video-assemble --dry-run` prints the plan and storage estimate. Use
`--partial-preview` explicitly to substitute valid original PNGs for
unresolved frames in a preview or comparison. The plan and report list each
substitution. A missing or corrupt original still prevents assembly.

Assembly uses the recorded integer PTS and rational time base. The first
video PTS and the start times of retained audio and subtitles establish a
common output origin. Relative starts are preserved when a source has a
nonzero start. FFmpeg's concat timestamps are rounded to microseconds
from absolute offsets before differencing, so rounding does not accumulate
across frames. MP4 uses a microsecond video track timescale. Matroska
uses millisecond container ticks with the current FFmpeg muxer. The verifier
checks decoded frame order and count, each presentation timestamp and
playback interval, the final frame duration, and the container endpoint.
In MP4, packet durations reflect the playback interval through the next
PTS. The lossless master also verifies source packet durations when they
are recorded. A VFR source can hold an image longer than its packet
duration when there is a gap before the next PTS.

Outputs live under `projects/pvrs/videos/<name>/assemblies/<output-name>/`.
Each verified publication has a generation directory with its video and
JSON receipt. The active generation changes atomically after verification.
Use `--replace` to publish a new version under the same name. Earlier
generations remain available. Interrupted attempts leave the existing
publication intact. The assembler reads existing PNGs directly. Temporary
storage is primarily the in-progress video, input lists, and small diagnostic
layers for optional overlays. It prints a storage estimate before encoding.

`playback.html` is separate from the earlier frame-analysis report. It links
the local files, embeds browser-compatible videos, and includes slow
playback and seek buttons at repair/skip transitions. For a source format
the browser cannot play, the comparison player provides synchronized
original and repaired panels. `video-playback-report` regenerates the page.

H.264 previews require even dimensions and eight-bit SDR frames without
alpha. The lossless master supports the extracted RGB(A) layouts including
16-bit PNGs, and retains compatible rotation, sample aspect ratio, and color
metadata. Preview color is encoded as limited-range BT.709 YUV. Comparison
requires unrotated square pixels. Reflected display matrices and HDR preview
tone mapping are outside this phase. Audio transcoding can add a codec-frame
amount of padding, which the verifier checks separately from video timing.

To regenerate the acceptance previews, masters, and comparisons and verify
their PTS, durations, source hashes, lossless samples, and stream actions
without an inference backend:

```sh
python scripts/video-assembly-acceptance.py --project pvrs
```

## Temporal quality diagnostics

Phase 4A measures consecutive-frame changes against the original decoded
sequence or undamaged ground truth. Install the optional CPU OpenCV tools
in the local environment.

```sh
python -m pip install -e '.[temporal]'

ai-video-remake video-temporal-analyze pvrs phase3b-motion \
  --ground-truth projects/pvrs/fixtures/phase3b-motion/reference
ai-video-remake video-temporal-analyze pvrs phase3b-vfr
ai-video-remake video-temporal-status pvrs phase3b-motion
ai-video-remake video-temporal-report pvrs phase3b-motion

python scripts/temporal-acceptance.py --project pvrs \
  --seconds 4 --fps 12 --width 320 --height 192
```

Analysis verifies the published FFV1 master and its approved input hashes,
then reads consecutive original PNGs and decoded master frames. Use
`--master` for a different published lossless assembly. A ground-truth
directory must contain matching frame-ID PNGs. The optional control fixture
keeps the original, undamaged reference, and simulated repair sequences
separate. It combines camera motion, static textured scenery, gradual light
changes, persistent and intermittent damage, and a deliberate scene cut.
It estimates and submits zero inference requests. Use a new fixture
`--name` when changing its dimensions, duration, or frame rate.

Each pair retains its original PTS and exact rational interval, including
variable frame timing. The report separates observed frame changes from
changes in output error relative to the reference. It measures RGB
differences in whole frames, mask unions and boundary bands, Lab chroma
and luminance, and changes in luminance-gradient magnitude. With ground
truth it also shows masked spatial error for each frame. This helps
distinguish a poor individual reconstruction from a change between
adjacent reconstructions. A raw frame difference can reflect motion or
lighting even when the repair-specific residual is zero.

Dense Farneback flow is calculated in both directions on the reference
frames. A backward remap compares previous pixels in the current frame's
coordinates. The reliability checks exclude out-of-view pixels,
inconsistent vectors, low-texture neighborhoods, and photometric outliers.
Internal occlusions and other tracking failures can look alike under these
checks. The analyzer displays both raw and compensated scores, and ranks
by the raw result when too few local pixels pass. Use `--analysis-edge` to
cap the longest analysis dimension, `--no-flow` for the raw path, and
`--min-motion-confidence` to adjust the coverage threshold. Analysis uses
8-bit RGB samples. The edge metric is a gradient proxy for geometry.

Scene cuts require both a global RGB histogram change and a spatial
change. Use `--cut-histogram` and `--cut-rgb` to tune this heuristic for
specific footage. Cuts break continuity comparisons. The ranking is a
triage score in diagnostic units, and rate-adjusted values are reported
separately from transition amplitude. A score against an already damaged
original measures the effect of the repair, which can include intentional
reconstruction. A score against ground truth measures reconstruction
error relative to the undamaged change.

The reports live at
`projects/pvrs/videos/<name>/temporal/<diagnostic-name>/report.html`. Use
`--diagnostic-name` to retain separate runs with different settings.
The offline reports include raw and motion-compensated timelines, local
motion confidence, ranked transitions, and seek controls tied to source
PTS. They link the existing verified playback videos. The lossless
assemblies, original frames, repaired PNGs, and earlier reports remain
untouched. Optical flow is only used to align measurements; it does not
alter any video output.

## Spatial variants of saved repairs

Spatial postprocessing is opt-in and uses the CPU. Install the same
OpenCV and NumPy extra used by temporal diagnostics. Generate a named
suite from an existing verified still-image job or video repair manifest.

```bash
python -m pip install -e '.[temporal]'
ai-video-remake postprocess-job pvrs 65d1a510742e4be6bcb04a37962df96f \
  --suite phase4b --method poisson
ai-video-remake video-postprocess pvrs phase3b-motion --suite phase4b
ai-video-remake video-postprocess pvrs phase3b-motion --disable
ai-video-remake video-assemble pvrs phase3b-motion --variant phase4b/poisson
ai-video-remake video-assemble pvrs phase3b-motion --output-profile master \
  --variant phase4b/poisson
ai-video-remake video-assembly-verify pvrs phase3b-motion --output-name master-phase4b-poisson
```

The optional `--method` flag can be repeated. Omitting it evaluates all
methods independently. The default settings live in
`config/postprocessing.yaml`. To change settings, pass
`--postprocess-config PATH` and choose a new suite name.

- `color-luma` and `color-chroma` fit separate, bounded median offsets in
  Lab using nearby unmasked pixels. They can leave misplaced structure
  visible, and saturated pixels can clip when converted back to RGB.
- `edge-blend` blends toward the nearest valid neighbors in an inward
  band. It can soften real edges that cross the repair boundary.
- `feather` reuses existing feathering as an experimental comparator.
  It mixes original masked pixels with the repair and can reveal damage.
- `poisson` uses screened gradient-domain blending. It propagates
  boundary color corrections while following gradients already present
  in the repair. It can smooth texture and leave false geometry visible.

Screened Poisson is the preferred experimental seam and color correction
method from the Phase 4B comparison.

Variants are saved alongside the verified job under
`postprocess/<suite>/<method>/`. The receipt records source, mask,
baseline, and candidate hashes, method version and configuration, and
processing time. Empty masks bypass processing. All saved variants
preserve exact pixels outside the approved mask. Context-based methods
keep the baseline when there are too few trusted neighbors.

Without `--variant`, assembly uses the existing verified inference output.
With an explicit variant, assembly uses a separate identity such as
`master-phase4b-poisson` and still uses the original frames for validated
empty masks. Strict assembly fails if any required variant is missing
or fails verification. Masters verify the exact selected frame pixels.
H.264 previews are lossy.

Rebuild the local evaluation from saved sailboat, VFR, landscape, and
brick repairs without calling ComfyUI.

```bash
PYTHONPATH=. python scripts/postprocess-acceptance.py --project pvrs
```

Open `projects/pvrs/benchmarks/phase4b-spatial/report.html` for repair
crops, difference maps, measurements, and synchronized sailboat playback
at 0.160 s and 0.520 s. The report links to other files within the project
and works offline when kept with those files.

## Motion-aware variants of saved video repairs

Temporal repair is an opt-in CPU stage using the `.[temporal]` extra.
It reads saved repairs and uses the immediately preceding and following
verified source frames. Neighbor masks exclude damaged pixels as
references. No model is loaded.

```bash
ai-video-remake video-temporal-repair pvrs phase3b-motion \
  --suite phase4c --method temporal-blend
ai-video-remake video-temporal-repair pvrs phase3b-motion \
  --suite phase4c-combined --spatial-variant phase4b/poisson
ai-video-remake video-temporal-repair pvrs phase3b-motion --disable
ai-video-remake video-assemble pvrs phase3b-motion \
  --variant phase4c-combined/temporal-blend --output-profile master
ai-video-remake video-assembly-verify pvrs phase3b-motion \
  --output-name master-phase4c-combined-temporal-blend
```

Omit `--method` to run both methods independently. `temporal-blend`
blends toward a verified neighboring observation where the two agree.
`temporal-color` instead applies a bounded local Lab color shift to the
saved repair. `--spatial-variant` lets either method use a saved spatial
variant as its starting point. Use a distinct suite name for every set of
inputs and settings. See `config/temporal-repair.yaml` for the maximum
neighbor gap, anchor confidence, region coverage, and agreement thresholds.
Use `--temporal-config PATH` to supply your own settings.

The stage estimates a local translation from reliable flow around each
approved repair region. Scene cuts, ambiguous motion, and disagreements
between neighbors can leave the entire repair unchanged. It cannot
recover content hidden by persistent damage in both neighbors. Local
translation is also a limited model for rotation, parallax, and complex
occlusion. Receipts record the input and output hashes, neighbor hashes
and timestamps, configuration, confidence, rejection reasons, and CPU
processing time. FFV1 assembly verifies the selected frame pixels and
keeps skipped frames on the original timeline.

```bash
PYTHONPATH=. python scripts/temporal-repair-acceptance.py --project pvrs
```

Open `projects/pvrs/benchmarks/phase4c-temporal-repair/report.html`
for offline synchronized playback, including the sailboat at 0.160 s
and 0.520 s, confidence and rejection maps, and spatial and temporal
measurements. Keep the report and the referenced project artifacts
together for offline playback.

## Experimental native video smoke test

`video-native` uses the existing macOS MPS ComfyUI runtime and a separate
Wan VACE profile in `config/native-video.yaml`. It verifies the three pinned
checkpoint sizes and hashes before submission. The stock graph batches source
frames in presentation order and sets the text encoder to CPU. The still-image
model profiles are unaffected.

The first approved workload uses five frames at 256×144, a fixed prompt and
seed, and 12 fps. The receipt records the source timestamps, model timestamps,
resize and padding policy, model and workflow identities, prompt ID, and output
hashes. To reconcile an acknowledged prompt, rerun the same command with the
same job name and options. An uncertain submission with no prompt ID requires
manual queue and history review before any new job is authorized.

```bash
COMFY_URL=http://127.0.0.1:18188 python -m app.cli video-native pvrs phase5b-watercolor \
  --source projects/pvrs/fixtures/phase4a-controls/truth-preview.mp4 \
  --models ../ComfyUI/models --backend-pid PID --comfy-revision COMMIT \
  --start 9 --length 5 --width 256 --height 144 --fps 12 --seed 42 --steps 20 \
  --prompt 'Watercolor painting of a sailboat on a lake, preserve the boat, horizon and camera movement, soft pigment on paper'
```

Use an idle loopback ComfyUI instance. The job records macOS process RSS,
memory pressure, swap and disk space every two seconds. Stop thresholds are
three consecutive critical samples, 2 GiB of swap growth, or disk space below
5 GiB. Checkpoint downloads have a separate 25 GiB free-space gate. An optional
WebSocket observer uses `aiohttp` from the existing backend environment when
available to record stage boundaries. Published artifacts live under
`projects/pvrs/native-video/<job>/`.

The Phase 5B MPS run did not complete generation. It loaded the three
checkpoints, encoded both prompts, and conditioned five 256×144 frames.
The resource guard interrupted KSampler when swap grew by 2.54 GiB.
The source clip, interrupted prompt receipt, and resource data are retained
locally under `projects/pvrs/native-video/phase5b-watercolor/`.

The independent [private CUDA deployment](docker/comfyui-wan-cuda/README.md)
contains the Windows and WSL preflight commands, checkpoint transfer and
verification, workstation-local loopback endpoints, matched smoke workload, and rollback.

## Phase 6B closeout and masked native restoration

Rasputin completed the creative Wan VACE 1.3B test on an RTX 2070 SUPER
with 8 GiB VRAM, Ryzen 7 3800X and 64 GiB system RAM. Ubuntu WSL2 used
native Docker Engine and the CUDA 12.6 PyTorch build. Five 256×144 frames
at 12 FPS, 20 steps and seed 42 completed in 63.141 seconds. Sampling
reported 5.16 iterations per second. The run recorded 33 resource samples
and no resource interruption. Post-inference VRAM was 5469 MiB. That
reading is distinct from peak device use. The creative result retained
the scene composition and had visibly softer detail and sky artifacts.

Pillow is a required package in `pyproject.toml`. In the client virtual
environment, reinstall the editable app if Pillow is missing. Install
FFmpeg and FFprobe together with `sudo apt-get install ffmpeg` on Ubuntu
or `brew install ffmpeg` on macOS. Verify the fresh environment with:

```bash
.venv/bin/python -m pip install -e '.[dev,temporal]'
.venv/bin/python scripts/check-local-deps.py
ffmpeg -version
ffprobe -version
```

Regenerate the standardized summary from saved samples without making
inference requests:

```bash
.venv/bin/python -m app.resource_summary \
  projects/pvrs/native-video/phase6b-watercolor/resources.json
```

The summary separates sampled device and process peaks from server
allocator-reported peaks. Allocator maxima can include earlier work on
the same backend process. Windows physical disk free space is separate
from Linux mount availability. Missing measurements are recorded as
JSON `null`. The client records stage boundaries when it receives
prompt-correlated WebSocket node events. An empty timing map alone
cannot establish why the Rasputin run lacked those events. The observer
now records a reason for missing client `aiohttp`, handshake timeouts,
and connection errors, and the receipt marks unusable timing as
unavailable. Backend execution time remains independent of those events.

Supply `--mask-manifest` to select masked restoration. The JSON records
the source SHA-256 and one ordered row per selected frame. Each row
contains `index`, `pts` in source seconds as an exact rational string,
and a relative `mask` PNG path. Use opaque binary masks at the decoded
source dimensions. White marks the approved repair. The pinned stock
VACE node sends 0-valued areas to its inactive context branch and
1-valued areas to its reactive branch. The workflow supplies every mask
explicitly because the node fills omitted mask frames with ones. The
model sees nearest-neighbor masks and Lanczos image letterboxes on the
same canvas. Original source-resolution masks authorize the output
composite. All-empty selections bypass ComfyUI entirely.

The verified PNG and lossless MP4 outputs preserve exact unmasked
decoded RGB pixels. Playback is clip-relative with exact source intervals
and frame durations, and the receipt retains absolute source PTS.
The preview MP4s are lossy. This phase supports fixed dimensions,
unrotated square pixels and 8-bit opaque input. Output clips are silent.
See the [Rasputin acceptance commands](docker/comfyui-wan-cuda/README.md#phase-6c-masked-acceptance).

### Supervised Phase 6E benchmark retry on Rasputin

With the existing CUDA backend and Windows telemetry healthy, run from the
repository checkout in Ubuntu WSL2:

```bash
.venv/bin/python -m app.native_scaling --models /home/tad/ai-video-data/models \
  run t65 --resolution r512 --approve --retry-failed --max-temperature-c 85
```

The previous prompt must have a verified terminal failure and the backend
queue must be empty. The retry uses a separate attempt directory and preserves
existing artifacts. New attempts default to an 83°C stop threshold.
See the [Phase 6E.1 runbook](docker/comfyui-wan-cuda/README.md#phase-6e1-supervised-t65-retry)
for recovery and offline reporting.

## Native video roadmap and Phase 6F

Phase 6E completed the 512×288 temporal ladder on Rasputin's RTX 2070 SUPER.
At 12 FPS and 20 steps, extending t33 to t81 reduced raw masked RGB MAE
from 12.14095 to 10.61221 and raw foreground MAE from 10.18169 to 8.81193.
Raw temporal error went from 2.81676 to 2.91037, and backend time rose
from 68.239 to 234.012 seconds. The t81 run sampled about 7.13 GiB of VRAM
and 19.70 GiB of container RAM, with no paging growth and a peak of 76.9°C.
Successful t65 and t81 runs used temporary supplemental physical cooling.
These are feasibility measurements. Raw output is the current native
reconstruction preference. Screened Poisson remains optional for seams and
can reduce foreground fidelity or temporal consistency.

Phase 6F evaluates one optional local visual reference at a fixed 33-frame
window. The native `video-native` command accepts `--reference-image PATH`
with the pinned ComfyUI revision. The backend trims the reference latent
before decoding, and the client verifies the resulting frame sequence.
The next acceptance step is a supervised comparison against the verified
t33 baseline. An 81-frame confirmation requires a separate approval after
the 33-frame comparisons. Inference and thermal defaults stay fixed.
See the [Phase 6F WSL runbook](docker/comfyui-wan-cuda/README.md#phase-6f-reference-image-conditioning).

### Phase 6G local semantic feasibility

Phase 6F GPU quality validation is still outstanding. Phase 6G.1 proposes an
independent local semantic-analysis worker with a persisted, provisional plan
and a process exit before any later pixel generation. The offline fixtures
cover scene understanding, damage, visual references, motion, uncertainty,
foreground boundaries and scene cuts. Model acquisition and live trials
require separate approval. See the [model comparison, Mac preflight and benchmark proposal](docs/phase6g1-local-vision.md).

Phase 6G.2 acquired and verified the approved 4B checkpoint in an isolated
MLX environment. A guarded, network-denied smoke test completed on the M1 Pro
after a clean resource preflight. See the [local trial results and review commands](docs/phase6g2-local-vision-results.md).

Phase 6G.3 evaluates application-owned evidence IDs, separate observation
and reasoning passes, and reviewer-gated prompt wording. The synthetic
benchmark stays local, with production generation still independent.
See the [evidence-grounding results](docs/phase6g3-evidence-grounding.md).

Phase 6G.4 adds independent local image observations and CPU motion,
scene-cut and correspondence measurements for supervised review. The
synthetic benchmark supports optional scene description and prompt
assistance. Autonomous repair remains gated. See the
[hybrid visual evidence results](docs/phase6g4-hybrid-visual-evidence.md).

Phase 6G is closed with supervised semantic assistance retained and
autonomous repair planning gated. Phase 6H.1 benchmarks spatial and
temporal corrections over saved Mac repairs and authored controls.
See the [adaptive compositing results](docs/phase6h1-adaptive-compositing.md)
for the relative-band candidate and the remaining native comparison.

## Phase 7A offline long-video planning

Use an existing video inventory and its authoritative masks to compare fixed-grid
and damage-aware Wan windows. The planner records exact source timestamps,
model slots and padding, scene cuts, repair candidates, and a single output
owner per frame. It runs locally on the Mac and requires no model or backend.
See the [Phase 7A planning runbook](docs/phase7a-long-video-planning.md) for
commands, acceptance results, and the proposed execution gate. Phase 6F
reference conditioning and Phase 6I combined Wan quality evaluation still
need live validation on Rasputin.

## Phase 7B.1 simulated execution

The [multi-window simulation runbook](docs/phase7b1-multi-window-execution.md)
covers independent window receipts, failure and recovery, overlap candidate
inspection, verified assembly, and the Rasputin preflight for Phase 7B.2.
Simulation remains the default CLI mode.

## Phase 7B.2 native multi-window transport

The [Rasputin acceptance runbook](docs/phase7b2-live-transport.md) prepares a
matched 58-frame sailboat clip, approves each 33-frame CUDA window
separately, and verifies both overlap candidates before deterministic
assembly. Mac transport tests use mocked ComfyUI responses. Live acceptance
requires separate approval.

[Phase 7C.1 overlap diagnostics](docs/phase7c1-overlap-diagnostics.md) reads
accepted candidates and ownership offline and reports color, boundaries,
motion confidence, and transition classes without altering selected frames.

[Phase 7C.2A photometric benchmark](docs/phase7c2a-photometric-benchmark.md)
compares bounded corrections over published and alternate candidates
offline, with separate verified assemblies and unchanged ownership.

[Phase 7C.2B offline correction](docs/phase7c2b-correction.md) exposes
explicit correction modes after selection and verifies separate assemblies
against their corrected frame sequence.

[Phase 7D.1 extended acceptance](docs/phase7d1-extended-acceptance.md)
adds a deterministic 240-frame fixture and scenario-level review across
skipped windows, padding, sustained repairs and actual ownership changes.

[Phase 7D.2 long-duration acceptance](docs/phase7d2-long-duration.md)
adds a two-minute fixture and explicitly approved sequential batches.
