# Independent CUDA workstation

Run both ai-video-remake and this ComfyUI container inside Ubuntu on Rasputin.
The application reaches ports 18188 and 18189 on Ubuntu loopback. Docker
publishes both to 127.0.0.1. Checkpoints, input staging, generated output, and
job receipts are local to this workstation. The Mac can be powered off.
The Mac installation has its own local ComfyUI and storage.

The supplied inventory identifies Ubuntu 24.04.5 on WSL2, native Docker Engine
29.10.1, Compose 5.8.1, Toolkit 1.20.2, and an RTX 2070 Super with 8192 MiB VRAM
and driver 621.47. WSL has a 40 GB memory limit and 16 GB swap on the 64 GiB Windows
host. GPU passthrough was verified on the workstation. The intended image and
FP16 operators still require the checks below.

## Which environment file to edit

| File | Used by | Settings |
|---|---|---|
| Repository root `.env` | The Python application | `AI_PROFILE=pc-video`, optional `COMFY_URL` and `AI_PROJECTS_DIR` |
| `docker/comfyui-nvidia/.env` | Original NVIDIA Compose deployment, when passed via `--env-file` | Model, input, output and `SOURCE_MEDIA_DIR` mounts |
| `docker/comfyui-wan-cuda/.env` | Dedicated Wan Compose deployment, when passed via `--env-file` | Model, input, output and state mounts, plus `COMFY_MEMORY_LIMIT` |

The dedicated workflow stages selected frames through the local API. Source
media stays at the WSL path supplied to the application's `--source` flag.
The original deployment's `SOURCE_MEDIA_DIR` mount applies only to that stack.
Use the explicit Compose file and environment arguments below so the root
application settings cannot select the wrong stack.

## Ubuntu Bash — install and build

Run as the regular Ubuntu user. Use the repository URL or a local copy of the
reviewed source. The revised files must be present before building. Python
3.12, venv support, Git and FFmpeg are prerequisites for the local CLI.

```bash
sudo apt-get update
sudo apt-get install -y git python3.12 python3.12-venv ffmpeg curl ca-certificates
cd "$HOME"
git clone --branch main https://github.com/tadhatch/ai-video-remake.git
cd ai-video-remake
# For an existing checkout, use git pull --ff-only instead.
python3.12 --version
ffmpeg -version | head -1
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,temporal]' aiohttp==3.14.5
.venv/bin/python -m pytest -q
```

```bash
repo="$PWD"
wan_data="$HOME/ai-video-data"
mkdir -p "$wan_data"/{models/{diffusion_models,text_encoders,vae},input,output,comfy-state}
cd "$repo/docker/comfyui-wan-cuda"
if [ ! -e .env ]; then
  sed "s|/replace/wan-cuda|$wan_data|g; s|/state$|/comfy-state|; s/^COMFY_MEMORY_LIMIT=$/COMFY_MEMORY_LIMIT=32g/" .env.example > .env
fi
```

For Rasputin, the example uses a 32 GiB container cap and
`/home/tad/ai-video-data/comfy-state`. Keep the paths in an existing local
`.env`. Confirm the configured directories exist and review `free -h` and
`df -h "$HOME" /var/lib/docker` before building.

Run the metadata-only dependency resolution from this directory. It resolves
for the image's Linux x86_64 and CPython 3.12.12 target and excludes source
builds. It does not install the CUDA wheels or fetch model checkpoints.

```bash
"$repo/.venv/bin/python" -m pip install uv==0.11.28
PATH="$repo/.venv/bin:$PATH" bash preflight-deps.sh
docker compose --env-file .env -f compose.yaml config --quiet
docker compose --env-file .env -f compose.yaml build comfyui
docker compose --env-file .env -f compose.yaml run --rm --no-deps comfyui nvidia-smi
docker compose --env-file .env -f compose.yaml run --rm --no-deps comfyui python /opt/deployment/cuda_probe.py
docker compose --env-file .env -f compose.yaml run --rm --no-deps comfyui cat /opt/deployment/resolved-environment.txt
```

The pinned ComfyUI revision imports TorchAudio during startup through
`comfy.sd`, including its shared audio VAE and Gemma modules. The Wan VACE
graph itself does not use audio nodes. The CUDA 12.6 index has no TorchAudio
2.14 wheel, so the Dockerfile installs the three matching wheels in a single
resolution with the application requirements.

The image pins Python 3.12.12 and the matching CUDA 12.6 wheels for
Torch 2.11.0, TorchVision 0.26.0 and TorchAudio 2.11.0. ComfyUI remains at `fbed745c8d7d62573b099cd61fe51cb64b9b807e`. The probe requires the
actual RTX 2070 Super, a wheel with `sm_75`, and finite FP16 results from
CUDA matmul, Conv3D and SDPA. The stock workflow uses the CPU text encoder.
These checks do not establish that the complete VACE graph fits in 8 GiB.
[PyTorch 2.11 CUDA release matrix](https://github.com/pytorch/pytorch/blob/v2.11.0/RELEASE.md)

Stop here for the deployment handoff. The probes exercise CUDA without
checkpoints or native video inference.

## Later phase — Ubuntu Bash checkpoint staging and local readiness

Copy the three approved files manually, for example from a removable drive,
into the matching model subdirectories. Alternatively, run the following
explicit download command inside Ubuntu after reviewing storage. It reads
the exact filenames and pinned revision from the existing manifest.

```bash
cd "$repo"
.venv/bin/python - "$wan_data/models" <<'PY'
from pathlib import Path
import subprocess, sys, yaml
cfg = yaml.safe_load(Path('config/native-video.yaml').read_text())
root = Path(sys.argv[1])
for relative in cfg['components']:
    dest = root / relative
    if dest.exists():
        continue
    partial = dest.with_suffix('.safetensors.part')
    url = f"https://huggingface.co/{cfg['repository']}/resolve/{cfg['revision']}/split_files/{relative}"
    subprocess.run(['curl', '-fL', '-C', '-', '-o', str(partial), url], check=True)
    partial.rename(dest)
PY
cd "$repo/docker/comfyui-wan-cuda"
docker compose run --rm -T --no-deps comfyui python /opt/deployment/verify_models.py < ../../config/native-video.yaml
docker compose up -d --no-build
docker compose ps
curl -fsS http://127.0.0.1:18188/system_stats
curl -fsS http://127.0.0.1:18188/object_info/WanVaceToVideo
```

The checkpoint set occupies 11,299,242,015 bytes (10.52 GiB). Allow roughly
12–20 GiB for Docker layers and build cache, plus 2–4 GiB for the Python
environment, fixtures, staging, and outputs. Treat 30–35 GiB of free Linux and
Windows backing storage as a planning allowance. Confirm the actual image
and cache usage with `docker system df` after the build.

## Windows PowerShell — local host telemetry

Run the observer in a dedicated Windows PowerShell 5.1 session on Rasputin.
If Windows blocks the unsigned script on the WSL share, the process-scoped
policy below applies only to that session and expires when it closes. The
example uses Rasputin's `Ubuntu-24.04` registration and assumes the WSL
virtual disk is on `C:`. Adjust the UNC paths and drive for other installs.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
$script = '\\wsl.localhost\Ubuntu-24.04\home\tad\ai-video-remake\docker\comfyui-wan-cuda\windows-memory.ps1'
$state = '\\wsl.localhost\Ubuntu-24.04\home\tad\ai-video-data\comfy-state'
# Check creation and three consecutive replacements with a separate test file.
$testFile = Join-Path $state "windows-memory-check-$PID.json"
& $script -Output $testFile -WslStorageDrive 'C:' -Samples 1
$first = Get-Content -Raw $testFile | ConvertFrom-Json
& $script -Output $testFile -WslStorageDrive 'C:' -Samples 3
$last = Get-Content -Raw $testFile | ConvertFrom-Json
if (($last.epoch - $first.epoch) -lt 4) { throw 'Telemetry samples did not advance' }
Remove-Item -LiteralPath $testFile

& $script -Output (Join-Path $state 'windows-memory.json') -WslStorageDrive 'C:'
```

The helper writes a complete sample to a uniquely named temporary file on
the share, then asks the selected WSL distribution to replace the published
filename atomically using its existing Python 3. The reader continues to use
`windows-memory.json`. An old `windows-memory.json.tmp` from the previous helper
can be left in place. The new helper uses a different staging name.

## Telemetry-only update

After the reviewed correction is published, pull it in Ubuntu. Inspect the
queue before stopping the service. Wait for any active job to finish or
reconcile its receipt before restarting.

```bash
cd /home/tad/ai-video-remake
git pull --ff-only origin main
cd docker/comfyui-wan-cuda
curl -fsS http://127.0.0.1:18188/queue | python3 -m json.tool
# Once queue_running and queue_pending are both empty:
docker compose --env-file .env -f compose.yaml stop comfyui
docker compose --env-file .env -f compose.yaml build comfyui
```

The build uses the existing cache. The changed launcher is copied after
dependency installation. Leave the model, input, output and state mounts in
place. Stop the previous Windows observer and start the corrected one using
the PowerShell commands above. Then start ComfyUI and verify three resource
responses in Ubuntu.

```bash
cd /home/tad/ai-video-remake/docker/comfyui-wan-cuda
docker compose --env-file .env -f compose.yaml up -d --no-build --wait comfyui
python3 - <<'PYCODE'
import json
import time
from urllib.request import urlopen

last_epoch = None
for index in range(3):
    if index:
        time.sleep(3)
    with urlopen('http://127.0.0.1:18189/resources', timeout=5) as response:
        sample = json.load(response)
    epoch = sample['host']['epoch']
    if not 0 <= time.time() - epoch <= 15 or (last_epoch is not None and epoch <= last_epoch):
        raise SystemExit('Windows telemetry is stale or did not advance')
    last_epoch = epoch
    print(index + 1, sample['gpu_used_bytes'], sample['gpu_total_bytes'],
          sample['gpu_utilization_percent'], sample['temperature_c'], epoch)
PYCODE
```

Stop after telemetry validation during this update.

## Ubuntu Bash — reproduce the five-frame workload

Generate the existing synthetic fixture locally on a fresh checkout. The
generator matches the Phase 5B scenery, frame count, and frame rate. Exact PNG
or MP4 bytes can differ across local Pillow and FFmpeg versions. Copy the Phase
5B fixture manually if exact source-byte parity is required.

```bash
cd "$repo"
.venv/bin/python - <<'PY'
from fractions import Fraction
from pathlib import Path
import runpy
make = runpy.run_path('scripts/temporal-acceptance.py')['create_fixture']
make(Path('projects/pvrs/fixtures/phase4a-controls').resolve(), Fraction(12), 4, (320, 192))
PY
curl -fsS http://127.0.0.1:18189/resources
```

Verify fixture upload and retrieval without inference.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from app.comfy import ComfyClient
path = Path('projects/pvrs/fixtures/phase4a-controls/truth/frame-000000009.png')
with ComfyClient('http://127.0.0.1:18188') as client:
    name = client.upload(path)
    subfolder, _, filename = name.rpartition('/')
    assert client.download({'filename': filename, 'subfolder': subfolder, 'type': 'input'}) == path.read_bytes()
PY
```

After the live CUDA probe and model verification pass, run one matched job.
These starting guards reserve 4 GiB of available WSL and Windows memory and
stop at 2 GiB of paging growth, 83 °C, or unsafe container and disk headroom.
Review the values against live idle measurements before submission.

```bash
COMFY_URL=http://127.0.0.1:18188 .venv/bin/python -m app.cli --profile pc-video video-native pvrs phase6a-watercolor \
  --source projects/pvrs/fixtures/phase4a-controls/truth-preview.mp4 \
  --models "$wan_data/models" --comfy-revision fbed745c8d7d62573b099cd61fe51cb64b9b807e \
  --cuda-telemetry http://127.0.0.1:18189 \
  --cuda-min-available-mib 4096 --cuda-max-paging-mib 2048 \
  --start 9 --length 5 --width 256 --height 144 --fps 12 --seed 42 --steps 20 \
  --prompt 'Watercolor painting of a sailboat on a lake, preserve the boat, horizon and camera movement, soft pigment on paper'
```

A completed run publishes its artifacts under
`projects/pvrs/native-video/phase6a-watercolor/`. Reconcile the same known
job ID before restarting the container if the client is interrupted. An
unacknowledged submission requires review before any new job is started.

Stop with `docker compose stop` in Ubuntu and Ctrl+C in the PowerShell observer.
Record the built image ID or tag before updates. Roll back by setting
`WAN_CUDA_IMAGE` to the previous local image and running
`docker compose up -d --no-build`. Keep the workstation's mounted data.

## Inference provider extension points

Both profiles select ComfyUI as the provider independently of their runtime
and accelerator. The native video profile pins components separately.
`app/inference.py` declares provider capabilities and
`app/comfy_video.py` owns the ComfyUI graph, schema validation, cancellation,
and output descriptor rules. The native job records provider, model, execution
location, accelerator and job ID alongside existing recovery fields. Future
cost metadata can be optional.

The native orchestration still uses a ComfyUI-specific observer, model
manifest, loader schema and prompt-based receipts. Still-image generation and
repair still call the ComfyUI client directly. For a future provider, introduce
provider-owned request preparation, artifact transfer and opaque job handles at
those boundaries. Keep projects, frame extraction, masks, caching, postprocessing
and assembly local and independent. A provider may stage inputs by explicit
transfer and return results asynchronously. Each workflow must also declare
its narrower capabilities. The current video workflow is source-conditioned
creative generation. Masked video repair needs its own workflow contract.

A future cloud provider would require explicit selection and authorization
before provisioning, upload, or submission. It would need account and region
provenance, auditable cost limits, retention and cleanup controls and external
credential handling. Local processing makes no cloud calls and does not require
cloud credentials or connectivity once dependencies and weights are installed.

## Phase 6C masked acceptance

Run these commands on Rasputin only after review and after the dedicated
backend and Windows observer have passed the existing readiness checks.
Prepare the exact four five-frame controls. This preparation is CPU-only.

```bash
cd /home/tad/ai-video-remake
.venv/bin/python scripts/check-local-deps.py
PYTHONPATH=. .venv/bin/python scripts/native-restoration-acceptance.py prepare
```

Start with `case=empty` to verify the no-inference path, then run
`case=stationary` before attempting `moving` and `intermittent`.
Run the following block separately for each case. Review the receipt and
lossless output after each run. Keep the current resource limits.

```bash
case=empty
fixture="projects/pvrs/fixtures/phase6c/$case"
prompt='Repair the damaged area of the sailboat and lake scene. Preserve the original sailboat geometry, shoreline, horizon, colors and motion.'
COMFY_URL=http://127.0.0.1:18188 .venv/bin/python -m app.cli --profile pc-video \
  video-native pvrs "phase6c-$case" \
  --source "$fixture/source.mp4" --mask-manifest "$fixture/masks.json" \
  --models /home/tad/ai-video-data/models \
  --comfy-revision fbed745c8d7d62573b099cd61fe51cb64b9b807e \
  --cuda-telemetry http://127.0.0.1:18189 \
  --cuda-min-available-mib 4096 --cuda-max-paging-mib 2048 \
  --start 0 --length 5 --width 256 --height 144 --fps 12 --seed 42 --steps 20 \
  --prompt "$prompt"
```

Use the existing Juggernaut XL checkpoint on a workstation that already
has it. The fixture generator can run independently, but the baseline
export must have the same source SHA-256 as the native run. If encoders
differ across machines, copy the tiny synthetic fixture directory
manually. Use the endpoint for that workstation's existing SDXL
ComfyUI session. Run these commands after the native job or on the other
workstation. Select `mac-dev` instead of `pc-video` on the Mac.

```bash
.venv/bin/python -m app.cli video-init pvrs "phase6c-$case" --source "$fixture/source.mp4"
.venv/bin/python -m app.cli video-extract pvrs "phase6c-$case" --all
.venv/bin/python -m app.cli video-analyze pvrs "phase6c-$case" --all --masks "$fixture/masks"
COMFY_URL=http://127.0.0.1:8188 .venv/bin/python -m app.cli --profile pc-video \
  --model sdxl-photo-inpaint video-repair pvrs "phase6c-$case" --all \
  --prompt "$prompt" --seed 42 --steps 20
baseline="projects/pvrs/benchmarks/phase6c-$case-juggernaut"
PYTHONPATH=. .venv/bin/python scripts/native-restoration-acceptance.py export-baseline \
  --case "$case" --baseline "$baseline"
```

When using two workstations, bring the verified baseline export to the
native job's workstation for evaluation. Keep both runs in the project
tree with the reference fixture. Generate the comparison locally:

```bash
PYTHONPATH=. .venv/bin/python scripts/native-restoration-acceptance.py evaluate \
  --case "$case" --baseline "$baseline"
```

Open `projects/pvrs/native-video/phase6c-<case>/acceptance/report.html`.
It links synchronized playback and magnified source, reference, native
and Juggernaut crops. The adjacent JSON records masked error, edge and
boundary metrics, temporal change, and available timing and resource
evidence. Use the playback and crops to assess geometry and seams.

## Phase 6D regional acceptance

Run on Rasputin after review, using the existing dedicated image and
working Windows telemetry. The regional changes run in the client.
They use stock ComfyUI nodes and need no image rebuild.

```bash
cd /home/tad/ai-video-remake
git pull --ff-only origin main
.venv/bin/python scripts/check-local-deps.py
curl -fsS http://127.0.0.1:18188/system_stats | python3 -m json.tool
curl -fsS http://127.0.0.1:18188/object_info/WanVaceToVideo | python3 -m json.tool
curl -fsS http://127.0.0.1:18188/queue | python3 -m json.tool
curl -fsS http://127.0.0.1:18189/resources | python3 -m json.tool
PYTHONPATH=. .venv/bin/python scripts/native-restoration-acceptance.py prepare
```

Confirm the queue is empty and the Windows telemetry timestamp is fresh.
Define the following helper in the same Ubuntu shell. Choose one fixture
at a time. Start with the empty dry run, then plan stationary. Keep all
job parameters constant across comparisons.

```bash
run_variant() {
  local case=$1 label=$2 strategy=$3 dilation=$4
  shift 4
  local fixture="projects/pvrs/fixtures/phase6c/$case"
  local prompt='Repair the damaged area of the sailboat and lake scene. Preserve the original sailboat geometry, shoreline, horizon, colors and motion.'
  COMFY_URL=http://127.0.0.1:18188 .venv/bin/python -m app.cli --profile pc-video \
    video-native pvrs "phase6d-$case-$label" \
    --source "$fixture/source.mp4" --mask-manifest "$fixture/masks.json" \
    --models /home/tad/ai-video-data/models \
    --comfy-revision fbed745c8d7d62573b099cd61fe51cb64b9b807e \
    --cuda-telemetry http://127.0.0.1:18189 \
    --cuda-min-available-mib 4096 --cuda-max-paging-mib 2048 \
    --start 0 --length 5 --width 256 --height 144 --fps 12 --seed 42 --steps 20 \
    --prompt "$prompt" --strategy "$strategy" --context-padding 32 \
    --conditioning-mask-expansion "$dilation" "$@"
}

run_variant empty C regional 8 --dry-run
case=stationary
run_variant "$case" baseline full-frame 0 --dry-run
run_variant "$case" A regional 0 --dry-run
run_variant "$case" B full-frame 8 --dry-run
run_variant "$case" C regional 8 --dry-run
```

The default strategy is full-frame, with zero mask expansion and optional
postprocessing disabled. The example 32 px context and 8 px dilation are
experimental. Context grows the fixed clip crop. Dilation grows only
the spatial conditioning mask. The planner falls back to full-frame when
the padded crop covers the source or all masks are empty. The dry run
uses source metadata and masks only and makes no backend requests.

After checking the plans, reuse a matching completed Phase 6C baseline.
The comparison tool checks the source, checkpoints, prompt, seed, canvas,
step count, timestamps, and authoritative mask identities. The native
graph uses the same fixed sampler, scheduler, CFG and denoise settings.
Only run the baseline if the old job is absent or incompatible. Run each
new variant separately and review its receipt and resource samples before
continuing. An interrupted job with a known prompt ID is reconciled by
rerunning the same command. An uncertain submission with no ID needs
manual queue or history review before starting another job.

```bash
jobs="projects/pvrs/native-video"
baseline="$jobs/phase6c-$case"
# Only if the existing baseline cannot be reused:
# run_variant "$case" baseline full-frame 0
# baseline="$jobs/phase6d-$case-baseline"

run_variant "$case" A regional 0
run_variant "$case" B full-frame 8
run_variant "$case" C regional 8
```

Use the same procedure for moving and intermittent after stationary
review. The empty case requires no inference. Produce both offline
variants and compare the raw restorations and any derived variants:

```bash
for job in "$baseline" "$jobs/phase6d-$case-A" "$jobs/phase6d-$case-B" "$jobs/phase6d-$case-C"; do
  .venv/bin/python -m app.regional_review derive "$job" || break
done
.venv/bin/python -m app.regional_review compare "$jobs/phase6d-$case-review" \
  "$baseline" "$jobs/phase6d-$case-A" "$jobs/phase6d-$case-B" "$jobs/phase6d-$case-C" \
  --truth "projects/pvrs/fixtures/phase6c/$case/truth"
```

The offline color pass uses robust Lab differences from original valid
pixels in the disposable generated margin and falls back when that margin
is insufficient or inconsistent. An optional `--foreground` directory of
matching binary annotations enables separate foreground and background
MAE. Visual judgments about object geometry should use the comparison
panels. The current fixtures do not carry foreground annotations.

On the registered `Ubuntu-24.04` distro, open
`\\wsl.localhost\Ubuntu-24.04\home\tad\ai-video-remake\projects\pvrs\native-video\phase6d-stationary-review\report.html`
in Windows Explorer. Each job's unprocessed restoration and side-by-side
video remain in its original directory. Derived playback and lossless
artifacts live under `regional-variants/<method>/`.

## Phase 6E native video scaling on Rasputin

Run after the reviewed Phase 6E checkout is available. This uses the existing
dedicated Wan container, its existing three checkpoints and the `pc-video`
application profile. The application-only changes require no Docker rebuild
or restart if backend and telemetry are healthy. Keep the Windows telemetry
helper publishing using the existing deployment procedure.

From Ubuntu WSL2:

```bash
cd ~/ai-video-remake
git switch main
git pull --ff-only origin main
.venv/bin/python -m pip install -e '.[temporal]'
.venv/bin/python -m pip check
.venv/bin/python scripts/check-local-deps.py
.venv/bin/python -c 'import numpy, cv2; print(numpy.__version__, cv2.__version__)'

export COMFY_URL=http://127.0.0.1:18188
curl -fsS "$COMFY_URL/system_stats" | python3 -m json.tool
curl -fsS "$COMFY_URL/object_info/WanVaceToVideo" | python3 -m json.tool
curl -fsS "$COMFY_URL/queue" | python3 -m json.tool
curl -fsS http://127.0.0.1:18189/resources | python3 -m json.tool
sleep 3
curl -fsS http://127.0.0.1:18189/resources | python3 -m json.tool

run6e() {
  .venv/bin/python -m app.native_scaling --models /home/tad/ai-video-data/models "$@"
}
run6e prepare
```

Confirm CUDA is visible, the queue is empty, the VACE node exposes
`control_video` and `control_masks`, and both telemetry requests succeed.
The native runner also checks the actual installed workflow schema before
submission. Planning, fixture preparation, postprocessing and reporting
are offline. Prepare reuses the existing stationary Phase 6C fixture and
creates a dedicated 81-frame lossless source for temporal scaling.

### Resolution

Planning all five tiers is safe. Every live stage requires a separate
`run ... --approve` command. The full-frame ladder changes only the model
canvas. The five source frames, masks, 12 FPS, seed 42, 20 steps, prompt
and model graph are fixed.

```bash
for stage in r256 r384 r512 r640 r832; do run6e plan "$stage" || break; done
```

Start with reuse if the saved Phase 6C stationary job is present.

```bash
run6e run r256 --approve --reuse projects/pvrs/native-video/phase6c-stationary
```

If no compatible baseline exists, issue the following command as the initial
stage. Failed reuse validation leaves no live attempt.

```bash
run6e run r256 --approve
```

After each successful stage, run the corresponding offline Poisson and report
commands. Save and open the printed report path, then review the raw and
Poisson repairs, telemetry, and geometry before separately approving the next
tier. For example:

```bash
run6e postprocess r256
review=$(run6e report) && explorer.exe "$(wslpath -w "$review")"
```

Issue each of these lines individually, in order, only after reviewing and
approving the prior results. Stop at the practical limit.

```bash
run6e run r384 --approve && run6e postprocess r384 && run6e report
run6e run r512 --approve && run6e postprocess r512 && run6e report
run6e run r640 --approve && run6e postprocess r640 && run6e report
run6e run r832 --approve && run6e postprocess r832 && run6e report
```

Choose the practical resolution from the completed tiers using visual fidelity
and headroom. Set `practical` to its stage name. The value below is an example.
Compare its full-frame result with configuration C, using 8 px conditioning
expansion and 32 px context.

```bash
practical=r256
run6e plan regional --resolution "$practical"
```

When `practical=r256`, try this reuse command if the matching Phase 6D job is
available. Use the live command below only when reuse is unavailable or rejected.

```bash
run6e run regional --resolution "$practical" --approve --reuse projects/pvrs/native-video/phase6d-stationary-C
```

```bash
run6e run regional --resolution "$practical" --approve
```

```bash
run6e postprocess regional
review=$(run6e report) && explorer.exe "$(wslpath -w "$review")"
```

### Temporal window

Keep `practical` fixed. This independent ladder uses full-frame conditioning
and centered source windows. Absolute source frames 38–42 are the common scoring
window, with original timestamps and no repeated frames. The per-stage detail
report also shows metrics for all frames. A stationary five-frame result cannot
serve as the temporal five-frame baseline because the source clip differs.

```bash
for stage in t5 t9 t17 t33 t65 t81; do run6e plan "$stage" --resolution "$practical" || break; done
```

Run one of the following lines at a time and review its report before approving
the next line:

```bash
run6e run t5 --resolution "$practical" --approve && run6e postprocess t5 && run6e report
run6e run t9 --resolution "$practical" --approve && run6e postprocess t9 && run6e report
run6e run t17 --resolution "$practical" --approve && run6e postprocess t17 && run6e report
run6e run t33 --resolution "$practical" --approve && run6e postprocess t33 && run6e report
run6e run t65 --resolution "$practical" --approve && run6e postprocess t65 && run6e report
run6e run t81 --resolution "$practical" --approve && run6e postprocess t81 && run6e report
```

### Stop, recovery and reports

Stop after OOM, a resource violation, corrupt output or an unresolved
submission. The suite retains the stage receipt and blocks fresh stages.
An interrupted native job with a known prompt ID can be reconciled using the
same stage and resolution with `--resume`. For example, for an interrupted
`r384` job:

```bash
run6e run r384 --approve --resume
```

Review the local backend queue and history manually when the prompt ID is
unknown. The benchmark will refuse a second submission. A completed stage
can be reopened without rerunning inference. Larger canvases and longer
windows can exceed 8 GiB VRAM, trigger offload and WSL paging, or increase CPU
and disk use even under the same container limits. Treat sampled peaks as
lower bounds. Conditioning timing may include VAE encoding, which the stock
graph does not time separately. Missing timings and telemetry remain unavailable.

Use this command at any point to create a fresh offline report snapshot without
submitting inference or changing existing videos. It includes blocked stages
and links to detail playback, magnified repair regions, difference maps and
per-frame measurements. Raw, Poisson and other existing variants stay in
their original job folders. Keep the project tree together for playback.

```bash
review=$(run6e report) && explorer.exe "$(wslpath -w "$review")"
```

For the default Rasputin checkout, snapshots and stage receipts are under
`\\wsl.localhost\Ubuntu-24.04\home\tad\ai-video-remake\projects\pvrs\benchmarks\phase6e`.

### Phase 6E.1 supervised t65 retry

Keep the existing CUDA backend and Windows telemetry helper running. Verify
readiness and an empty queue using the Phase 6E commands above. Keep the same
ComfyUI process so its in-memory history can confirm the previous t65 prompt.
A missing history entry, an active queue, or an unreachable backend blocks
the retry. Run this on Rasputin after updating the checkout:

```bash
cd /home/tad/ai-video-remake
git pull --ff-only origin main
export COMFY_URL=http://127.0.0.1:18188
.venv/bin/python -m app.native_scaling --models /home/tad/ai-video-data/models \
  run t65 --resolution r512 --approve --retry-failed --max-temperature-c 85
```

The retry creates a new attempt directory (normally `phase6e-t65-attempt-2`)
and preserves the first job, workflow, and telemetry. The 85°C stop threshold
applies only to that attempt. The default for new attempts remains 83°C.
The allowed override range is 83–85°C. Hardware protections, memory, paging,
disk, and telemetry guards retain their existing behavior.

If the client connection drops and the retry has a known prompt ID, reconcile
using the same thermal threshold and `--resume` in place of `--retry-failed`.
An ambiguous acknowledgement requires manual inspection. A terminal failure
requires another explicit decision.

After successful completion, generate screened Poisson and the report offline:

```bash
.venv/bin/python -m app.native_scaling postprocess t65 &&
review=$(.venv/bin/python -m app.native_scaling report) &&
printf '%s\n' "$(wslpath -w "$review")" &&
explorer.exe "$(wslpath -w "$review")"
```

The report compares completed quality results and shows each attempt's
thermal limit, telemetry, timing, and prompt ID separately. Stop at t65 for review.

## Phase 6F reference-image conditioning

Use the existing dedicated Wan backend, models and Windows telemetry helper.
Each arm stays at 512×288, 12 FPS, seed 42 and 20 steps, using the Phase 6E
prompt, Euler/simple, CFG 5, denoise 1, full-frame mode and zero expansion.
The initial A–D comparisons cover a 33-frame clip and score absolute source
frames 38–42. The synthetic full-scene and cropped sailboat references use
frame 21. The alternate full scene uses frame 60. These clean inputs come
from the same synthetic scene but lie outside the 33-frame clip and scoring
window. The optional 81-frame clip contains both reference source frames.

From Ubuntu WSL2:

```bash
cd /home/tad/ai-video-remake
git switch main
git pull --ff-only origin main
.venv/bin/python -m pip check
.venv/bin/python scripts/check-local-deps.py
export COMFY_URL=http://127.0.0.1:18188

run6f() {
  .venv/bin/python -m app.native_scaling --reference-benchmark \
    --models /home/tad/ai-video-data/models "$@"
}

run6f prepare
curl -fsS "$COMFY_URL/system_stats" | .venv/bin/python -m json.tool
curl -fsS "$COMFY_URL/queue" | .venv/bin/python -m json.tool
curl -fsS http://127.0.0.1:18189/resources | .venv/bin/python -m json.tool
curl -fsS "$COMFY_URL/object_info/WanVaceToVideo" | .venv/bin/python -m json.tool
curl -fsS "$COMFY_URL/object_info/TrimVideoLatent" | .venv/bin/python -m json.tool

for stage in a b c d; do run6f plan "$stage" || break; done
```

Confirm a CUDA device, an empty queue and fresh Windows telemetry. The VACE
schema must expose `reference_image` as IMAGE and output slot 3 as INT.
`TrimVideoLatent` must accept LATENT samples and an INT trim amount.
The client applies EXIF orientation and aspect-fits the reference onto a
neutral-gray RGB canvas. The pinned implementation receives the target
dimensions and encodes one still as a leading latent slice. The graph passes
the emitted trim count to the stock trim node before VAE decoding. Saved frame
count, dimensions and batch ordering are checked before publication.

Use the saved Phase 6E t33 job path from its successful receipt. This verifies
saved output and workflow hashes without a backend submission:

```bash
baseline=$(.venv/bin/python - <<'PY'
import json
from app.config import configuration_directory, projects_directory

configuration_directory()
receipt = json.loads((projects_directory()/'pvrs/benchmarks/phase6e/stage-t33.json').read_text())
assert receipt['status'] == 'completed', receipt['status']
print(receipt['job'])
PY
) &&
run6f run a --approve --reuse "$baseline"
```

Run the first reference-conditioned tier only after A verifies. Stop at B for
visual and resource review before separately approving C or D.

```bash
run6f run b --approve
```

The native CUDA resource guards remain active, including the default 83°C
thermal guard. Reference conditioning adds a VAE encode and a leading sampler
latent slice. Its live memory and time overhead remain to be measured.

Generate the report after B. Raw output is used for the primary review.
The offline Poisson variant is optional.

```bash
review=$(run6f report) &&
printf '%s\n' "$(wslpath -w "$review")" &&
explorer.exe "$(wslpath -w "$review")"
```

```bash
# Optional offline processing, followed by an updated snapshot.
run6f postprocess b &&
review=$(run6f report) &&
explorer.exe "$(wslpath -w "$review")"
```

The default report directory in Windows Explorer is
`\\wsl.localhost\Ubuntu-24.04\home\tad\ai-video-remake\projects\pvrs\benchmarks\phase6f`.
Open `matched/report.html` from the snapshot for synchronized playback.
Reports include source and undamaged ground truth, processed references,
the central repair regions, timing and sampled resource use. Preserve the
project tree for relative media links.

If B was interrupted with a known prompt ID, use the first command below to
reconcile it. Use the second command only after a terminal unsuccessful
result and an explicit decision to retry. Keep the same ComfyUI process so
live history can verify terminal failure. An ambiguous or missing prompt ID
requires manual review.

```bash
run6f run b --approve --resume
```

```bash
run6f run b --approve --retry-failed
```

C and D have separate approvals, `run6f run c --approve` and
`run6f run d --approve`. After reviewing all 33-frame arms, the matching
`confirm-b`, `confirm-c` or `confirm-d` stage can be planned separately.
Run a confirmation only with explicit approval for that 81-frame workload.

### Phase 6F.1 recover a job blocked before submission

Use `--retry-blocked` for a verified pre-submission block in either benchmark
suite. Keep `--resume` for reconciling a known prompt ID and `--retry-failed`
for a verified terminal backend failure. These options are mutually exclusive.
The blocked retry keeps the same plan, original guard settings and endpoint.
It rechecks CUDA telemetry and the queue before allocating an attempt and
again before submitting. The old attempt stays in its original directory,
and its receipt is archived in the stage's attempt history.

For the original arm B NVML failure, the benchmark receipt alone is
insufficient. The new CLI also checks the original native job receipt.
The legacy runner wrote `preparing` before preflight and atomically recorded
`submitting` before contacting the prompt endpoint. For this legacy reference
attempt to qualify, the native job must still be `preparing`, with no prompt
or provider job ID, and its directory must contain exactly `job.json` and
`reference.png`. The reference hash, original plan and guard settings must
match. A workflow, additional artifacts, or a missing receipt blocks this
legacy path. There is no migration or hand-edit step.

On Rasputin, keep the existing container and Windows telemetry helper running.
Use these read-only checks before approving the retry:

```bash
cd /home/tad/ai-video-remake
git switch main
git pull --ff-only origin main
export COMFY_URL=http://127.0.0.1:18188
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from app.config import configuration_directory, projects_directory

configuration_directory()
project = projects_directory() / 'pvrs'
stage = json.loads((project / 'benchmarks/phase6f/stage-b.json').read_text())
job_dir = Path(stage['job'])
job = json.loads((job_dir / 'job.json').read_text())
print('Benchmark status:', stage['status'])
print('Native status:', job['status'])
print('Prompt IDs:', stage.get('prompt_id'), job.get('prompt_id'))
print('Native submission marker:', job.get('submission_attempted', 'legacy'))
print('Native artifacts:', sorted(path.name for path in job_dir.iterdir()))
PY
curl -fsS "$COMFY_URL/queue" | .venv/bin/python -m json.tool
curl -fsS http://127.0.0.1:18189/resources | .venv/bin/python -m json.tool
```

If the evidence and readiness checks match, explicitly authorize one arm B
submission:

```bash
.venv/bin/python -m app.native_scaling --reference-benchmark \
  --models /home/tad/ai-video-data/models run b --approve --retry-blocked
```

If the CLI refuses recovery, leave both receipts untouched and review its
reason. A missing prompt ID alone cannot authorize another submission.
