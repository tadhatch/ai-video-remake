# Phase 7B.2 native CUDA transport and acceptance

Phase 7B.1 closed at `186b74e`. Its simulator, saved comparisons and reports
remain available. Phase 7B.2 implements the live transport. The acceptance
procedure below requires a separate approval. During development the live
code path was exercised with mocked ComfyUI HTTP responses and mocked
telemetry on the Mac. ComfyUI schema and WebSocket timing were stubbed in
the transport harness. Actual GPU inference, model loading, throughput
and restoration quality remain to be measured.

## Lifecycle and boundaries

The immutable plan binds a separate `live-cuda/` execution ledger. A live
run accepts **one named window** and must carry `--approve-live`. The
workstation lock serializes cooperating long-video commands. Keep any
other ComfyUI clients and the original NVIDIA backend idle during acceptance.

The controller stages ordered original PNGs and approved masks into a local
lossless carrier with a window-local clock. It verifies decoded pixels
against the original extracted frames and records original absolute PTS,
processing slots, padding and both sets of file hashes. The native adapter
checks the carrier, authoritative masks and model-space staging hashes.
Synthetic slots get empty conditioning masks and are excluded from final
ownership. For a clean real slot, selection uses the original extracted
PNG bytes. An explicitly selected same-scene source reference retains its
own source and native-preprocessing hashes. The first live fixture uses
no reference. The controller and native adapter both verify output
identity, and the report preserves the native job and prompt for each
candidate. The original plan and authoritative masks stay immutable.

The native job receipt owns submission intent and prompt acknowledgement.
The window receipt records orchestration state and links to the native
receipt. Resume reconciles a known prompt from history or the active queue,
and can import an already completed native job. A missing prompt after
submission intent, a missing native receipt after handing over execution,
or missing history with no queue entry stays unresolved. A terminal failure
requires prompt-correlated unsuccessful history and an idle queue before
explicit retry. A recorded pre-submission block can be retried explicitly
after fresh guards pass. A new attempt uses a new native job name. Existing
attempts and interrupted publication artifacts are preserved.

The native adapter collects fresh telemetry and checks the dedicated
backend's queue before each submit. The usual 83°C temperature stop,
4 GiB available-memory floor, 2 GiB paging-growth limit and 5 GiB disk
stop remain in effect. The native resource summary records sampled GPU
temperature and VRAM, allocator peaks when available, container RAM,
Windows and WSL available memory, paging and free disk. Observed WebSocket
node boundaries are reported for model loaders, text encoding, conditioning,
sampling and decode where available. Loader timing is a node wall-clock
observation. Lazy loading or cached nodes may prevent isolating model-load
time. Staging, validation and assembly use separately recorded wall time.
The 58-frame workload projects **136.478 seconds** of backend work
from two 68.239-second Phase 6E t33 measurements. Loading, transfers,
thermal behavior, verification and assembly may change elapsed time.

## Repository and dependency updates

After the Phase 7B.2 revision has been shared and live acceptance approved,
run the following in Ubuntu WSL2. Use the existing dedicated image and
checkpoint set. The fixture destination must be new.

```bash
set -e -o pipefail
cd ~/ai-video-remake
git switch main
git pull --ff-only origin main
git log -1 --oneline
py=.venv/bin/python
"$py" -m pip install --no-deps -e .
"$py" -m pip check
"$py" scripts/check-local-deps.py
"$py" -c 'import cv2, numpy; import app.long_video_live'
models=/home/tad/ai-video-data/models
export COMFY_URL=http://127.0.0.1:18188
"$py" - "$models" <<'PY'
from pathlib import Path
import sys
from app.native_video import components
name, files = components(Path('config/native-video.yaml'), Path(sys.argv[1]))
print(name)
for component in files.values():
    print(component['filename'], component['bytes'], component['sha256'])
PY
```

## Windows telemetry startup

Start the existing Windows memory observer in a separate Windows
PowerShell 5.1 session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
$script = '\\wsl.localhost\Ubuntu-24.04\home\tad\ai-video-remake\docker\comfyui-wan-cuda\windows-memory.ps1'
$state = '\\wsl.localhost\Ubuntu-24.04\home\tad\ai-video-data\comfy-state'
& $script -Output (Join-Path $state 'windows-memory.json') -WslStorageDrive 'C:'
```

## ComfyUI startup and resource verification

In the original WSL shell, stop here if another ComfyUI backend or CUDA
compute job is active. Start the existing dedicated container:

```bash
docker ps
nvidia-smi
(cd docker/comfyui-wan-cuda && docker compose up -d --no-build && docker compose ps)
curl -fsS "$COMFY_URL/system_stats" | "$py" -m json.tool
curl -fsS "$COMFY_URL/object_info/WanVaceToVideo" > /tmp/phase7b2-vace-schema.json

check7b() {
  curl -fsS "$COMFY_URL/queue" | "$py" -c 'import json,sys; q=json.load(sys.stdin); assert q.get("queue_running")==q.get("queue_pending")==[]; print("Queue idle")'
  "$py" - <<'PY'
from time import sleep
from types import SimpleNamespace
from app.native_video import cuda_configuration, cuda_preflight
args = SimpleNamespace(cuda_telemetry='http://127.0.0.1:18189',
                       cuda_min_available_mib=4096, cuda_max_paging_mib=2048)
cuda = cuda_configuration(args, 83)
baseline = cuda_preflight(cuda)
for _ in range(2):
    sleep(2)
    cuda_preflight(cuda, baseline)
print('Three resource samples passed the existing guards.')
PY
}
check7b
```

## Fixture preparation and plan validation

```bash
video=phase7b2-sailboat
fixture="projects/pvrs/fixtures/$video"
PYTHONPATH=. "$py" scripts/long-video-fixture.py "$fixture" --count 58 --fps 12
"$py" -m app.cli video-init pvrs "$video" --source "$fixture/source.mp4"
"$py" -m app.cli video-analyze pvrs "$video" --all --masks "$fixture/masks"
plan=$("$py" -m app.long_video_cli plan pvrs "$video" --profile pc-video \
  --length 33 --overlap 8 --stride 25 --fps 12 --width 512 --height 288 \
  --seed 42 --steps 20 --strategy fixed --ownership interior \
  --prompt 'Repair the damaged sailboat and preserve geometry, colors, and motion.' |
  "$py" -c 'import json,sys; print(json.load(sys.stdin)["path"])')
"$py" -m app.long_video_cli validate "$plan"
"$py" -m app.long_video_cli estimate "$plan"
"$py" -m app.long_video_cli report "$plan"
"$py" - "$plan" <<'PY'
import json, sys
with open(sys.argv[1]) as file:
    plan = json.load(file)['plan']
assert plan['status'] == 'planned' and plan['timelines']['model_cadence_matches_source']
assert [w['source_range'] for w in plan['windows']] == [[0, 33], [25, 58]]
assert all(w['initial_state'] == 'planned' and not w['padding_frames'] for w in plan['windows'])
assert [r['source_index'] for r in plan['output_ownership'] if len(r['repair_candidates']) == 2] == [25, 27, 30, 32]
PY
run7b() { "$py" -m app.long_video_run --live --models "$models" "$plan" "$@"; }
run7b init --approve
run7b status
```

## Window A execution

Submit this block only after explicitly approving Window A. Review the
native resource summary, report, and damaged candidate frames before
approving Window B. Stop on a resource guard, unresolved prompt or invalid
candidate.

```bash
check7b
run7b run --window w000001 --approve-live
```

## Window A review checkpoint

Verify the outputs and resource receipt before separately approving Window B.

```bash
run7b validate
run7b window --window w000001
run7b report --truth "$fixture/truth"
job_a=$(run7b window --window w000001 |
  "$py" -c 'import json,sys; w=json.load(sys.stdin); assert w["status"]=="completed"; print(w["attempts"][-1]["native_job"])')
"$py" -m json.tool "$job_a/resource-summary.json"
explorer.exe "$(wslpath -w "${plan%/*}/live-cuda")"
```

A known interrupted attempt can be reconciled with
`run7b resume --approve-live`. An explicitly reviewed blocked or
terminal failed window can be retried with
`run7b retry --window w000001 --approve --approve-live`, using the
appropriate window ID. An uncertain prompt or corrupt result stays blocked.

## Window B execution

Submit this block only after reviewing Window A and separately approving
Window B. The interior-distance policy is fixed in the plan. All competing
candidates remain available for both windows.

```bash
check7b
run7b run --window w000002 --approve-live
```

## Final assembly and verification

```bash
run7b validate
run7b candidates
run7b select --publish
run7b assemble
run7b assemble --comparison
"$py" - "$plan" <<'PY'
from pathlib import Path
import sys
from app.long_video_live import LiveExecution
from app.video_assembly import verify_published
from app.video_manifest import Manifest
execution = LiveExecution(Path(sys.argv[1]))
with Manifest.open(execution.video, readonly=True) as manifest:
    for profile in ('master', 'comparison'):
        result = verify_published(manifest, f'7b2-{execution.plan_hash[:24]}-{profile}')
        assert result['frame_count'] == 58
        print(profile, result['output'], result['max_timestamp_error_seconds'])
PY
```

## Offline quality review

```bash
run7b report --truth "$fixture/truth"
explorer.exe "$(wslpath -w "${plan%/*}/live-cuda/review.html")"
explorer.exe "$(wslpath -w "${plan%/*}/live-cuda")"
```

The offline report is `live-cuda/review.html` beside the plan. It links the
source and both native window videos, the synchronized comparison and
lossless master. It shows enlarged overlap repairs, optional truth
crops, pairwise differences against the first window, temporal residuals
near ownership changes, timestamps, validation and the timing and resource
receipts. Residuals use a fixed image coordinate system and are diagnostic.
The Phase 3C master uses Matroska's time base and reports measured mux
rounding against the exact source timeline. No resampling or automatic
cross-window blending is performed. VFR or model-cadence mismatch remains
ineligible. Phase 6F live reference and Phase 6I combined Wan quality
acceptance remain outstanding.

## Ubuntu FFmpeg 6.1 assembly compatibility

For ordinary assemblies, the same escaped `setts` expression is passed
directly with `-bsf:v`. This supports the Ubuntu 24.04 stock FFmpeg 6.1.1
CLI. The regression suite also exercises the newer CLI. Newly published
assemblies retain `duration.bsf` beside the video and assembly receipt.

Long VFR masters can produce an expression too large for a process
argument. Assembly uses a conservative 64 KiB per-expression ceiling
and checks the remaining argument and environment budget. When the
expression exceeds either limit, it retains the file-backed transport on
FFmpeg builds that recognize `-/bsf:v`. FFmpeg 6.1 builds without that
option stop with an explicit error for those oversized expressions.
Comparison and preview use a constant final-hold expression. On older
FFprobe builds that omit the final MP4 packet duration, verification
checks the exact video-track endpoint from its integer start and
duration ticks. The existing timestamp tolerances still apply.

### Resume assembly after both live windows have completed

Run this block in Ubuntu WSL2. It updates the clean checkout and uses the
existing Phase 7B.2 fixture and plan directory. It locates the
one selection receipt whose hash matches the accepted Rasputin run.
This block reads the already completed candidates, publishes assembly
artifacts, and generates the quality report. It requires FFmpeg and
FFprobe on the local WSL path.

```bash
(
set -euo pipefail
cd ~/ai-video-remake
if [ -n "$(git status --porcelain)" ]; then
  printf '%s\n' 'Working tree is dirty. Stop and review local changes.' >&2
  exit 1
fi
git switch main
git pull --ff-only origin main
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"
py=.venv/bin/python
export COMFY_URL=http://127.0.0.1:18188
fixture=projects/pvrs/fixtures/phase7b2-sailboat
expected=ce8bfa0223fc07f6e7bf1f6873558358b10757c90f9a86ad6ac02099cd66727f
plan=$("$py" - "$expected" <<'PY'
from pathlib import Path
import hashlib
import sys

root = Path('projects/pvrs/videos/phase7b2-sailboat/long-video-plans')
matches = [selection.parent.parent / 'plan.json'
           for selection in root.glob('*/live-cuda/selected-frames.json')
           if hashlib.sha256(selection.read_bytes()).hexdigest() == sys.argv[1]]
if len(matches) != 1 or not matches[0].is_file():
    raise SystemExit('Expected exactly one existing plan with the accepted selection hash')
print(matches[0].resolve())
PY
)
selection="${plan%/*}/live-cuda/selected-frames.json"
printf '%s  %s\n' "$expected" "$selection" | sha256sum --check --strict
run7b() { "$py" -m app.long_video_run --live "$plan" "$@"; }
run7b validate | "$py" -c 'import json,sys; windows=json.load(sys.stdin); assert set(windows)=={"w000001","w000002"} and all(len(frames)==33 for frames in windows.values()); print("Both 33-frame windows verified")'
run7b assemble
run7b assemble --comparison
"$py" - "$plan" <<'PY'
from pathlib import Path
import sys
from app.long_video_live import LiveExecution
from app.video_assembly import verify_published
from app.video_manifest import Manifest

execution = LiveExecution(Path(sys.argv[1]))
with Manifest.open(execution.video, readonly=True) as manifest:
    for profile in ('master', 'comparison'):
        result = verify_published(manifest, f'7b2-{execution.plan_hash[:24]}-{profile}')
        assert result['frame_count'] == result['decoded_frames_verified'] == 58
        assert result['max_timestamp_error_seconds'] <= result['timestamp_tolerance_seconds']
        if profile == 'master':
            assert result['lossless_frames_verified'] == 58
        print(profile, result['output'], result['max_timestamp_error_seconds'])
PY
printf '%s  %s\n' "$expected" "$selection" | sha256sum --check --strict
run7b report --truth "$fixture/truth"
report="${plan%/*}/live-cuda/review.html"
test -f "$report"
export PHASE7B_REVIEW="$(wslpath -w "$report")"
export WSLENV="${WSLENV:+$WSLENV:}PHASE7B_REVIEW"
powershell.exe -NoProfile -Command 'Start-Process -FilePath $env:PHASE7B_REVIEW -ErrorAction Stop'
)
```
