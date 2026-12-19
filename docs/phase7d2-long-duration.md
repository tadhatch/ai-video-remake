# Phase 7D.2 long-duration acceptance

Phase 7D.1 passed Rasputin technical and visual acceptance. All 720
decoded master frames verified. V6 was preferred in review. RGB MAE
went from 13.853448 in raw to 12.259214 in V6. Ownership-transition
error went from 11.714395 to 9.897300. The run reported no temporal
regressions. Raw remains the default.

The two-minute 12 FPS fixture uses the same seed-42 continuous sailboat
generator with separate truth, damaged PNGs and binary masks.
`fixture.json` records exact rational timestamps, damage cases and
content hashes. Inspect the immutable plan to get actual generation,
skip, overlap and padding counts. Truth is used for evaluation.
The fixture is video-only. Audio, subtitle and VFR support are covered
by separate regression tests.

The batch preview names an ordered prefix of planned windows and issues
a token bound to the plan, ordered window IDs, batch limit, approval and full attempt ledger. A batch command requires
the token and explicit live approval. Each window uses the native
single-window controller with its idle queue check, disk check,
resource preflight and ongoing watchdog. The batch holds the shared
execution and CUDA transport locks across all its windows. It allows
only the current window's expected completion to change the approved
ledger between submissions.
A failed, ambiguous, interrupted or corrupt window stops the batch.
The batch receipt records the last checkpoint. Read-only status combines
it with current window and native receipts and flags an abandoned running
batch for review. Completion checkpoints retain the sampled native
resource summary for each completed attempt. Resource maxima and minima come from recorded samples.
Runtime estimates use completed batch windows of the same slot count
and exclude setup and transfers. Inspect actual telemetry between short
approved batches. Keep supplemental cooling active and the 83°C limit.

## Rasputin setup

Deploy the reviewed revision through Git. In Ubuntu WSL:

```bash
set -euo pipefail
cd ~/ai-video-remake
test -z "$(git status --porcelain)"
git switch main
git pull --ff-only origin main
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"
py=.venv/bin/python
models=/home/tad/ai-video-data/models
export COMFY_URL=http://127.0.0.1:18188
"$py" scripts/check-local-deps.py
"$py" -m pip check
"$py" - "$models" <<'PY'
from pathlib import Path
import sys
from app.native_video import components

name, files = components(Path('config/native-video.yaml'), Path(sys.argv[1]))
print(name)
for item in files.values():
    print(item['filename'], item['bytes'], item['sha256'])
PY
video=phase7d2-long-live
fixture="projects/pvrs/fixtures/$video"
"$py" -m app.extended_acceptance prepare "$fixture" --count 1440
"$py" -m app.cli video-init pvrs "$video" --source "$fixture/source.mp4"
"$py" -m app.cli video-analyze pvrs "$video" --all --masks "$fixture/masks"
plan=$("$py" -m app.long_video_cli plan pvrs "$video" --profile pc-video \
  --length 33 --overlap 8 --stride 25 --fps 12 --width 512 --height 288 \
  --seed 42 --steps 20 --strategy fixed --ownership interior --explicit-scenes-only \
  --prompt 'Repair the damaged sailboat and preserve geometry, color, and motion.' |
  "$py" -c 'import json,sys; print(json.load(sys.stdin)["path"])')
"$py" -m app.long_video_cli validate "$plan"
"$py" -m app.extended_acceptance inspect "$plan" "$fixture"
source scripts/phase7d1-wsl.sh
run7d init --approve
```

Restore after reopening WSL. This rediscovers and validates the existing
ledger before setting up the batch helper.

```bash
cd ~/ai-video-remake &&
  source scripts/phase7d1-wsl.sh &&
  restore_7d phase7d2-long-live

batch7d() {
  "$py" -m app.long_video_batch --live --models "$models" "$plan" "$@"
}
```

In Windows PowerShell, start the existing telemetry writer and keep
that shell running.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
$script = '\\wsl.localhost\Ubuntu-24.04\home\tad\ai-video-remake\docker\comfyui-wan-cuda\windows-memory.ps1'
$state = '\\wsl.localhost\Ubuntu-24.04\home\tad\ai-video-data\comfy-state'
& $script -Output (Join-Path $state 'windows-memory.json') -WslStorageDrive 'C:'
```

Use a separate WSL terminal for continuous GPU monitoring:

```bash
nvidia-smi --query-gpu=timestamp,temperature.gpu,memory.used,utilization.gpu \
  --format=csv -l 2
```

Inspect `docker ps` and `nvidia-smi`. Confirm other CUDA workloads
are idle and supplemental cooling is active before starting the backend.

```bash
(cd docker/comfyui-wan-cuda && docker compose up -d --no-build && docker compose ps) &&
  curl -fsS "$COMFY_URL/system_stats" &&
  check7d &&
  run_window w000001
```

Inspect the first window and the resource summary before proceeding.

```bash
(
set -euo pipefail
run7d validate >/tmp/phase7d2-first-window-validation.json
job=$(run7d window --window w000001 | "$py" -c '
import json,sys
w=json.load(sys.stdin)
assert w["status"]=="completed"
print(w["attempts"][-1]["native_job"])
')
"$py" -m json.tool "$job/resource-summary.json"
printf 'First window %s\n' "$job"
)
```

Run this function once per reviewed small batch. The displayed order
lists every window being approved. The CLI rechecks the native guards
for each submission. Each call requires a fresh operator confirmation.

```bash
run_reviewed_batch() {
  local offer token answer receipt
  local args=(--limit 3)
  if (( $# )); then args+=(--windows "$@"); fi
  offer=$(batch7d preview "${args[@]}") || return 1
  printf '%s\n' "$offer" || return 1
  token=$(printf '%s\n' "$offer" | "$py" -c 'import json,sys; print(json.load(sys.stdin)["approval_token"])') || return 1
  read -r -p 'Review the listed windows, confirm cooling is active and type approve: ' answer || return 1
  test "$answer" = approve || return 1
  check7d || return 1
  receipt=$(batch7d run "${args[@]}" --approve "$token" --approve-live) || return 1
  receipt=${receipt##*/}
  batch7d status "${receipt%.json}" || return 1
}
run_reviewed_batch w000002 w000003 w000008
```

After reviewing the first batch, issue `run_reviewed_batch` individually
for each subsequent batch.

From another WSL shell, restore the environment and use
`batch7d status BATCH_ID` with the emitted batch ID. After stopping,
inspect `run7d status` and the affected `run7d window --window ID`.
For a known acknowledged prompt, confirm cooling and explicitly run
`run7d resume --approve-live`. For a verified terminal failure or
proven pre-submission block, confirm cooling and run
`check7d && run7d retry --window ID --approve --approve-live` with the
reviewed ID. Ambiguous and corrupt attempts require manual review.
Preview and explicitly approve a new batch after recovery.

## Assemble and review

```bash
(
set -euo pipefail
run7d validate >/tmp/phase7d2-window-validation.json
run7d select --publish >/tmp/phase7d2-selection.json
selection="${plan%/*}/live-cuda/selected-frames.json"
expected=$("$py" -c 'import json; x=json.load(open("/tmp/phase7d2-selection.json")); assert x["frame_count"]==1440; print(x["sha256"])')
printf '%s  %s\n' "$expected" "$selection" | sha256sum --check --strict

mkdir -p projects/pvrs/benchmarks
out=$(mktemp -d "projects/pvrs/benchmarks/phase7d2-long-live.XXXXXX")
"$py" -m app.overlap_diagnostics "$plan" --live --selection-sha256 "$expected" \
  --truth "$fixture/truth" --output "$out/overlap"
for mode in raw adaptive adaptive-luminance; do
  run7d correct --mode "$mode" --selection-sha256 "$expected" \
    --truth "$fixture/truth" --output "$out" >"$out/$mode.json"
done
printf '%s  %s\n' "$expected" "$selection" | sha256sum --check --strict
"$py" -m app.extended_acceptance review "$plan" "$fixture" "$out" "$out/overlap/diagnostics.json"

export PHASE7D_REPORT="$(/usr/bin/wslpath -w "$(realpath "$out/review.html")")"
export PHASE7D_FOLDER="$(/usr/bin/wslpath -w "$(realpath "$out")")"
export WSLENV="${WSLENV:+$WSLENV:}PHASE7D_REPORT:PHASE7D_FOLDER"
/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile \
  -Command '$ErrorActionPreference="Stop"; Start-Process -FilePath $env:PHASE7D_REPORT; Start-Process -FilePath $env:PHASE7D_FOLDER'
)
```

Review sustained repairs, activation and deactivation, the adjacent
ownership transitions and the worst regressions alongside aggregate
metrics. Historical short-window timings are planning context.

## Storage observations

The preliminary portable review used about 660 MiB. Three V0
reference packages occupied about 356 MiB, including about 238 MiB
of repeated raw PNGs and video packages. Mode-specific masters and
comparisons make each review independently portable. A shared
content-addressed raw package could remove those copies in a later
reporting phase. The aggregate review uses relative links to the
existing mode media.
