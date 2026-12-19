# Source from Ubuntu WSL after loading the Phase 7D.1 session variables.
run7d() {
  "$py" -m app.long_video_run --live --models "$models" "$plan" "$@"
}

check7d() {
  local queue
  queue=$(curl -fsS --max-time 5 "$COMFY_URL/queue") || return 1
  "$py" -c '
import json, sys
queue = json.loads(sys.argv[1])
if queue.get("queue_running") != [] or queue.get("queue_pending") != []:
    raise SystemExit("ComfyUI queue is busy or its state is unknown")
' "$queue" || return 1
  "$py" - <<'PY' || return 1
from time import sleep
from types import SimpleNamespace

from app.native_video import cuda_configuration, cuda_preflight

options = SimpleNamespace(cuda_telemetry='http://127.0.0.1:18189',
                          cuda_min_available_mib=4096, cuda_max_paging_mib=2048)
cuda = cuda_configuration(options, 83)
initial = cuda_preflight(cuda)
for _ in range(2):
    sleep(2)
    cuda_preflight(cuda, initial)
print('Idle queue and three fresh resource samples verified.')
PY
}

run_window() {
  local name="$1" approval status result
  status=$(run7d window --window "$name") || return 1
  "$py" -c '
import json, sys
if json.loads(sys.argv[1]).get("status") != "planned":
    raise SystemExit("Window must be planned. Inspect status or use explicit recovery.")
' "$status" || return 1
  read -r -p "Confirm supplemental cooling is active and approve $name by typing its ID: " approval || return 1
  if [ "$approval" != "$name" ]; then
    printf '%s\n' 'Window approval or cooling confirmation absent.' >&2
    return 1
  fi
  check7d || return 1
  result=$(run7d run --window "$name" --approve-live) || return 1
  "$py" -c '
import json, sys
items = json.loads(sys.argv[2])
if len(items) != 1 or items[0].get("window") != sys.argv[1] or items[0].get("status") != "completed":
    raise SystemExit("No verified completion. Inspect the window before proceeding.")
print("Verified completion", sys.argv[1])
' "$name" "$result" || return 1
}

restore_7d() {
  py=.venv/bin/python
  models=/home/tad/ai-video-data/models
  export COMFY_URL=http://127.0.0.1:18188
  video="${1:-phase7d1-extended-live}"
  fixture="projects/pvrs/fixtures/$video"
  local plans=(projects/pvrs/videos/"$video"/long-video-plans/*/plan.json)
  if [ "${#plans[@]}" -ne 1 ] || [ ! -f "${plans[0]}" ]; then
    printf '%s\n' 'Expected exactly one existing acceptance plan.' >&2
    return 1
  fi
  plan="${plans[0]}"
  test -x "$py" || return 1
  test -f "$fixture/fixture.json" || return 1
  test -d "$fixture/truth" || return 1
  test -f "${plan%/*}/live-cuda/approval.json" || return 1
  "$py" -m app.long_video_cli validate "$plan" || return 1
  "$py" -m app.extended_acceptance inspect "$plan" "$fixture" || return 1
  run7d status || return 1
}
