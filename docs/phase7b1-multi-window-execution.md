# Phase 7B.1 multi-window execution simulation

Phase 7A closed at `19fb2e5eefefa101fbc53c140bbfd4d650141640`. The Phase 7A
review, previous benchmark artifacts and production defaults are preserved.
Phase 6F reference conditioning and Phase 6I combined Wan quality evaluation
remain open on Rasputin.

## Run the simulation on the Mac

The commands in this section use only the local simulated backend. Its RGB repair candidates
are authored deterministically by window and slot. They test ownership and
verification and provide no evidence about Wan reconstruction quality.

From the repository root, use new fixture and video names for each independent
acceptance run:

```bash
set -e
py=.venv/bin/python
video=phase7b1-demo
fixture="projects/pvrs/fixtures/$video"
PYTHONPATH=. "$py" scripts/long-video-fixture.py "$fixture"
"$py" -m app.cli video-init pvrs "$video" --source "$fixture/source.mp4"
"$py" -m app.cli video-analyze pvrs "$video" --all --masks "$fixture/masks"
plan=$("$py" -m app.long_video_cli plan pvrs "$video" \
  --profile pc-video --length 33 --overlap 8 --fps 12 --width 512 --height 288 \
  --prompt 'Repair the damaged sailboat and preserve geometry, colors, and motion.' |
  "$py" -c 'import sys,json; print(json.load(sys.stdin)["path"])')
run7b() { "$py" -m app.long_video_run "$plan" "$@"; }
run7b init --approve
run7b run --window w000001 --simulate-fault preflight
run7b window --window w000001
run7b retry --window w000001 --approve
run7b run --window w000002 --simulate-fault interrupt
run7b resume
run7b status
run7b validate
run7b candidates
run7b select
run7b assemble
run7b assemble --comparison
run7b report
open "${plan%/*}/simulation/review.html"
```

A normal `run` selects the next window and `run --limit 2` selects up to
two sequentially. A skipped window accepts a direct `run --window` and
produces no submission. Fault injection also supports `busy`, `failed`,
`uncertain`, `missing-history`, `corrupt`, `count` and `order`. Use separate
simulation plans to demonstrate terminal cases. The report renders both
overlap candidates and links the original timeline, attempt receipts and
synchronized comparison. Use `--count 11` with `--length 9 --overlap 4` in
the recipe for a distinct two-window padding fixture.

References remain optional. To simulate staging a reference, include
`--reference FRAME` at planning, then explicitly approve that source
candidate with `init --approve --reference WINDOW FRAME`. Only stated
same-scene candidates are eligible. Their original identity and staged
model-input hash are retained. Generated-reference chaining is disabled.

## Execution contract and recovery

Execution records live inside `simulation/` alongside the immutable plan.
An explicit approval receipt binds execution to the plan hash. Each window
owns sequentially numbered attempt directories with independent IDs.
Receipts include the pinned model and workflow, staged sources and masks,
attempt and prompt identity, source-to-slot mapping, preflight information,
retry evidence, validation results and output hashes. Authoritative
snapshots are copied byte-for-byte and conditioning masks are generated
separately. Synthetic slots repeat the source image with an empty conditioning
mask and have no candidate or final output ownership.

The existing native `submit_once` records intent before the request. The
simulator persists submission and history separately so a connection failure
can occur after acceptance. Recovery reads the existing prompt identity and
backend history. A known prompt with missing history, or an attempted
submission without a prompt identity, stops scheduling. A pre-submission
block requires a receipt with `submission_attempted: false`. A terminal
failure requires matching prompt and attempt evidence. Explicit retry
checks the idle queue and preflight again before creating a new attempt.
Failed, corrupt and uncertain outputs do not enter the candidate inventory.
Selections use the immutable Phase 7A owner, and final publication blocks
on missing or invalid owners. Manual ownership overrides are outside this phase.

The simulation reuses source mask validation and native compositing, then
passes the selected frames to the existing Phase 3C assembler. The ledger
keeps exact rational source PTS and holds. The FFV1 Matroska master uses the
existing container time base and verification tolerance. On the 58-frame
12 FPS fixture, all 58 decoded frames verified losslessly and the maximum
mux timestamp error was 0.333 ms. The synchronized H.264 comparison had
a maximum error of 0.333 µs. Existing audio and subtitle stream policies
continue through the same assembler. The simulation requires 8-bit RGB and
an exact CFR cadence match with a known final hold.

## Phase 7B.2 Rasputin preparation

**The simulator cannot authorize live execution.** See the
[Phase 7B.2 transport runbook](phase7b2-live-transport.md) for the live
approval gates. The following commands prepare
and check the exact acceptance input in Ubuntu WSL2. Run them only after
Phase 7B.1 is reviewed and available in the local checkout. Use the existing
Wan container and Windows telemetry helper from the
[CUDA workstation runbook](../docker/comfyui-wan-cuda/README.md).

```bash
set -e
cd ~/ai-video-remake
py=.venv/bin/python
"$py" scripts/check-local-deps.py
ffmpeg -version | head -n 1
ffprobe -version | head -n 1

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
with open(sys.argv[1]) as receipt:
    plan = json.load(receipt)['plan']
assert plan['status'] == 'planned'
assert plan['timelines']['model_cadence_matches_source']
assert [w['source_range'] for w in plan['windows']] == [[0, 33], [25, 58]]
assert all(w['initial_state'] == 'planned' and not w['padding_frames'] for w in plan['windows'])
assert [f['index'] for f in plan['frames'] if f['mask_state'] == 'damaged'] == [25, 27, 30, 32]
assert plan['configuration']['components']['diffusion_models']['filename'] == 'wan2.1_vace_1.3B_fp16.safetensors'
print('Two generation windows with four damaged overlap frames and exact source cadence.')
PY
```

With the existing dedicated backend and Windows telemetry already running,
the following preflight is read-only. It uses the current CUDA storage,
thermal, paging and memory guards. It checks both queue lists and verifies
the installed model components by hash.

```bash
curl -fsS http://127.0.0.1:18188/system_stats | "$py" -m json.tool
curl -fsS http://127.0.0.1:18188/queue | "$py" -c 'import json,sys; q=json.load(sys.stdin); assert q.get("queue_running")==q.get("queue_pending")==[]; print("Queue idle")'
"$py" - <<'PY'
from pathlib import Path
from time import sleep
from app.native_video import components, cuda_preflight, storage, STOP

models = Path('/home/tad/ai-video-data/models')
print(storage([Path.cwd(), models]))
print(components(Path('config/native-video.yaml'), models)[0])
cuda = {'url': 'http://127.0.0.1:18189',
        'limits': {'min_available_bytes': 4096 * 2**20, 'max_paging_growth_bytes': 2048 * 2**20,
                   'min_free_bytes': STOP['minimum_free_bytes'], 'max_temperature_c': 83}}
baseline = cuda_preflight(cuda)
for _ in range(2):
    sleep(2)
    cuda_preflight(cuda, baseline)
print('Three passing resource samples')
PY
```

Stop for explicit Phase 7B.2 approval. After a live transport is reviewed,
run the first window and verify decoded order, repair hashes, outside-mask
preservation and resources before running the second. Run the second only
with fresh telemetry and an idle queue. Review both candidates at each
damaged overlap frame before publishing raw-composited output. The stock
sampler is Euler with simple scheduling, CFG 5 and denoise 1. Two windows imply roughly
136 seconds of backend work if each matches the 68.239-second Phase 6E
t33 run. Loading, cooling, transfers,
queue wait, local verification and assembly add time. Maintain the 83°C
default, one active job, and the existing resource limits.
