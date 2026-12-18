# Phase 7C.2B offline correction

Phase 7C.2A.1 was accepted after the Rasputin sailboat run. V4 reduced
masked RGB MAE from 14.9831 to 12.3081 and improved ΔE76 and luma-edge
MAE. Playback showed less apparent flashing, with residual visible
repair on close inspection.

Use `app.long_video_run PLAN correct` after publishing an accepted
selection. Modes are `raw` (default), `luminance` (V1), `boundary`
(V3), `adaptive` (V4), `adaptive-luminance` (experimental), and
`poisson` (V5). The existing `assemble` command continues to assemble
the published selection.

V4's boundary-only arm uses the same clipped nearest-boundary residual
and relative taper as V3, then applies the V4 channel caps of 5 L*,
3 a*, and 3 b*. Its receipt marks photometric eligibility false and
boundary eligibility true. The different pixels result from the extra
caps. The experimental mode uses the V4 path when a Lab fit qualifies.
Otherwise it uses an independently qualified luminance-only offset
and evaluates the boundary arm separately. A frame uses at most one
photometric fit. There is no change to the fit thresholds.

Each mode has a versioned directory keyed by plan, selection digest,
algorithm version and effective parameters. Evaluation truth has a
separate subdirectory key. The raw input and corrected PNGs, per-frame
fit and decision receipts, spatial and temporal metrics, synchronized
previews, and verified lossless masters live together. Each preview
pairs damaged source and restoration at the original frame times.
The review page starts the raw and corrected previews together at
normal or half speed. Browser decoding may introduce small timing
differences between separate players. For portable playback, copy
the whole directory.

The pipeline builds in a temporary sibling and publishes after
verification. An interrupted unpublished build can be rerun. An exact
replay verifies the input and output hashes and reuses the published
result. A corrupt existing artifact requires review or a new output
root. Commands operate on verified saved frames without a backend.
The source timeline and existing master/comparison stream policies
apply. Ground truth enters evaluation only. Without truth, spatial
changes are measured against raw, and temporal residuals use the
damaged-source baseline. Motion-compensated evaluation needs matched
truth and adequate flow confidence.

## Rasputin acceptance

Run after the reviewed Phase 7C.2B files are present in the WSL checkout.
The block reads the accepted 58-frame Phase 7B.2 selection and writes a
new benchmark directory. It checks the original selection before and
after the run.

```bash
(
set -euo pipefail
cd ~/ai-video-remake
py=.venv/bin/python
export COMFY_URL=http://127.0.0.1:18188
fixture=projects/pvrs/fixtures/phase7b2-sailboat-live
video=projects/pvrs/videos/phase7b2-sailboat-live
hash=87fea3fb48cb71e34088d03700e147015d80c5c1749ba438ed50ed33f3ac061c
expected=ce8bfa0223fc07f6e7bf1f6873558358b10757c90f9a86ad6ac02099cd66727f
plan="$video/long-video-plans/$hash/plan.json"
selection="${plan%/*}/live-cuda/selected-frames.json"
out=$(mktemp -d "projects/pvrs/benchmarks/phase7c2b-sailboat-live.XXXXXX")
test -x "$py"
test -f "$plan"
test -d "$fixture/truth"
printf '%s  %s\n' "$expected" "$selection" | sha256sum --check --strict

for mode in raw adaptive adaptive-luminance; do
  "$py" -m app.long_video_run --live "$plan" correct --mode "$mode" \
    --selection-sha256 "$expected" --truth "$fixture/truth" --output "$out" |
    tee "$out/$mode.json"
done

printf '%s  %s\n' "$expected" "$selection" | sha256sum --check --strict
"$py" - "$out" <<'PYMETRICS'
from pathlib import Path
import json
import sys

out = Path(sys.argv[1])
for mode, variant in [('raw', 'V0'), ('adaptive', 'V4'), ('adaptive-luminance', 'V6')]:
    receipt = json.loads((out / f'{mode}.json').read_text())
    data = json.loads(Path(receipt['metrics']).read_text())
    stats = data['summary'][variant]
    master = data['videos'][variant]['master']
    assert master['lossless_frames_verified'] == len(master['decoded_rgb_sha256']) == 58
    assert stats['effectiveness']['changed_pixels_outside'] == 0
    print(mode, stats['means_vs_truth'])
    print('Effectiveness', stats['effectiveness'])
    print('Temporal regressions', stats['worst_temporal_regressions_vs_raw'])
    print('Decoded master frames', master['lossless_frames_verified'])
    print('Report', receipt['report'])
    print('Correction receipt', receipt['receipt'])
PYMETRICS

reviews=()
for mode in raw adaptive adaptive-luminance; do
  report=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["report"])' "$out/$mode.json")
  test -f "$report"
  reviews+=("$(/usr/bin/wslpath -w "$(realpath "$report")")")
done
export PHASE7C_FOLDER="$(/usr/bin/wslpath -w "$(realpath "$out")")"
export PHASE7C_REPORTS="$(printf '%s\n' "${reviews[@]}")"
export WSLENV="${WSLENV:+$WSLENV:}PHASE7C_FOLDER:PHASE7C_REPORTS"
/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile \
  -Command '$ErrorActionPreference="Stop"; $env:PHASE7C_REPORTS -split "\n" | ForEach-Object { Start-Process -FilePath $_ }; Start-Process -FilePath $env:PHASE7C_FOLDER'
)
```
