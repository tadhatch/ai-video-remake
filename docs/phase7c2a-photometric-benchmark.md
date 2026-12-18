# Phase 7C.2A.1 offline photometric benchmark

The accepted Phase 7C.1 sailboat measurement reported a mean activation
and deactivation RGB residual of 14.983135 over eight transitions, mean
signed Lab bias of [+3.5231625, +0.0360775, -1.428985], eight usable optical
flow pairs, and zero adjacent repaired-to-repaired owner changes. That
supports investigating photometric mismatch at repair boundaries in time.
It does not establish a cause. The accepted ownership stays fixed.

| Variant | Correction |
|---|---|
| V0 | Published selection, byte-for-byte |
| V1 | Bounded L* offset |
| V2 | Bounded Lab offset |
| V3 | Phase 6H relative-width boundary blend |
| V4 | Bounded Lab offset plus relative-width boundary correction |
| V5 | Existing screened Poisson |

The fit compares inner candidate pixels with unique nearby source pixels
outside the authoritative mask. It filters edge and color outliers, uses
a robust median with minimum sample and inlier support, and reduces the
estimated offset by 25%. V1, V2 and V4 have channel caps of 5, 3 and 3 Lab
units. V3 and V5 retain their existing relative-band and Poisson bounds.
Global photometric fits abstain on disconnected repairs and unreliable
matches. Relative-width blending checks boundary support independently.
Screened Poisson uses its own context validation. The combined variant
records partial application and retains its channel caps. The report
labels clean skips, refusals, and eligible attempts that quantize back to
raw. It compares decoded master hashes against the exact metric inputs.
When all five experimental variants match raw, the benchmark reports
technically valid output and inconclusive correction effectiveness.
V1 tests fit consistency on luminance alone, with the same boundary
prefilter and luminance thresholds as V2. Nearby same-scene frames
can refine the Lab offset when hole-excluded flow context supports a
coherent local translation, the unmasked correspondence agrees, and
aligned photometry agrees with the boundary fit. Flow is used to choose
samples. Corrections never paste neighboring pixels or damaged pixels.
This limited translation check may abstain on occlusions, low texture,
nonrigid motion, or complex foreground edges.

Ground truth feeds Phase 7C.1 evaluation only. The benchmark reports
signed Lab bias, ΔE76, RGB MAE, boundary and core errors, luma-edge
differences, temporal residuals, and the worst regressions from V0.
Without truth, spatial measurements are changes relative to raw and
temporal measurements use the damaged source as a baseline. Evaluation
motion compensation requires reliable matched truth, independently of
the correction fit. The luma-edge metric can respond to contrast as
well as shape. Improvements in average error are insufficient to
establish visual quality. The report keeps corrected alternate candidates
separate and makes no ownership or production recommendation.

Each variant publishes synchronized source/repair playback
and a lossless master using the existing assembler and verifier. Master
stream policy retains eligible original audio and subtitles, and comparison
uses the existing browser-friendly stream policy. Original frame order,
timestamps and clean PNG bytes are checked. The HTML playback controls
switch between normal speed and half speed without retiming encoded media.
Copy the entire directory for offline browser playback.

## Rasputin

Run in Ubuntu WSL2. The block updates the clean checkout, reads the
accepted selection and writes a fresh benchmark directory. ComfyUI and
GPU telemetry are unnecessary.

```bash
(
set -euo pipefail
cd ~/ai-video-remake
if [ -n "$(git status --porcelain)" ]; then
  printf '%s\n' 'Working tree is dirty. Review local changes before pulling.' >&2
  exit 1
fi
git switch main
git pull --ff-only origin main
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"
py=.venv/bin/python
export COMFY_URL=http://127.0.0.1:18188
fixture=projects/pvrs/fixtures/phase7b2-sailboat-live
video=projects/pvrs/videos/phase7b2-sailboat-live
hash=87fea3fb48cb71e34088d03700e147015d80c5c1749ba438ed50ed33f3ac061c
expected=ce8bfa0223fc07f6e7bf1f6873558358b10757c90f9a86ad6ac02099cd66727f
plan="$video/long-video-plans/$hash/plan.json"
selection="${plan%/*}/live-cuda/selected-frames.json"
out="projects/pvrs/benchmarks/phase7c2a1-sailboat-live-$(date -u +%Y%m%dT%H%M%SZ)"
test -f "$plan"
test -d "$fixture/truth"
printf '%s  %s\n' "$expected" "$selection" | sha256sum --check --strict
"$py" -m app.photometric_benchmark "$plan" --live --selection-sha256 "$expected" \
  --truth "$fixture/truth" --output "$out"
printf '%s  %s\n' "$expected" "$selection" | sha256sum --check --strict
test -f "$out/review.html"
"$py" - "$out/benchmark.json" <<'PYMETRICS'
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text())
assert data["schema"] == 2
print(data["effectiveness_verdict"])
print("Variant   RGB MAE    ΔE76   Edge MAE   Activation   Deactivation")
for name, row in data["summary"].items():
    scores = row["means_vs_truth"]
    groups = row["transition_groups"]
    on = groups["original-to-repaired"]["fixed_masked_rgb_error"]["mean"]
    off = groups["repaired-to-original"]["fixed_masked_rgb_error"]["mean"]
    master = data["videos"][name]["master"]
    assert master["lossless_frames_verified"] == 58
    print(name, row["effectiveness"])
    print(f'{name:7} {scores["rgb_mae"]:9.4f} {scores["delta_e76"]:8.4f} '
          f'{scores["luma_edge_mae"]:10.4f} {on:12.4f} {off:14.4f}')
PYMETRICS
export PHASE7C_REVIEW="$(/usr/bin/wslpath -w "$(realpath "$out/review.html")")"
export WSLENV="${WSLENV:+$WSLENV:}PHASE7C_REVIEW"
/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile \
  -Command 'Start-Process -FilePath $env:PHASE7C_REVIEW -ErrorAction Stop'
)
```

If browser playback from WSL is restricted, copy the complete report
directory to a Windows-local drive and open `review.html` there.
