# Phase 7C.1 offline overlap and temporal diagnostics

Phase 7B.2 is technically and visually accepted. Rasputin verified both
33-frame windows and both published assemblies for the 58-frame, 12 FPS
sailboat clip. All 58 lossless master frames passed decoded pixel
verification with Ubuntu FFmpeg 6.1.1. The four damaged overlap frames
are 25, 27, 30 and 32. Both windows and the assembly preserved the
sailboat's shape, structure and motion in visual review. The reviewer
noticed minor discoloration during repaired frames and a subtle flash
that was barely noticeable without looking for it. Its cause remains
unresolved. Phase 7C.1 leaves the accepted source, masks, candidates,
selection and assemblies intact.

## What is measured

- RGB MAE is the average absolute per-channel difference in eight-bit
  code values. Lab uses OpenCV's float RGB-to-CIE-Lab conversion.
  Signed L*, a* and b* are candidate minus reference. The perceptual
  proxy is Euclidean ΔE76. Luminance and chroma magnitude remain separate.
- Inside the authoritative mask, a 3 px elliptical morphological band
  describes the inner boundary. The remaining authorized pixels form
  the core. Empty regions report null. L* Sobel edge-magnitude error
  is a structure proxy that also responds to contrast and misalignment.
- Ground-truth metrics compare the candidate to a matched undamaged
  synthetic frame. The reference-free branch records differences from
  the damaged source, including intended repair. Its signed deltas do
  not establish repair bias against unknown true pixels.
- Fixed-coordinate temporal residual compares the selected frame-to-frame
  change against the reference change at the same pixels, using the
  union of the two masks. It reports original-to-original, activation,
  deactivation, repaired-to-repaired and adjacent cross-window groups.
  Overlap inconsistency at a single frame is measured separately from
  adjacent changes in selected window. Planned scene cuts are excluded.
- Motion compensation uses existing Phase 4 temporal flow and measures
  with undamaged truth as the motion input. Bidirectional consistency,
  texture, bounds and photometric gates are inherited. Local coverage
  must reach 40% and 12 pixels to publish a compensated result. The report
  records invalid support counts and abstains in damaged regions without
  truth. Natural motion is observable as reference frame differences
  even when repair residual is zero.
- Outside-mask RGB is exact, and clean selection PNGs remain byte-identical.
  Changed inputs or provenance fail validation before publication.
  The output records hashes, metric settings, and implementation identity.

The HTML and its local PNG and optional comparison MP4 assets form one
portable directory. Copy that directory as a unit. It uses relative media
paths, no external assets, and no JavaScript or media uploads. Windows can
open the report via its default browser using the PowerShell command below.
Browser policies may inhibit playback under a WSL UNC file URL. In that
case, copy the entire diagnostics directory to a Windows-local directory,
or open the copied `comparison.mp4` in a Windows player. The original
Phase 7B.2 report is preserved.

## Run on Rasputin

Run after the reviewed Phase 7C.1 files are present in the Rasputin checkout.
This block uses the existing accepted live fixture. It requires only the
installed Python environment and local data. Each execution publishes to
a fresh diagnostics directory. The commands work with Windows executables
absent from the WSL PATH.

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
out="projects/pvrs/benchmarks/phase7c1-sailboat-live-$(date -u +%Y%m%dT%H%M%SZ)"
test -f "$plan"
test -d "$fixture/truth"
printf '%s  %s\n' "$expected" "$selection" | sha256sum --check --strict
"$py" -m app.overlap_diagnostics --live "$plan" --selection-sha256 "$expected" \
  --truth "$fixture/truth" --output "$out"
printf '%s  %s\n' "$expected" "$selection" | sha256sum --check --strict
test -f "$out/review.html"
export PHASE7C_REVIEW="$(/usr/bin/wslpath -w "$(realpath "$out/review.html")")"
export WSLENV="${WSLENV:+$WSLENV:}PHASE7C_REVIEW"
/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile \
  -Command 'Start-Process -FilePath $env:PHASE7C_REVIEW -ErrorAction Stop'
)
```

If truth PNGs are unavailable, omit the truth-directory check and
`--truth` to produce explicitly reference-free diagnostics.

## Proposed Phase 7C.2 experiments

Start by measuring the accepted live run. Compare signed repair bias and
repair activation/deactivation with the count and magnitude of actual
adjacent window changes. If the activation evidence dominates, review an
offline matched raw versus bounded color and relative-width-band comparison
over the existing candidates. If structural differences dominate, blind-review
both PNGs for the four overlaps and render offline candidate-selection variants
under new output names. Keep single-frame appearance, temporal consistency and
foreground shape as separate acceptance dimensions. Abstain from automated
correction when evidence stays ambiguous.
