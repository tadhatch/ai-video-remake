# Phase 6H.1 adaptive compositing

Phase 6G.4 is closed with Decision B at local commit `32e9e9b`.
Qwen3-VL 4B remains a supervised scene-description and prompt-assistance
option. The isolated environment, verified checkpoint, CPU evidence
infrastructure and benchmark artifacts are preserved. Autonomous
semantic repair remains gated. No VLM or diffusion worker ran in 6H.1.

## Local inventory and benchmark

The benchmark reads verified Mac still repairs for the previous landscape
and brick tests, verified Phase 3B moving and variable-rate still-model
video repairs, and the saved Phase 4A and 4C authored controls. All six
cases include source frames, masks, candidate repairs and known references.
The authored controls include the faithful and shifted sailboat regions,
intermittent masks, contrasting foreground and background, camera motion,
and explicit scene cuts. Their results are grouped separately from
generative repairs. Thin, small, irregular, disconnected and border-touching
masks also have CPU unit coverage. There is no local native GPU generation
benchmark for those masks. The local native Phase Five creative scaffold
and Phase 6D mock review do not substitute for verified Phase 6E results.

The final benchmark evaluates 82 frames across six cases, including 19
masked frames. Each of 13 methods passes exact outside-mask checks.
The 819 clean-frame outputs are byte-identical to their respective source
PNGs. The lossless videos are decoded and checked against every published
frame and presentation timestamp. Browser-compatible H.264 previews
retain the verified PTS and holds. For VFR, presentation holds use the
distance to the next frame PTS; the ledger separately preserves packet
durations. A temporary directory prevents a failed run from publishing
an incomplete benchmark. The earlier CPU trial remains under its own
directory, and the geometry-gated final run uses `phase6h1-reviewed`.

## Methods and guards

The raw and full-mask screened Poisson comparators use existing code.
Two- and six-pixel bands and a component-relative band decay smoothly
to a zero-weight core. The relative width is 60% of the component's
depth, bounded to 1.5–8 pixels. When a mask is shallow there may be
no protected core. Local Lab offsets use only authorized outside
neighbors and are fitted separately per component. Edge-aware weighting
protects strong generated gradients without interpreting them as
foreground semantics. Adaptive screened Poisson anchors the generated
content and reduces correction conductance across strong Lab gradients.
A combined color/seam variant uses gradient protection with fixed and
relative-width arms. The experiment records full floating-point weight
maps and visual weight previews. Existing application defaults and the
authoritative mask are unchanged.

Temporal arms smooth only correction fields. One works at fixed pixel
coordinates when displacement is small. The other warps the prior
correction using a confidence-gated median translation at unmasked
boundaries. It requires overlapping projected mask support, consistent
visible boundary motion, agreement in generated color and edge geometry,
and a bounded change to the correction. Both reset or abstain on known
cuts, detected cuts, empty-mask transitions and ambiguous correspondence.
Agreement in generated content is a conservative occlusion proxy, not
proof of visibility. The benchmark logs propagation and refusal reasons.

A diagnostic-choice arm uses source-to-repair Lab seam residuals and
their spread, mask depth and generated gradient strength to choose
among raw, bounded color, band, edge-aware, adaptive screening or combined.
Ground truth is used only for evaluation. The diagnostic is experimental
and cannot select a production method.

## Measured results

Boundary jump error is RGB error across the mask boundary, with lower
values better. These are per-case means over masked frames.

| Case | Raw | Full Poisson | Relative band |
|---|---:|---:|---:|
| Landscape | 28.89 | 12.12 | 17.28 |
| Brick | 25.32 | 12.71 | 15.59 |
| Phase 3B moving repair | 89.31 | 24.67 | 65.26 |
| Phase 3B VFR repair | 40.19 | 8.45 | 21.44 |
| Phase 4A authored control | 45.31 | 10.80 | 33.65 |
| Phase 4C authored motion control | 53.02 | 15.73 | 36.47 |

The relative band retained the raw RGB core exactly and improved seam
error over raw on all six cases. Full Poisson improved seam error and
masked RGB more on average across these cases. Stronger improvement in
those metrics came with changes to interior content. Evaluation-only
foreground annotations are limited to the authored fixtures, using the
known 4C rectangle and a 4A synthetic palette proxy.

- Phase 4A frame 42 foreground error went from 16.00 in raw to 42.16
  with Poisson. Relative band was 15.29. Poisson did substantially
  better on the same frame's total masked RGB error. The foreground
  and total metrics tell different stories.
- On faithful Phase 4A frames 23 and 25, raw exactly matches the target
  inside the mask. Both relative band and full Poisson add error. The
  diagnostic correctly selects raw for both.
- On the badly mismatched Phase 3B moving and VFR repairs, full Poisson
  has the stronger seam and temporal result. A conservative band cannot
  fix a wrong interior. Bounded color alone slightly worsened mean RGB
  error on brick. Combining adaptive methods improved seams over raw
  but did not outperform the relative band on these six cases.
- In the final run the motion gate rejected the shifted sailboat
  transitions around Phase 4A frame 24. On the Phase 4C motion control,
  fixed-coordinate and motion-warped stabilization updated 427 and 425
  mask pixels across their respective runs. Combined temporal score was
  24.575 without stabilization and 24.568 after motion warping. The
  small difference does not establish a meaningful temporal advantage.
  The measured methods preserve byte-exact skip transitions; the
  repair-to-skip error scores are still tracked separately.

Across the 19 repaired frames, the spatial batch took a median 18 ms
per frame, with a maximum approximately 242 ms on a 640×400 still.
This is measured CPU wall time for the variants together, excluding
metrics, preview encoding and disk publication. The report also
includes the individual variant processing times, which exclude shared
context formation, and the separate temporal batch times.

## Recommendation and remaining evaluation

Keep raw for reliable reconstructions with acceptable seams. Start
manual comparisons with the relative-width band when core fidelity has
priority. Keep existing Poisson as the stronger correction comparator
for repairs with broad color or boundary mismatch. Keep temporal
stabilization and diagnostic selection experimental until they show
substantive benefit on matched native video outputs.

A native preservation decision needs the saved Rasputin outputs.
Transfer the completed stationary Phase 6C and configuration C Phase 6D
jobs, and selected Phase 6E resolution or temporal jobs. For retried
stages use the verified successful job named by the stage receipt. For
each job preserve `job.json`, stage receipt, `workflow.json`,
`geometry.json` when present, and the paths and SHA-256 values listed
in `job.json`'s outputs. Keep the original source PNGs in `source/`,
the verified source-resolution raw composites in `generated/`, and
the authoritative masks in `authoritative-masks/`. Retain frame indices,
absolute source PTS and durations, source/model dimensions, crop and
canvas mapping, model/checkpoint identities, seed and settings from
the receipt. Transfer matched synthetic truth and foreground annotations
with their source frame indices and hashes. Conditioning masks and
model-resolution outputs can support provenance checks. They do not
authorize compositing. No checkpoints or new inference are needed for
the CPU evaluation. Phase 6F GPU reference-conditioning validation
remains outstanding.

The report is generated locally under `projects/pvrs/benchmarks/phase6h1-reviewed`.
To run the CPU benchmark again, select a fresh output path:

```bash
.venv/bin/python -m app.adaptive_benchmark --output projects/pvrs/benchmarks/phase6h1-next
open projects/pvrs/benchmarks/phase6h1-next/review.html
```
