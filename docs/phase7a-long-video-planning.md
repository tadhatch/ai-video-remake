# Phase 7A long-video planning

Phase 6H.1 closed at `b1d9819`. Raw generation remains preferred for faithful
repairs. Try the relative-width boundary band first when seams need correction
and the generated core should stay intact. Full-mask Poisson remains optional.
Temporal stabilization and automatic compositing selection remain experimental.
Production defaults are unchanged. Phase 6F reference conditioning and Phase 6I
combined native quality evaluation are pending on Rasputin.

## Create and inspect an offline plan

Use an existing project video inventory from `video-init`. For new media, run
`video-extract` or `video-analyze` using the existing commands. Supply an
authoritative mask for every frame with `video-analyze --all --masks PATH`,
including an explicit all-black PNG for a clean frame. The planner reads the
video inventory and snapshots directly and never invokes a mask provider.
Missing, stale, malformed, or unapproved masks block affected windows and
produce per-frame diagnostics. Missing or changed source media, duplicate or
nonmonotonic PTS, or variable coded dimensions fail at planning time.

Run the following from the repository root on the Mac using the saved
non-sensitive VFR fixture:

```bash
phase7a() { .venv/bin/python -m app.long_video_cli "$@"; }
prompt='Restore the damaged region while preserving scene geometry and motion.'
phase7a plan pvrs phase3b-vfr --profile pc-video --prompt "$prompt" \
  --length 33 --overlap 8 --strategy fixed --dry-run
plan=$(phase7a plan pvrs phase3b-vfr --profile pc-video --prompt "$prompt" \
  --length 33 --overlap 8 --strategy fixed |
  .venv/bin/python -c 'import json, sys; print(json.load(sys.stdin)["path"])')
phase7a validate "$plan"
phase7a windows "$plan"
phase7a owner "$plan" 1
phase7a estimate "$plan"
phase7a report "$plan"
open "${plan%/*}/review.html"
```

Use `--strategy damage-aware` for the comparison. A plan can use `--stride`
instead of `--overlap`. When given together, both must agree with
`stride = length - overlap`. Window lengths 33, 65 and 81 and overlaps
4, 8, 16 and 24 are supported where compatible. The Wan planning limit is 81
slots with a minimum of five slots and a 4n+1 frame count. A partial or
very short scene uses the smallest valid slot count. Repeated edge pixels
provide synthetic padding with an empty conditioning mask. Padding is
inspectable and has no expected final output. Window ranges are half-open.

Use `--cut FRAME` to confirm a boundary before the given source frame,
`--ignore-cut FRAME` to override a heuristic boundary, or
`--explicit-scenes-only` to rely on reviewed boundaries. The default uses
Phase 4 joint RGB histogram and spatial change thresholds on reduced
source images. Two votes fence windows at the cut. One vote flags an
ambiguous transition. Confidence labels describe the evidence, not a
calibrated probability. Flashes, camera moves, and visible damage can
produce false detections. Gradual or subtle cuts can be missed.

## Manifest and ownership

The versioned planning JSON lives under the existing video inventory at
`long-video-plans/<plan-hash>/plan.json`. It carries the source file SHA-256,
ordered inventory identity, extracted frame and mask hashes, approval
provenance, intended machine and inference provider, pinned model components,
stock graph template identity, generation settings, and creation time.
The canonical hash excludes the creation time. Repeating a plan preserves the
existing receipt. Input or configuration changes produce a different plan
identity. `validate` rescans the source and masks and reconstructs the exact
assignments from the retained configuration. It checks current component,
workflow, and profile identity. A blocked diagnostic plan can be valid as a
record while still containing frames ineligible for execution.

The document stores four timelines. Source and final output use the original
absolute PTS and exact rational holds. Source packet durations are recorded
separately from inter-frame presentation holds. The last hold uses the
recorded final packet duration when it is positive and remains unresolved
otherwise. The processing timeline is a per-window constant-FPS slot grid.
The expected generated timeline represents ordered model slots on that same
local grid. A mapping records which real source index each model slot
represents and where synthetic slots begin. If the grid differs from the
source timeline, the plan records the difference and requires temporal
mapping review before generation. No source frames are dropped, interpolated,
duplicated in final output, or retimed. Audio and subtitle stream metadata
remain available for future assembly. Stream copying and synchronization
must be checked by the executor against the existing assembly contracts.

Clean frames always belong to the original extracted PNG, including when
they provide temporal context. A damaged frame retains all eligible repair
candidates but has exactly one provisional owner. Fixed-grid overlap follows
the configured stride. Damage-aware windows maximize newly covered damage
before shifting for context, so they can use gaps or overlaps of different
lengths. The report shows actual overlaps. The midpoint policy favors the
nearest real window center, splitting equal-length overlap at its midpoint.
The interior policy favors distance from either real-frame boundary,
discounting repeat-edge padding. Earlier windows win ties. Confidence,
motion reconciliation and weighted blending require generated evidence and
remain separate from spatial authority. Averaging misaligned geometry risks
ghosting or doubled edges. Future output must use the existing authoritative
mask compositing contract, independent of how overlap ownership is resolved.

`--reference FRAME` marks an explicit source candidate. The shortlist stays
within the same scene, records source hashes and orders reviewed requests
first, then prefers lower authoritative damage and shorter temporal distance.
Target visibility and correspondence remain unverified. Phase 6G.4 cues can
inform supervised review when available. Candidates are advisory and do not
activate conditioning. Generated-reference chaining would require explicit
approval, verified artifact hashes, complete parent attempt and model
provenance, visibility and geometry review, and a bounded chain with the
ability to invalidate descendants on failure. Planning creates no such
dependencies. Generation windows are independent and final assembly depends
on each repair-owning window.

## Acceptance results and estimates

At 33 nominal slots and eight configured overlap frames, the deterministic
72-frame synthetic matrix produced these results:

| Damage pattern | Fixed GPU windows / slots | Damage-aware GPU windows / slots |
|---|---:|---:|
| Sparse at 10, 34, 39, 69, 70 | 3 / 91 | 2 / 66 |
| Continuous | 3 / 91 | 3 / 99 |
| Every other frame | 3 / 91 | 3 / 99 |
| Entirely clean | 0 / 0 | 0 / 0 |

With continuous or intermittent damage the fixed grid provides more regular
context and less processing in this example. The sparse plan has only two
overlapping frames and needs visual review before use. The six-frame
Phase 3B VFR fixture uses one nine-slot window with three synthetic frames
under both strategies. Its original timestamps and source streams remain in
the plan, with a cadence warning. CPU tests also exercise partial windows,
short scenes, cuts in an overlap, nonzero start PTS, missing or invalid
masks, clean PNG ownership, plan reuse and staleness, and no backend requests.

Temporary storage is estimated as uncompressed source, mask and generated
model-resolution pixel payloads per generation slot. The final source-size
pixel payload provides an uncompressed storage proxy. The plan lists actual
source PNG and container bytes separately. Encoded size depends on codec and
content, and attempt retention can raise disk usage. Neither proxy accounts
for allocator memory or peak disk occupancy. Historical 512×288 Phase 6E
t33 and t81 backend measurements on the RTX 2070 SUPER were 68.239 and
234.012 seconds at 12 FPS and 20 steps. Only matching measured lengths
contribute to the backend estimate. Startup, repeated job setup, caching,
content, hardware and cooling differences remain unmodeled. t65 hit the
83°C guard, and the successful t65 and t81 runs used supplemental physical
cooling. Resource guards are unchanged.

## Proposed Phase 7B execution gate

1. Start with an approved synthetic two-window CFR plan on Rasputin at the
   validated cadence and model configuration. Review masks, cuts, overlap
   ownership, storage and temperature before submission.
2. Use the existing native adapter and persistent job records. Store
   per-window receipts outside the immutable plan. Retain submission intent,
   prompt ID, exact input and output hashes, and telemetry. On interruption
   reconcile with the backend before continuing or explicitly retrying.
   Keep uncertain jobs blocked while preserving all previous attempts.
3. Validate each result's decoded order, geometry, timeline mapping, and
   mask before assembling. Preserve byte-identical clean PNGs and exact
   outside-mask pixels. Reject padding and missing or duplicate output
   owners. Compare the provisional owner and alternate candidates at window
   boundaries in an offline review.
4. Keep VFR and rate-mismatched execution gated until an explicit resampling
   policy is chosen and verified against source PTS, final hold, audio and
   subtitles. Keep generated references and overlap blending separately gated.
