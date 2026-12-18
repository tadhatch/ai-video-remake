# Phase 7D.1 extended restoration acceptance

The accepted Phase 7C.2B sailboat run verified 174 master frames.
Adaptive-luminance V6 reduced RGB MAE from 14.983135 to 11.8944275
and motion-compensated activation error from 15.8238525 to 12.73175.
It used luminance fallback on all four repaired frames. Raw remains the
default. V6 is the preferred experimental comparison for this phase.

The seeded fixture has 240 frames at exactly 12 FPS and a 20-second
duration. It animates the existing sailboat art along a continuous
periodic path, with gradual illumination and a fixed seeded texture
(42). Damage follows the boat edge using a 23 × 29 binary mask.
`fixture.json` records every frame's exact rational PTS, bounding box,
categories and hashes. Ground truth is used for scoring only.

| Scenario | Source indices, inclusive |
|---|---|
| Isolated | 10, 110, 239 |
| Short run | 65–69 |
| Sustained | 140–155 |
| First overlap run | 25–32 |
| Moving edge | All damaged frames |
| Extended clean interval | 156–238 |

The verified plan requires windows 1, 2, 3, 5, 6, 7, and 10. It skips
4, 8, and 9. The final window covers indices 225–239 with two padded
slots. The 14 damaged overlap frames are 25–32 and 150–155. Actual
adjacent repaired-owner switches occur at 28→29 and 153→154.
The historical 33-slot timing implies about 409.4 seconds of backend
work for the six full windows. The 17-slot window and overhead are
unmeasured. The plan reports approximately 212 MiB of uncompressed
model pixel payload and 42 MiB per source-resolution RGB sequence.
Those values exclude VRAM, allocator buffers, encoded video, and
retained job outputs. Keep the deployment storage and resource gates.

The report separates candidate disagreement from selected-owner changes.
It groups spatial and temporal measurements by scenario. Scenario
transition groups include pairs touching either endpoint in that
scenario, so groups can overlap. Motion metrics retain the existing
confidence policy. Review the worst regressions and the sustained and
ownership groups before accepting any variant. The fixture is video-only.
Audio and subtitle preservation are exercised by the existing assembler
regression suite. The simulator validates plumbing and receipts.

## Rasputin

Use the reviewed files in the Rasputin checkout. Follow the staged
commands in the acceptance handoff. Supplemental cooling is required
before the first and every subsequent extended GPU submission. The
83°C stop, memory, paging, disk, telemetry and idle queue protections
remain the existing ones. Submit one named window at a time and review
the first successful resource summary before continuing. A known
interrupted prompt can be resumed. A verified terminal failure needs
explicit retry approval. Ambiguous or corrupt states require review.

Deployment uses the published Git revision. Start from a clean WSL
checkout and use a fast-forward pull. After fixture initialization,
source `scripts/phase7d1-wsl.sh` in the repository root and run
`restore_7d` to rediscover the existing fixture, plan and approval
ledger. It validates the plan and prints read-only status. This also
works after reopening WSL. With multiple plan manifests, it stops for
operator review.

`run_window w000001` requires planned status, explicit named approval
and confirmation that supplemental cooling is active. The helper stops
on a failed idle-queue probe, any failed resource sample, or any result
other than verified completion for the named window. These checks
propagate failure independently of Bash errexit. After inspecting the
first window and its resource summary, invoke the remaining named
windows individually. Reopening the shell does not reset receipts.
Use the native resume path for an acknowledged interrupted prompt
and explicit retry only after reviewing terminal failure or a proven
pre-submission block. Never use a retry for ambiguous or corrupt work.

The authored simulation produced higher ownership-transition error in
both corrected modes than in raw, despite lower aggregate RGB error.
The report has direct navigation controls for the two ownership
transitions and retains stage-level and worst-frame metrics.
