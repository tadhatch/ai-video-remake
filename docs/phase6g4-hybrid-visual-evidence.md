# Phase 6G.4 hybrid visual evidence

Phase 6G.3 was committed separately at `4e06819` before this experiment.
Phase 6G.2 and 6G.3 benchmark receipts remain unchanged. Phase 6F GPU
quality validation is still outstanding.

## Methods and limitations

The offline benchmark reuses the 6G.3 moving sailboat, boundary,
sparse/dense motion, insufficient-evidence, and known scene-cut inputs.
Stationary and intermittent controls reuse the same synthetic renderer.
The stationary control repeats one clean view around one damaged view.
The intermittent control uses clean frames 39 and 42 around damaged
frame 40. These controls share the same scene family and are not
independent examples of real-world restoration. The lake and brick-wall
scenes serve as landscape and brick controls.

The CPU path reuses the Phase 4 bidirectionally checked Farneback flow
and dual histogram/RGB cut test. It adds a deliberately fixture-specific
warm-color centroid probe for local foreground motion, a robust upper-band
flow statistic as a camera proxy, masked Canny/Hough boundary segments,
palette contours and color IQR summaries. It projects unmasked reference
pixels with translations estimated from clean endpoints and compares
mutually visible context around the target mask. Local ORB matches are
reported as a diagnostic, with a count within three pixels of the proposed
translation. Scene membership is authoritative for exclusion; the cut
detector is evaluated separately.

The CV track requires usable clean endpoints and is vulnerable to
similarly colored distractors, large camera motion, lighting changes,
small/textureless objects and departures from linear translation.
The warm foreground proxy does not trace the complete sail or establish
occluded geometry. Boundary edge segments report visible orientation
only. Neither good correspondence nor unmasked coverage guarantees that
every missing object part was visible in the reference.

The VLM receives each image independently. Role, scene, PTS, and hashes
are stored in the application manifest. The selector receives approved
semantic observations in text only. It may abstain, and the host validates
exact evidence IDs before using a selection. The VLM cannot override
movement, camera or alignment measurements. Review decisions accept only
the clean-reference object identity and retain the remaining conflicts.

## Results

| Metric | Result |
|---|---|
| Independent response schema validity | 7/7 |
| Main visible object recognition | 7/7 on these specific images, including boat and brick sign |
| Clean moving references described as visible | 2/2 independently, versus 0/2 in Phase 6G.3 joined observation |
| Damaged sailboat views correctly flagged as partly obscured | 1/2 |
| Damaged sailboat views that described a black hull | 2/2 |
| Major local motion direction agreed with fixture expectation | 5/5 probes, including stationary and intermittent; sparse and dense share endpoints |
| Known adjacent cut detected | 1/1, with 0/16 false positives on other adjacent pairs |
| Cross-scene reference candidates excluded | 2/2 |
| Moving same-scene references passed the correspondence gate | 2/2, with 100% projected unmasked coverage and about 3.3/2.4 RGB MAE in mutually visible context |
| Unknown-region candidates qualified | 0/2 |
| Joined answers with valid syntax | 2/2 |
| Joined answers yielding usable semantic selection | 0/2. One invalid ID set; one appropriate abstention |
| Independently approved repair instructions | 0 |

The moving reference probes measured +45 px between frames 30 and 48,
with +97 px over frames 18–57 and +8 px over frames 39–42. The stationary
control measured zero. Visible upper-band flow was near zero, consistent
with the fixed camera, with only about 18–20% of that band passing the
flow reliability test. It should not be interpreted as independent camera
calibration. ORB found 7/10 and 2/4 translation-consistent ratio-test
matches for the earlier and later moving references respectively. These
are useful checks with thin support. The yellow near-mask edge overlay
shows horizontal and slanted cues without asserting exact hidden joins.

The full target and crop both generated a false black-hull description.
The crop detected partial obscuration, while the full-frame description
missed it. The single-image unknown control denied that a missing-data
patch was present. Separating clean reference analyses prevented the
previous cross-image occlusion attribution error. It did not make every
shape or position statement accurate. In particular, the clean earlier
image was described as having a rectangular hull, and both clean reference
positions were called centered.

The Phase 6G.3 VLM-only plan remained ineligible. The CV-only draft
preserves measured direction, scene and edges without assigning object
semantics. Combining accepted clean-reference identity with the CPU
measurements yielded one deterministic draft for human review. It
specifies same-scene sailboat silhouette continuity and a separate water
background while leaving hidden joins, colors and exact ripple positions
unspecified. The VLM-assisted selector named the correct object but returned
shortened IDs `F02` and `F03` instead of the supplied IDs. The host rejected
the result without guessing the mapping. For the no-evidence selection
control, it abstained when provided an empty evidence set. This tests the
selector's abstention behavior without implying independent visual
recognition of the unknown patch.

The prior reviewer-authored 6G.3 positive control is linked separately in
the report and excluded from hybrid approval counts. No candidate was
submitted to Wan VACE.

## Resources and decision

Eight cases took 0.43 seconds of CPU analysis wall time before optional
report visualization and keypoint diagnostics. Three isolated worker
batches completed nine VLM passes in 42.41 seconds of generation and
58.80 seconds of worker wall time, excluding preflight and recovery.
Peak sampled RSS was 1.91 GiB and the MLX allocator peak was 3.23 GiB.
Minimum sampled disk headroom was 37.94 GiB. Pressure stayed at level 1.
There was no swap growth. All three workers terminated and recorded
both immediate and 30-second recovery samples.

**Decision B.** Retain optional supervised scene description and prompt
assistance. Host-owned motion and alignment supplied useful constraints
on the synthetic tests. The measurement assumptions and remaining
semantic errors leave automated repair planning unproven. The
deterministic hybrid draft is suitable for review. It has no independent
repair approval. Prioritize outstanding reference-conditioning validation
and work on adaptive compositing and long-video processing alongside
any supervised use. This result does not justify an automatic model
change or another prompt-iteration round.

Regenerate the offline report using the existing application environment:

```bash
.venv/bin/python -m app.semantic_hybrid report
open projects/pvrs/benchmarks/phase6g4/review.html
```
