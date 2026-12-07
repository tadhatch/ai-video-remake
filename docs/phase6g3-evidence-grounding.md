# Phase 6G.3 evidence-grounded local benchmark

Phase 6G.2 is preserved in local commit `59e71c7`. Phase 6G.3 uses the
same pinned Qwen3-VL-4B-Instruct MLX 4-bit model and isolated runtime.
Phase 6F GPU quality validation remains outstanding.

The app owns frame IDs, source indices, exact rational timestamps, image
and source pixel hashes, crop coordinates, scene groups, mask identity,
and role. It copies the benchmark inputs into a new ignored results
directory and verifies their hashes before inference. The model sees
short image and region labels. The host resolves every accepted label
and rejects unavailable images, masks cited as imagery, duplicates, and
cross-scene inference. Mask pixels are never written back.

The worker requests a brief constrained observation pass and then a
separate missing-content pass. Placeholders and invalid evidence block
the second pass. Support classes are model assertions. A reviewer needs
to accept individual inference IDs against the images before the
deterministic instruction builder will use them. A separate constrained
VLM pass gets the same accepted evidence and produces wording for review.
Receipt hashes bind acceptance to the inspected reasoning. The host
always supplies the authoritative preservation clause and keeps
uncertainties with the candidate. These instructions never reach a
generation backend.

A network-denied worker can reuse one loaded model for a bounded batch.
Each pass constructs its own prompt, image list, grammar and stream
without carrying a conversation or a generation cache across cases.
The inherited watchdog enforces the original disk, pressure, RSS, paging
growth and time limits. Worker exit and recovery sampling occur before
the next batch. No additional models or services are needed.

## Five-way mask screen

All five arms used the same damaged source frame and region. The overlay
and coordinate-only arms emitted placeholder observations. The
coordinate-only arm also cited a region ID as an image. The binary-mask,
outline and crop arms produced meaningful scene observations, yet all
three described the dark patch as hull color. Full frame plus local crop
was selected for the larger study because it supplied the most relevant
paired views of local geometry. The screen did not establish a robust
winner against mask confusion.

The subsequent prompts explicitly require concrete visible features and
give separate slots to target and reference evidence. The larger study
is a comparison against the saved single-pass responses. It is not a
clean ablation of decomposition alone. Input representation and prompt
wording also change for several cases. Temporal and scene-cut inputs use
the same pixels as their prior counterparts.

## Measured outcomes

The matched evaluation uses seven cases. An initial boundary run
duplicated the target pixels and prompt, so its result is retained as a
repeat and excluded from the matched denominator. The boundary-focused
condition asks explicitly for intact foreground and background edges.
The five mask-screen passes, the repeat, and the separate reviewer control
are also excluded from the matched structural rate.

| Outcome | Phase 6G.2 matched single-pass | Phase 6G.3 matched staged |
|---|---:|---:|
| JSON and schema valid | 4/7 responses | 13/14 passes |
| Observation pass structurally valid | Combined with planning | 7/7 |
| Reasoning pass structurally valid | Combined with observation | 6/7 |
| Exact source-frame or evidence label binding | 0/7 complete plans | 22/22 accepted observation links |
| Reasoning passed ID, declared support and scene checks | 0/7 complete plans | 2/7 cases |
| Model-derived repair instructions approved by a reviewer | 0/7 cases | 0/7 cases |

The 92.9% structural result cleared the provisional 90% screen. It does
not establish truthful evidence attribution. For the reference arm,
the model ascribed the target's occlusion to clean reference frames
despite using the right IDs. The target and boundary arms still treated
the dark patch as part of the hull. The focused boundary prompt
elicited separate scene descriptions without a usable foreground-edge
continuation. The crop improved inspectability, but did not reliably
reduce unsupported geometry.

The staged sparse reasoning incorrectly called the boat stationary.
Dense reasoning described the occluded sail but repeated speculation
until it hit 400 tokens. The earlier single-pass motion cases correctly
identified rightward movement, so staged motion reasoning did not
improve on them. The insufficient-evidence control failed to abstain
(0/1). It guessed that the mask rectangle could be a boat, rock, or
shadow. The host rejected its unsupported reference claims. The
scene-cut control distinguished the two scenes in observation, but
both reasoning proposals cited evidence across the cut (1/1 case).
The host rejected both and no instruction carried geometry across
the cut.

No model-derived candidate could safely enter the instruction comparison.
A separate positive control used observations independently reviewed
against the displayed target, crop, and clean reference images. It kept
the failed model receipts intact. Both instruction methods retained the
two accepted inference IDs and the visible sail and water-edge details
(2/2 clauses each in this one control). The deterministic instructions
kept the uncertainty restriction explicitly. The VLM gave smoother
wording, but its own text omitted the uncertainty statement. It stays
marked for human review. No repair prompt went to Wan VACE.

## Resources and next decision

Eight offline workers ran 24 passes in 308.61 seconds of generation time,
excluding load, preflight, and recovery sampling. For the seven matched
cases, combined staged evidence and reasoning took about 205 seconds.
The prior matched single-pass generation took 275.07 seconds. Prompt and
token budgets differed, so this is an observed workload comparison.
Peak sampled process RSS was 3.47 GiB and the maximum MLX allocator peak
was 3.56 GiB. The earlier independent workers reached 3.46 GiB RSS and
3.71 GiB MLX peak. The local disk bottomed out at 37.46 GiB free, pressure
stayed at level 1, swap growth was zero and all workers terminated with
immediate and 30-second post-exit samples. Repeating the target after a
separate case in a reused worker gave byte-identical evidence and
reasoning (1/1 repeat). That is limited evidence of input isolation.

Production provider development remains gated. The next experiment
should retain host-owned identifiers and explicit abstention checks.
Test per-image visibility observations before asking for a joined
repair plan, and use a blinded review to measure whether the model
distinguishes a missing patch from a real object and attributes
geometry correctly. Keep deterministic prompt construction as the
comparison. The current scene-cut and motion results warrant retaining
the existing single-pass outputs as baselines.

Regenerate the Phase 6G.3 report from the local receipts:

```bash
.venv/phase6g1-mlx/bin/python -m app.semantic_staged report
open projects/pvrs/benchmarks/phase6g3/review.html
```
