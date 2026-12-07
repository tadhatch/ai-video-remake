# Phase 6G.2 local VLM trial

Phase 6G.1 is committed at `2f3813c80ace4e39c701cc2694e9be5608e84ff6`.
The follow-on trial uses the Qwen3-VL-4B-Instruct 4-bit revision
`2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b` in the ignored project model
directory. All 15 files were verified against the pinned repository's sizes
and Git blob or published LFS checksums. Total download was 3,109,730,501
bytes. The isolated environment uses MLX-VLM 0.8.3, MLX 0.32.5 and Python
3.12.12. A resolved package inventory and per-file SHA-256 receipt are in
the local benchmark directory.

The four pre-acquisition samples over 60 seconds showed approximately 42.45
GiB free, pressure level 1, zero allocated and used swap, and zero swapins or
swapouts. ComfyUI was absent from the process and listener checks. macOS
reported 90% system-wide free memory, with 1,051–1,079 pages occupied by the
compressor in the first and last recorded samples. This was measured after the
reboot. The smoke preflight passed at approximately 38.55 GiB free, with level
1 pressure and zero swap.

## Single-frame smoke

With one 320×192 image and greedy decoding capped at 160 output tokens,
the first smoke correctly identified the brown hull, light and orange
triangular sails, water, and background hills. It relied on a generic
center-position description and overstated the contrast of water ripples.
The response ended at its output budget after a useful initial description.

| Measurement | Observed |
|---|---:|
| Model load | 1.43 s |
| First token from generation call, including image preprocessing | 4.66 s |
| Generation including prefill | 12.29 s |
| Worker wall time including setup and watchdog sampling | 20.23 s |
| Peak sampled process RSS | 1.00 GiB |
| MLX-reported allocator peak | 3.16 GiB |
| Pressure levels | 1 throughout |
| Swap growth | 0 bytes |

After worker exit, macOS free pages rose from 3,845 in the last in-process
sample to 237,293 immediately and 267,820 after 30 seconds. Swap remained
zero. Free-page counts are system-wide and affected by file caching and
other processes. Process RSS and MLX allocator peak are separate metrics.
Standalone preprocessing timing was not instrumented.

## Local commands and receipts

The benchmark can be reviewed using the isolated environment because
JSON Schema validation is an optional benchmark dependency:

```bash
.venv/phase6g1-mlx/bin/python -m app.semantic_trial report
open projects/pvrs/benchmarks/phase6g1/live-review.html
```

The report links machine-readable outputs and resource traces. Each trial
keeps the ordered input manifest, image hashes, prompt, settings, partial
or complete output, worker timings, system samples and recovery readings
in its own ignored directory. The worker has no network access and exits
before another trial runs. The watchdog enforces the Phase 6G.1 limits,
and a failed worker breaks the approved sequence.

## Semantic findings

- **Scene and damage.** Single inputs reliably produced broad boat/water/sky
  descriptions. The damaged crops and overlay elicited descriptions of a
  black or purple hull and left the actual masked-region plan empty.
- **References.** One earlier clean reference exposed the model to the correct
  orange and white sails, but it reasoned about the visual sequence in the
  wrong direction and generated no geometry continuation. Two references
  elicited populated repair sections, yet the model treated the color overlay
  as part of the boat, asserted a stationary position and truncated at 768
  tokens. Repeating that condition gave byte-identical output. Repeating the
  mask-only prompt in the matched B arm also gave byte-identical output.
- **Temporal.** Both image densities identified rightward movement. The sparse
  response also asserted that the boat was consistently centered. The dense run
  identified static background and both sail colors but truncated before
  producing prompts. Neither reliably bound its reasoning to source frame IDs.
- **Scene cut.** The model correctly kept the lake and sailboat separate from
  the brick and sign, with correct times and local order. It used local image
  ordinals rather than absolute source frame IDs.
- **Structured decoding.** Constraining the two-reference arm completed the
  schema document in 593 tokens. The unconstrained comparison truncated at
  768. The structured answer still failed manifest validation and suggested
  a purple sail and other unsupported changes. Output constraints improved
  serialization only in this comparison.
- **Prompt usefulness.** Some responses add rightward motion or reference
  colors. Candidate prompts either omit local geometry, ban original scene
  content such as motion or ripples, or propagate synthetic damage into the
  target description. The existing Phase 6E generic prompt remains a safer
  preservation baseline. This comparison did not run image/video generation.

The next experiment should use the same 4B checkpoint with an explicit target mask
label or localized view, short evidence fields with unambiguous per-image
identifiers, and separate prompts for evidence extraction and subsequent
repair instructions. Keep the host's manifest checks and compare against
these raw baselines. Gate any production integration on both validated
provenance and blind manual geometry review. No second checkpoint is needed
for that experiment.

The insufficient-evidence comparison separated recognition from reasoning.
Without an explicit occlusion label, the model called the missing-data
rectangle a scene object and stated no uncertainty. With the same pixels
and an explicit label, it correctly acknowledged that the hidden content
could not be inferred. Its positive prompt still included the dark
rectangle, so the uncertainty statement did not make the prompt usable.

## Aggregate results

All 15 workers completed, including the smoke test, matched reference
arms, sparse/dense motion arms, reliability controls, repeat and
constrained trial. Nine of 14 structured responses passed JSON syntax
and schema checks. None of the 14 passed full source-frame and timestamp
validation. The five other responses were truncated at the token limit.

| Across the 15 workers | Observed |
|---|---:|
| Model load | 0.78–1.43 s |
| Time to first token including image preprocessing | 4.66–8.67 s |
| Generation including prefill | 12.29–47.37 s |
| Worker wall time | 20.23–50.67 s |
| Maximum sampled process RSS | 3.46 GiB |
| Maximum MLX allocator peak | 3.71 GiB |
| Lowest sampled disk headroom | 38.51 GiB |
| Swap growth and pressure | 0 bytes; level 1 |

The 4B checkpoint passed operational feasibility on this machine. The
output is suitable for supervised scene description and coarse motion
review. It failed the evidence and geometry requirements for automatic
prompt rewriting or repair. Phase 6F GPU quality validation remains
outstanding.

Each worker was joined after execution. All 15 recovery receipts contain
an immediate and a 30-second sample with zero swap. At the end of the
final trial, free pages were 238,171 and the compressor still occupied
50,865 pages after 30 seconds. Pressure remained normal. This records
process termination and memory headroom recovery without assuming that
macOS immediately drops accumulated cache or compressed pages.
