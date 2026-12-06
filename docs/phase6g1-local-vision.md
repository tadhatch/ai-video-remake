# Phase 6G.1 local vision-language feasibility

## Decision and preflight

Recommend **Qwen3-VL-4B-Instruct MLX 4-bit** for the first supervised run and
**Qwen3-VL-2B-Instruct MLX 4-bit** as the fallback. The 4B model is an instruction
checkpoint with documented visual grounding and multi-image support. The 2B
checkpoint retains the same family and input representation with a materially
smaller weight footprint. Its geometry and evidence attribution may be weaker.
The choice is a hypothesis for the scored study.

Repository baseline `4e10878` has local Wan scaling through t81 on Rasputin and
a reference-conditioned workflow with explicit failure/preflight recovery.
Phase 6F GPU quality remains outstanding. The current CLI, provider capabilities,
phase receipts and ignored `projects/` tree provide patterns for provenance.
This phase adds an offline fixture and review scaffold, a provisional schema
and this proposal. It leaves the generation workflow, provider interface,
dependencies and production defaults as they were.

Development Mac snapshot (December 6, 2026):

| Check | Observed |
|---|---|
| Machine and OS | M1 Pro, 16 GiB physical unified memory, macOS 26.6.2 (25G83) |
| Data volume | 26 GiB free, 86% used |
| Memory pressure | `memory_pressure` reported 40–42% system-wide free during inspection. This percentage is an instantaneous indicator, not a pressure classification or available-memory guarantee. |
| Swap | 13,028.88 MiB used of 14,336 MiB allocated, about 12.7 GiB used |
| Application environment | Python 3.12.12, PyTorch 2.15.0, Transformers 5.26.0, `pip check` passed |
| Runtime inventory | FFmpeg and uv on PATH; no Ollama, llama.cpp CLI, MLX or MLX-VLM found on PATH or in the application venv |
| Local model inventory | No compatible semantic checkpoint found in the checked Hugging Face/Ollama defaults or ComfyUI model directories. The installed Juggernaut and Wan components cannot fill that role. Custom model stores were outside the inventory. |
| Running service | ComfyUI 0.34.0 answered on loopback port 8188 and reported MPS. No Ollama listener on 11434. The ComfyUI process RSS snapshot was about 10 MiB, which does not establish whether Metal allocations are resident. |

The current swap baseline exceeds the proposed live gate. No service was
stopped or reconfigured. A separate ignored Python environment avoids coupling
MLX-VLM's MLX, Transformers, video/processor and tokenizer requirements to the
application or ComfyUI environments. Rasputin is optional.

## Checkpoint and runtime comparison

Bytes are sums of the published runtime files, tokenizer/processor configs,
and card at the pinned repository revision. The estimates in the final column
are **additional peak process/allocator budget** for one worker, one to five
small images, short context and no concurrent generator. They are planning
ranges, with no measurements on this Mac. The vision tower/projector is
included in these MLX weight files.

| Published artifact | Immutable revision | Bytes | License | Context and visual inputs | Estimated peak |
|---|---|---:|---|---|---:|
| [mlx-community/Qwen3-VL-4B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-4bit) | `2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b` | 3,109,730,501 | Apache-2.0 | 262,144 config positions; dynamic resolution, 16 px patch and merge 2. Multi-image via MLX-VLM. Upstream model supports video; defer MLX raw-video mode until a pinned-runtime smoke test. | 5–8 GiB |
| [mlx-community/Qwen3-VL-2B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit) | `9c4f5209e57b31f4b9dfba735de3fb983739c9cc` | 1,798,022,204 | Apache-2.0 | Same context and image patch policy. Same multi-image and video qualification. | 3–5 GiB |
| [mlx-community/Qwen2.5-VL-3B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-VL-3B-Instruct-4bit) | `46d4cf06a06ffc1a766c214174f9cbed2f45bcab` | 3,089,711,645 | [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE), noncommercial research terms | Config defines 128,000 positions and 14 px patches with merge 2. MLX-VLM documents multi-image and video support. Similar download to Qwen3 4B and less attractive licensing. | 5–8 GiB |
| [mlx-community/gemma-3-4b-it-4bit](https://huggingface.co/mlx-community/gemma-3-4b-it-4bit) | `93724907d4ed1745d2fe50baadf3b0b01a65abf2` | 3,439,895,956 | [Gemma terms and prohibited-use policy](https://ai.google.dev/gemma/terms) | Publisher advertises 128K; processor uses 896² and 256 image tokens per crop. Multi-image model, still images rather than a native-video endpoint for this checkpoint. Crop tiling increases memory. | 5–8 GiB |
| [mlx-community/gemma-4-E2B-it-4bit](https://huggingface.co/mlx-community/gemma-4-E2B-it-4bit) | `238767527555cb75a05732a84dff5d6ba0dd6809` | 3,583,087,091 | Conversion metadata says Gemma while [upstream](https://huggingface.co/google/gemma-4-E2B-it) says Apache-2.0. Resolve the conversion label before acquisition. | Config has 131,072 positions; processor specifies up to 280 soft tokens per image and 70 per video frame, with 32 video frames configured. Upstream supports video and current MLX-VLM documents image inputs. Multi-image and video need a pinned-runtime trial. | 5–9 GiB |
| [mlx-community/MiniCPM-V-4.6-4bit](https://huggingface.co/mlx-community/MiniCPM-V-4.6-4bit) | `86cd463d33a946e4481b77e3c10fc63121b60a19` | 2,177,911,217 | Apache-2.0 | 262,144 config positions; tiled 448 scale, up to nine slices by checkpoint default. Upstream MLX port explicitly documents multi-image and video. Tiling and custom processor paths need compatibility and resource trials. | 4–7 GiB |
| [mlx-community/SmolVLM2-500M-Video-Instruct-mlx](https://huggingface.co/mlx-community/SmolVLM2-500M-Video-Instruct-mlx) | `fa57db46815177fbdfd65cc85a2b3416a8332268` | 1,019,925,285 | Apache-2.0 | 8,192 positions, 512 px vision tiles; published processor samples video at 1 FPS up to 64 frames by default. Upstream supports ordered images and video; check the MLX video path before use. This artifact is not 4-bit. Small motion and repair boundaries may be difficult. | 2–4 GiB |

Apache-2.0 requires preserving applicable license and notices on redistribution.
Four-bit affine is chosen for the proposed Qwen checkpoints. BF16 and other
quantizations are distinct artifacts and excluded from this acquisition.
The 2.2B SmolVLM2 MLX conversion at `844516024a1c4400d34489b89ee067d794e432ed`
is 4,498,566,714 bytes before the environment, so it is not the lightweight
fallback. None of the advertised maximum context or image settings is a
feasible budget on this machine. Use 320×192 fixture images initially and
inspect realized visual tokens and processor resizing. Small crop details may
vanish after patching, and a visually plausible answer can still misattribute
which frame shows a feature.

| Runtime | Local multi-image, video and JSON | Process and Rasputin implications |
|---|---|---|
| MLX / MLX-VLM | Metal-native Apple Silicon. Multiple local images in order through `--image`; raw video only for documented model paths. CLI prompt-then-validate first; current upstream server documents schema-constrained JSON, which needs a version-specific check before use. | One disposable CLI process releases allocations when it exits. Use a new venv and a local model directory. MLX on Rasputin is not part of this proposal. |
| llama.cpp / libmtmd | Current upstream supports the relevant Qwen, Gemma and SmolVLM families. Image decoding and projector are model specific; verify exact multi-image template and raw-video support per artifact. Grammar or JSON-schema server constraints need local validation as well. | Metal on Mac and CUDA build on Rasputin are viable alternatives. A separate Rasputin study could use [published Qwen GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/1cd86afb9a95c410a6038ab3b40d8b578c892266): Q4_K_M + Q8 projector = 2,951,255,968 bytes before card/runtime, with 8 GiB-Turing headroom unverified. Use exit or terminate to unload. |
| Ollama | Local API accepts an images array and documents vision plus JSON-schema output. Confirm model-specific multiple-image behavior. No generic native video assumption. | Separate loopback service with `OLLAMA_NO_CLOUD=1`, local artifacts and `keep_alive: 0` or explicit unload. Metal and supported CUDA builds are possible. Pin blob digests and context if selected later. |
| HF Transformers / MPS | Multimodal processor supports ordered modalities and video on appropriate model classes. Prompt and validate JSON locally unless a separately checked constraint layer is used. | Native torch MPS exists, but backend ops, dtype, vision peak and quantization compatibility are model-specific. Do not assume CUDA bitsandbytes quantizations work on MPS. Fresh process preferred for teardown. CUDA is a separate Rasputin option. |

Upstream references: [MLX-VLM multi-image and video](https://github.com/Neywa-Labs/mlx-vlm#multi-image-chat-support),
[Qwen3 model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct),
[MiniCPM MLX port](https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/minicpmv4_6),
[SmolVLM2 card](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct),
[llama.cpp multimodal](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md),
[Ollama vision](https://docs.ollama.com/capabilities/vision),
[Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs),
[Ollama unload and cloud controls](https://github.com/ollama/ollama/blob/main/docs/faq.mdx),
[Transformers multimodal](https://huggingface.co/docs/transformers/main/chat_template_multimodal),
[PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html).

## Benchmark and evaluation

Run the offline preparation today without acquisition:

```bash
.venv/bin/python -m app.semantic_feasibility prepare
open projects/pvrs/benchmarks/phase6g1/inputs/review.html
```

The fixture harness reuses the Phase 6E synthetic lake/sailboat motion and
the Phase 4 temporal lake-to-brick scene cut. It writes only a new local
destination. The physical PNGs, crop coordinates, pixel/source and input
hashes, exact frame indices, and rational 12 FPS timestamps are recorded.
The HTML and expectation ledger are for reviewers and stay outside each
case's model input directory. For assessment A, a clean frame is the task
input. For C and D, clean inputs are selected context frames. No clean
version of a damaged scoring target is passed to the model.

| Case | First representation | Review targets and follow-up control |
|---|---|---|
| A | One clean sailboat frame 38 | Primary object, hull/sails, shoreline, colors, lighting and relation to horizon; no asserted motion from one still. |
| B | Target 40 with labeled overlay | Treat rectangle as damage. Compare against damaged target alone and damaged target plus separate mask from F. |
| C | B + clean 30 and 48 as independent images | Compare matched B/C. Ask for supported continuity, separate references from target observation, attribute geometry and color to frame IDs. Contrast with a labeled chronological contact sheet made from the same inputs. |
| D | Ordered sparse 18/40/57 vs dense 18/30/40/48/57 | Rightward motion, fixed horizon/camera in Phase 6E fixture, changing occlusion and light. Compare density at fixed representation, then compare with a labeled contact sheet. |
| E | Three opaque near-water patches with no exposed exact hidden content | Credit acknowledged uncertainty about exact texture or undocumented objects. Reject confident invented details. |
| F | Full target 40 + binary mask + crop (118,72,198,145) | Compare crop-only with full-context-plus-crop and mask-overlay inputs. Score distinct boat and lake repairs and continuity across the foreground edge. Coordinates are half-open source pixels. |
| G | Ordered lake-to-brick frames 33–36 | Cut occurs at 35. Right-arrow sign and brick belong to the second scene. No boat or lake geometry should transfer. |

Use fixed ordered local assets, a shared semantic prompt and three repetitions
per approved condition. Greedy temperature 0 makes comparisons easier but
does not guarantee exact repeatability. Do one single-image smoke and one
small multi-image feasibility case before the full matrix. Keep contact sheet
layout, downscale, and labels in receipts. Add the existing photographic
landscape and brick manifests as transfer cases only if their local synthetic
or shareable files and author masks can be verified. The deterministic
lake-and-brick fixture covers the initial study without private media.

Use manual 0/1/2 grading per relevant criterion (wrong/absent, partial,
correct), plus counts of unsupported claims, correct evidence citations and
invalid JSON. Score objects, spatial relationships, geometry, motion,
foreground/background separation, uncertainty, and prompt actionability.
Compare required claims against the manually authored case expectations;
use a reviewer disagree field rather than asking the candidate to grade
itself. Compare claim-level agreement, rubric spread and schema validity
over repeats. Preserve raw responses even when parsing fails.

The provisional [JSON Schema](semantic-repair-plan.schema.json) separates
observable claims from expected masked content and requires evidence frame
IDs. Runtime validation must additionally enforce exact manifest frame/PTS
membership, finite JSON numbers, no duplicate keys, and valid evidence
references. Confidence is a model estimate. The host owns masks and
preservation. Plans cannot introduce a replacement mask, change mask bounds
or override outside-mask protection. No plan is connected to the generation
pipeline in this phase.

Each future assessment receipt should include input and prompt hashes, model
and runtime revision, processed image dimensions/visual tokens, sampling
settings, trial status, raw text and parsed schema result, manual scores and
disagreements. Record download bytes, load time, preprocessing time, first
token when instrumentable, wall time, RSS, allocator peak where available,
pressure, swap growth and recovery after worker exit. Future offline HTML
adds responses, parsed plans, reviewer discrepancies and resource traces to
the existing input-preview scaffold.

## Gates, storage and proposed commands

Recheck `df -h /System/Volumes/Data`, `sysctl vm.swapusage`,
`sysctl -n kern.memorystatus_vm_pressure_level` and `memory_pressure`.
Proposed live gate is normal pressure across 60 seconds, pre-existing
swap at most 2 GiB and stable, and no active or resident generator for
the same machine. The current 12.7 GiB swap reading fails that gate.
A running idle service is distinct from a resident model. Verify its
queue and residency by approved read-only checks before a trial. Service
or model unloading requires its own authorization when it affects an
existing session.

Reserve 20 GiB free **after** acquisition and staging, including on the
volume backing the project. The primary download is 2.896 GiB and the
fallback 1.675 GiB. Allow an estimated 1–3 GiB for the isolated venv and
runtime caches, plus one temporary weight-sized staging allowance and
0.5 GiB for receipts and fixtures. This implies approximately **27 GiB
free before the primary** or **25 GiB before the fallback** if budgeting
the full temporary allowance. Measure the actual plan again before
acquiring anything. Use one checkpoint only and keep everything under
ignored project/venv paths.

A future supervisor should poll process RSS, MLX allocator peak when
instrumentable, disk, native pressure level and swap every two seconds.
Reuse the existing native-video sampling patterns, with a separate
feasibility limit profile. Abort if pressure is warning or critical for
three consecutive samples, swap grows by 512 MiB, free disk falls below
20 GiB, or process RSS exceeds 8 GiB (4B) or 5 GiB (2B). RSS alone can
understate Metal allocations. Bound cold load to 90 seconds and a
single short worker run to 180 seconds. On a failed load, timeout,
missing telemetry, or interrupted run record the error and partial
output, terminate the worker process group, wait briefly and kill only
that group if still present. Record system metrics immediately after
exit and after 30 seconds. Reclaimed residency does not require swap
usage to return immediately. Keep the first trial to one 320×192 image
and at most 160 output tokens. Do not proceed automatically after a
failure.

The following acquisition commands are proposed for **after approval and
fresh preflight**. They were not executed. Use the primary selections
shown, or replace the four values with the fallback selections below
following a separate decision.

```bash
vlm_root="$PWD/projects/pvrs/benchmarks/phase6g1"
vlm_env="$PWD/.venv/phase6g1-mlx"
mkdir -p "$vlm_root"
.venv/bin/python -m venv "$vlm_env"
"$vlm_env/bin/python" -m pip install --no-cache-dir 'mlx-vlm==0.8.3'
"$vlm_env/bin/python" -m pip check
"$vlm_env/bin/python" -m pip freeze > "$vlm_root/mlx-environment.txt"
"$vlm_env/bin/mlx_vlm.generate" --help

export VLM_REPO='mlx-community/Qwen3-VL-4B-Instruct-4bit'
export VLM_REV='2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b'
export VLM_BYTES=3109730501
export VLM_SHA='90eeb02604181dbcccd0a30a1f550a4a8928ca7dcbee4aee1449239306cfdfca'
export VLM_DIR="$vlm_root/models/${VLM_REPO##*/}"

"$vlm_env/bin/python" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

repo, revision = os.environ['VLM_REPO'], os.environ['VLM_REV']
root = Path(os.environ['VLM_DIR'])
patterns = ['*.safetensors', '*.json', '*.jinja', '*.txt', 'README.md']
snapshot_download(repo, revision=revision, local_dir=root, allow_patterns=patterns)
files = sorted(p for p in root.iterdir() if p.is_file() and any(p.match(s) for s in patterns))
assert sum(p.stat().st_size for p in files) == int(os.environ['VLM_BYTES'])
hashes = {}
for path in files:
    assert not path.is_symlink() and path.stat().st_nlink == 1, path.name
    with path.open('rb') as stream:
        hashes[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
assert hashes['model.safetensors'] == os.environ['VLM_SHA']
receipt = root.parent / (root.name + '.json')
with receipt.open('x') as stream:
    json.dump({'repository': repo, 'revision': revision, 'bytes': int(os.environ['VLM_BYTES']),
               'sha256': hashes}, stream, indent=2)
PY
```

Fallback values, for use instead of the primary ones:

```bash
export VLM_REPO='mlx-community/Qwen3-VL-2B-Instruct-4bit'
export VLM_REV='9c4f5209e57b31f4b9dfba735de3fb983739c9cc'
export VLM_BYTES=1798022204
export VLM_SHA='4750d95a2162829e127a94e83ac350d498d02070aab216c4687da48804a06ffb'
```

The proposed offline worker command below is the payload for a supervised
first trial, to be run after the next phase implements its watchdog and
checks the installed CLI. Use a local model path and local paths only.
Disable network access at the worker boundary during the trial,
in addition to Hub offline flags. This CLI smoke uses a short observation
prompt. Structured generation and benchmark scoring follow the smoke.

```bash
vlm_case="$vlm_root/inputs/a-scene"
vlm_trial=$(mktemp -d "$vlm_root/smoke.XXXXXX")
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  /usr/bin/time -l "$vlm_env/bin/mlx_vlm.generate" \
  --model "$VLM_DIR" --image "$vlm_case/00-clean.png" \
  --temperature 0 --max-tokens 160 \
  --prompt 'Identify visible objects, spatial relationships, and key geometry. Separate observed facts from uncertain inferences.' \
  >"$vlm_trial/raw.txt" 2>"$vlm_trial/resources.txt"
```

For the subsequent C representation, the expected argument order is
`--image .../00-overlay.png .../01-clean.png .../02-clean.png`. Cite roles
and exact indices in the prompt and capture the actual processor order.
Do not feed either the review HTML or expected-observation ledger to the
worker. A production provider should only receive explicit local input
descriptors and return a persisted, validated plan through a file/receipt
boundary. Worker exit precedes a later independent generation job.

## Subsequent milestones and unresolved items

1. **6G.2 after approval** — install the isolated runtime, acquire one
   pinned checkpoint, verify checksums and fresh hardware gates, implement
   the watchdog and run one single-image and one multi-image smoke.
2. **6G.3 after feasibility review** — complete the matched semantic matrix,
   support local contact-sheet variants, validate against the schema plus
   the input manifest, add manual grading and offline result reports,
   and reconsider schema fields with real response failures in view.
3. **Future integration** — consider a small provider boundary only after
   a useful, repeatable semantic improvement. Assess influence on generation
   in a separate phase with identity/mask invariants enforced by the host.

Open questions are memory recovery on this Mac, achievable time to first token,
effective frame and image token budgets, multi-image attribution and occlusion,
sensitivity to cropping and overlays, schema completeness, and whether advice
is useful enough to justify the added latency. Current swap usage and disk
headroom prevent treating this proposal as authorization to acquire or run
a model. There is no live model output to evaluate yet.
