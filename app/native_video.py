"""Opt-in local Wan VACE clip inference, independent of still-image repair."""
import json
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from fractions import Fraction
from html import escape
from pathlib import Path

import httpx
import yaml
from PIL import Image

from .comfy import BackendExecutionError, execution_seconds
from .comfy_video import (ComfyVideo, REFERENCE_REVISION, graph, node_times, observe,
                          validate_graph, verify_reference_outputs)
from .cuda_video import collect, limit_reason, loopback, thermal_threshold
from . import native_reference, native_restore
from .resource_summary import publish_summary
from .video_manifest import atomic_bytes
from .assembly_media import rotation
from .video_media import check_stamp, digest, frame_inventory, probe_video

STOP = {'critical_samples': 3, 'sample_seconds': 2, 'swap_growth_bytes': 2**31, 'minimum_free_bytes': 5*2**30}


def write(path, value):
    atomic_bytes(path, json.dumps(value, indent=2, allow_nan=False).encode())


def storage(paths, minimum=25*2**30):
    snapshot = {str(path): shutil.disk_usage(path).free for path in paths}
    if min(snapshot.values()) < minimum:
        raise ValueError('Native-video storage gate failed')
    return snapshot


def components(config, models=None):
    profile = yaml.safe_load(config.read_text())
    result = {}
    for name, (size, sha) in profile['components'].items():
        path = Path(name)
        if models is not None and (not (models/path).is_file() or (models/path).stat().st_size != size
                                   or digest(models/path) != sha):
            raise ValueError(f'Missing or invalid checkpoint {name}')
        result[path.parent.name] = {'filename': path.name, 'bytes': size, 'sha256': sha,
            'source': f"https://huggingface.co/{profile['repository']}/resolve/{profile['revision']}/split_files/{name}",
            'revision': profile['revision']}
    if set(result) != {'diffusion_models', 'text_encoders', 'vae'}:
        raise ValueError('Wan requires exactly three model components')
    return profile['model'], result


def select_frames(inventory, start, length, base, fps):
    if start < 0 or length < 5 or length % 4 != 1 or fps <= 0:
        raise ValueError('Select a nonnegative start, positive FPS, and 4n+1 frames (at least 5)')
    selected = list(inventory)[start:start+length]
    if len(selected) != length or any(a[1] >= b[1] for a, b in zip(selected, selected[1:])):
        raise ValueError('Clip is incomplete or source timestamps are out of order')
    return [{'index': row[0], 'source_pts': str(row[1]*base), 'pts_origin': row[2],
             'model_pts': str(i/fps), 'source_dimensions': row[4]} for i, row in enumerate(selected)]


def command(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def swap_bytes(value):
    used = re.search(r'used\s*=\s*([\d.]+)([KMG])', value)
    return int(float(used[1])*1024**('KMG'.index(used[2])+1)) if used else None


def sample_resource(pid, path):
    def read(*args):
        try:
            return command(*args).strip()
        except (OSError, subprocess.CalledProcessError):
            return ''

    rss = read('ps', '-o', 'rss=', '-p', str(pid))
    pressure = read('sysctl', '-n', 'kern.memorystatus_vm_pressure_level')
    return {'epoch': time.time(), 'rss_bytes': int(rss)*1024 if rss.isdigit() else None,
            'pressure_level': int(pressure) if pressure.isdigit() else None,
            'swap_used_bytes': swap_bytes(read('sysctl', 'vm.swapusage')),
            'disk_free_bytes': shutil.disk_usage(path).free}


def validate_frames(paths, dimensions, length):
    if len(paths) != length:
        raise ValueError(f'Expected {length} decoded frames, got {len(paths)}')
    fingerprints = []
    for path in paths:
        with Image.open(path) as image:
            image.load()
            if image.format != 'PNG' or image.size != dimensions or image.n_frames != 1:
                raise ValueError('Unexpected decoded frame format or dimensions')
        fingerprints.append(digest(path))
    return fingerprints


def video(directory, output, fps):
    command('ffmpeg', '-nostdin', '-v', 'error', '-y', '-framerate', str(fps),
            '-i', str(directory/'%03d.png'), '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(output))


def report(job, length):
    panels = ''.join(f'<tr><td>{i}</td><td><img src="source/{i:03d}.png"></td>'
                     f'<td><img src="generated/{i:03d}.png"></td></tr>' for i in range(length))
    links = ''
    for filename, label in [('resources.json', 'Resource samples'), ('resource-summary.json', 'Resource summary'),
                            ('restored-lossless.mp4', 'Lossless restoration')]:
        if (job/filename).exists():
            links += f' · <a href="{filename}">{label}</a>'
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Wan VACE smoke test</title>
<style>body{{font:16px system-ui;max-width:900px;margin:2em auto}}video{{width:45%}}img{{width:256px}}</style>
<h1>Wan VACE smoke test</h1><h2>Source and generated</h2>
<video id="a" controls src="source.mp4"></video> <video id="b" controls muted src="generated.mp4"></video>
<p><a href="comparison.mp4">Side-by-side video</a> · <a href="job.json">Settings and provenance</a>
{links}</p>
<table>{panels}</table>
<script>
for(const [a,b] of [[document.querySelector('#a'),document.querySelector('#b')],
                    [document.querySelector('#b'),document.querySelector('#a')]]) {{
  a.onplay=()=>{{ if(b.paused && b.readyState) {{ b.currentTime=a.currentTime; b.play().catch(()=>{{}}); }} }};
  a.onpause=()=>{{ if(!b.paused) b.pause(); }};
  a.onseeked=()=>{{ if(b.readyState && Math.abs(a.currentTime-b.currentTime)>0.01) b.currentTime=a.currentTime; }};
}}
</script></html>"""
    atomic_bytes(job/'report.html', html.encode())


def failed_report(job, error):
    html = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Wan VACE smoke test</title>'
            '<h1>Wan VACE smoke test</h1><p>'+escape(error)+'</p>'
            '<video controls src="source.mp4"></video><p><a href="job.json">Settings and provenance</a> · '
            '<a href="resources.json">Resource usage</a></p></html>')
    atomic_bytes(job/'report.html', html.encode())


def watch(client, prompt_id, timeout, pid, job, samples, cuda=None):
    stop = time.monotonic()+timeout
    critical = 0
    while time.monotonic() < stop:
        try:
            row = collect(cuda['url']) if cuda else sample_resource(pid, job)
        except (ValueError, httpx.HTTPError) as error:
            row = {'epoch': time.time(), 'telemetry_error': str(error)}
        samples.append(row)
        resources = job/'resources.json'
        write(resources, {'thresholds': cuda['limits'] if cuda else STOP, 'samples': samples})
        publish_summary(resources)
        if cuda:
            reason = limit_reason(row, samples[0], cuda['limits'])
        else:
            first, current = samples[0]['swap_used_bytes'], row['swap_used_bytes']
            critical = critical+1 if (row['pressure_level'] or 0) >= 4 else 0
            exceeded = (critical >= STOP['critical_samples'] or row['disk_free_bytes'] < STOP['minimum_free_bytes']
                        or (first is not None and current is not None and current-first >= STOP['swap_growth_bytes']))
            reason = 'Resource stopping threshold exceeded' if exceeded else None
        if reason:
            client.cancel_if_running(prompt_id)
            raise BackendExecutionError(reason)
        result = client.completed(prompt_id)
        if result is not None:
            return result
        time.sleep(STOP['sample_seconds'])
    raise TimeoutError(f'Prompt {prompt_id} may still be active')


def submit_once(client, workflow, state, persist, client_id=None, previous_prompt_ids=()):
    state.update(status='submitting', submission_attempted=True)
    persist()
    try:
        prompt_id = client.submit(workflow, client_id=client_id) if client_id else client.submit(workflow)
        if prompt_id in previous_prompt_ids:
            raise RuntimeError('Backend acknowledged submission with a previous attempt prompt ID')
        state['prompt_id'] = prompt_id
    except (RuntimeError, httpx.HTTPError) as error:
        state.update(status='uncertain', error=str(error))
        persist()
        raise
    state.setdefault('inference', {})['job_id'] = state['prompt_id']
    state['status'] = 'queued'
    persist()


def staged_hashes(job):
    return {str(path.relative_to(job)): digest(path)
            for directory in ('source', 'model-source', 'authoritative-masks', 'conditioning-masks')
            for path in sorted((job/directory).glob('*.png'))}


def publish_masked_media(job, staging, frames, mapping, time_base):
    native_restore.render_clip(job/'source', staging/'source.mp4', mapping, time_base)
    native_restore.render_clip(frames, staging/'generated.mp4', mapping, time_base)
    native_restore.render_clip(frames, staging/'restored-lossless.mp4', mapping, time_base, lossless=True)
    panels = staging/'panels'
    panels.mkdir()
    for frame in sorted(frames.glob('*.png')):
        with Image.open(job/'source'/frame.name) as source, Image.open(frame) as restored:
            pair = Image.new('RGB', (source.width*2, source.height))
            pair.paste(source, (0, 0))
            pair.paste(restored, (source.width, 0))
            pair.save(panels/frame.name)
    native_restore.render_clip(panels, staging/'comparison.mp4', mapping, time_base)
    shutil.rmtree(panels)


def complete_masked(job, state, length):
    report(job, length)
    state['outputs'] = {str(path.relative_to(job)): digest(path) for path in [
        *[job/key for key in staged_hashes(job)], *sorted((job/'generated').glob('*.png')),
        *sorted((job/'model-generated').glob('*.png')),
        *(job/name for name in ('source.mp4', 'generated.mp4', 'restored-lossless.mp4',
                                'comparison.mp4', 'report.html'))]}
    if (job/'geometry.json').exists():
        state['outputs']['geometry.json'] = digest(job/'geometry.json')
    state.update(status='completed', outside_mask_verified=True)


def cuda_configuration(args, temperature):
    available, paging = args.cuda_min_available_mib, args.cuda_max_paging_mib
    if not args.cuda_telemetry or not available or available < 256 or not paging or paging < 1:
        raise ValueError('CUDA requires a loopback telemetry endpoint and capacity-based memory and paging limits')
    return {'url': loopback(args.cuda_telemetry),
            'limits': {'min_available_bytes': available*2**20, 'max_paging_growth_bytes': paging*2**20,
                       'min_free_bytes': STOP['minimum_free_bytes'], 'max_temperature_c': temperature}}


def cuda_preflight(cuda, initial=None):
    sample = collect(cuda['url'])
    reason = limit_reason(sample, sample if initial is None else initial, cuda['limits'])
    if reason:
        raise ValueError(reason)
    return sample


def run(args, config, project, endpoint, device='mps'):
    endpoint = loopback(endpoint)
    cuda = None
    override = getattr(args, 'max_temperature_c', None)
    temperature = thermal_threshold(override)
    if override is not None and device != 'cuda':
        raise ValueError('GPU temperature override requires CUDA')
    masked = getattr(args, 'mask_manifest', None)
    strategy = getattr(args, 'strategy', 'full-frame')
    padding = getattr(args, 'context_padding', 32)
    expansion = getattr(args, 'conditioning_mask_expansion', 0)
    planning = getattr(args, 'dry_run', False)
    regional_options = strategy != 'full-frame' or expansion != 0
    if not masked and (regional_options or planning or padding != 32):
        raise ValueError('Regional planning and expansion require a mask manifest')
    if not planning and device == 'cuda':
        cuda = cuda_configuration(args, temperature)
    elif not planning and (device != 'mps' or not args.backend_pid or args.backend_pid < 1):
        raise ValueError('The Mac MPS profile requires its local backend PID')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,48}', args.name):
        raise ValueError('Invalid native-video job name')
    if not (0 <= args.seed < 2**64 and 1 <= args.steps <= 100 and args.timeout > 0):
        raise ValueError('Invalid native-video inference settings')
    root = project/'native-video'
    job = root/args.name
    if root.resolve() != root or job.resolve() != job:
        raise ValueError('Native-video job must remain inside the project')
    receipt = job/'job.json'
    source = args.source.resolve(strict=True)
    fps = Fraction(args.fps)
    dimensions = (args.width, args.height)
    reference_path = getattr(args, 'reference_image', None)
    reference = None
    reference_png = None
    if reference_path is not None:
        if args.comfy_revision != REFERENCE_REVISION:
            raise ValueError('Reference conditioning requires the verified pinned ComfyUI revision')
        if min(dimensions) < 16 or max(dimensions) > 16384 or any(value % 16 for value in dimensions):
            raise ValueError('Reference conditioning requires 16-pixel canvas multiples')
        reference_png, reference = native_reference.prepare(reference_path, dimensions)
    missing = [name for name in ('ffmpeg', 'ffprobe') if not shutil.which(name)]
    if missing:
        raise ValueError('Install FFmpeg and FFprobe, then run python scripts/check-local-deps.py')
    metadata, stamp = probe_video(source)
    stream = metadata['video']
    time_base = Fraction(stream['time_base'])
    inventory = list(frame_inventory(source, stream))
    mapping = select_frames(inventory, args.start, args.length, time_base, fps)
    masks = geometry = None
    if masked:
        if (metadata['extraction_layout']['pixel_format'] != 'rgb24' or rotation(stream)
                or stream.get('sample_aspect_ratio') not in (None, 'N/A', '1:1')):
            raise ValueError('Native masked restoration requires unrotated square-pixel 8-bit video without alpha')
        if len({tuple(row['source_dimensions']) for row in mapping}) != 1:
            raise ValueError('Native masked restoration requires fixed source dimensions')
        for frame in mapping:
            index = frame['index']
            _, pts, _, duration, _ = inventory[index]
            hold = inventory[index+1][1]-pts if index+1 < len(inventory) else duration
            if not hold or hold < 0:
                raise ValueError('Native masked restoration requires positive source frame durations')
            frame['source_duration'] = str(hold*time_base)
            frame['canvas_box'] = native_restore.canvas_box(frame['source_dimensions'], dimensions)
        masks = native_restore.plan_masks(masked, mapping, metadata['sha256'])
        geometry = native_restore.plan_geometry([mask for mask, _ in masks], mapping[0]['source_dimensions'],
                                                dimensions, strategy, padding, expansion)
        if regional_options:
            for frame in mapping:
                frame.update(crop=geometry['crop'], canvas_box=geometry['canvas_box'])
    skip = masks is not None and not any(mask.getbbox() for mask, _ in masks)
    if planning:
        check_stamp(source, stamp)
        return json.dumps({'source_sha256': metadata['sha256'], 'frame_mapping': mapping,
                           'authoritative_masks': [item for _, item in masks],
                           'inference_skipped': skip, 'geometry': geometry,
                           **({'reference_image': reference} if reference else {})}, indent=2)
    volumes = (project, Path(tempfile.gettempdir()))
    if not skip:
        models = args.models.resolve(strict=True)
        volumes += (models,)
    if device == 'mps':
        volumes += (Path('/private/var/vm'),)
    space = storage(volumes, minimum=STOP['minimum_free_bytes'])
    model, names = (None, {}) if skip else components(config/'native-video.yaml', models)
    if not skip:
        graph(names, ['pending']*args.length, *dimensions, args.seed, args.prompt, args.steps,
              reference='pending' if reference else None)
    spec = {'source': str(source), 'source_sha256': metadata['sha256'], 'model': model,
            'components': names, 'dimensions': list(dimensions), 'seed': args.seed, 'prompt': args.prompt,
            'steps': args.steps, 'fps': str(fps), 'frame_mapping': json.loads(json.dumps(mapping)),
            'transform': 'disable autorotation, select by decoded index, aspect-fit Lanczos and center black pad '
                         'to square pixels, one frame per model slot, constant declared playback FPS, no temporal padding',
            'backend': endpoint, 'comfy_revision': args.comfy_revision}
    if masks is not None:
        spec.update(mode='masked-restoration', authoritative_masks=[item for _, item in masks],
                    transform='source-resolution final composite; uniform Lanczos RGB and nearest binary mask '
                              'letterbox; source-relative playback PTS with absolute source PTS in frame mapping')
        if regional_options:
            spec['regional_geometry'] = json.loads(json.dumps(geometry))
    if reference:
        spec['reference_image'] = reference
    if cuda:
        spec['cuda_telemetry'] = cuda
    window_contract = getattr(args, 'long_window_contract', None)
    if window_contract is not None:
        if not cuda or not masked or planning:
            raise ValueError('Long-video transport requires CUDA and authoritative masks')
        spec['long_window'] = window_contract
        if (metadata['sha256'] != window_contract['carrier_sha256']
                or [item['sha256'] for _, item in masks] != window_contract['mask_sha256']
                or (reference or {}).get('processed_sha256') != window_contract.get('reference_sha256')):
            raise ValueError('Native carrier or masks differ from the approved long-video staging contract')
    if receipt.exists():
        state = json.loads(receipt.read_text())
        if state['spec'] != spec:
            raise ValueError('Choose a new job name for different inputs')
        if state['status'] == 'completed':
            if any(not (job/name).is_file() or digest(job/name) != value for name, value in state['outputs'].items()):
                state['status'] = 'corrupt'
                write(receipt, state)
                raise ValueError('Published native-video output hash changed')
            return job
        if not state.get('prompt_id') or state['status'] in {'failed', 'corrupt'}:
            raise ValueError('Existing attempt requires review before another submission')
    else:
        state = {'spec': spec, 'status': 'preparing', 'submission_attempted': False,
                 'inference': {'provider': ComfyVideo.provider, 'model': model,
                               'execution_location': 'local-workstation', 'accelerator': device}, 'resource_limits': STOP, 'storage_preflight': space}
        root.mkdir(exist_ok=True)
        job.mkdir()
        write(receipt, state)

    def persist():
        write(receipt, state)

    reference_stage = job/'reference.png'
    if reference:
        if reference_stage.exists():
            if digest(reference_stage) != reference['processed_sha256']:
                raise ValueError('Staged reference image changed')
        elif state.get('prompt_id'):
            raise ValueError('Staged reference image is missing')
        else:
            atomic_bytes(reference_stage, reference_png)
    if skip:
        write(job/'geometry.json', geometry)
        native_restore.prepare(job, source, stream, mapping, masks, dimensions, geometry)
        with tempfile.TemporaryDirectory(dir=job) as scratch:
            staging = Path(scratch)
            frames = native_restore.publish_frames(job, staging, mapping, masks)
            publish_masked_media(job, staging, frames, mapping, time_base)
            check_stamp(source, stamp)
            for artifact in staging.iterdir():
                artifact.rename(job/artifact.name)
        state.update(inference_skipped='all authoritative masks empty', execution_seconds=None,
                     node_timing={'status': 'unavailable', 'reason': 'inference skipped'})
        complete_masked(job, state, args.length)
        if reference:
            state['outputs']['reference.png'] = reference['processed_sha256']
        persist()
        return job

    samples_path = job/'resources.json'
    samples = json.loads(samples_path.read_text())['samples'] if samples_path.exists() else []
    if cuda:
        try:
            first = cuda_preflight(cuda)
        except (ValueError, httpx.HTTPError) as error:
            if state.get('submission_attempted') is False:
                state.update(status='blocked', error=str(error))
                persist()
            raise
    else:
        first = sample_resource(args.backend_pid, job)
        if any(first[key] is None for key in ('rss_bytes', 'swap_used_bytes', 'pressure_level')):
            raise ValueError(f'Required MPS monitoring telemetry unavailable: {first}')
        if first['pressure_level'] >= 4 or first['disk_free_bytes'] < STOP['minimum_free_bytes']:
            raise ValueError('System is already under resource pressure')
    recovering = bool(state.get('prompt_id'))
    if recovering and reference and digest(job/'workflow.json') != state.get('workflow_sha256'):
        raise ValueError('Reference workflow changed since submission')
    with ComfyVideo(endpoint) as client:
        if not recovering:
            if window_contract is not None:
                client.require_idle()
            elif not client.idle():
                raise ValueError('Backend queue is already occupied')
            stats = client.runtime()
            if not any(x.get('type') == device for x in stats['devices']):
                raise ValueError(f'Native video requires a {device} ComfyUI backend')
            state['runtime'] = stats
            prepared = job/'source'
            reference_upload = client.upload(reference_stage) if reference else None
            if masks is not None:
                stage_started = time.monotonic()
                write(job/'geometry.json', geometry)
                native_restore.prepare(job, source, stream, mapping, masks, dimensions, geometry)
                if window_contract is not None:
                    expected = window_contract['staged_hashes']
                    if staged_hashes(job) != expected:
                        raise ValueError('Native prepared inputs differ from the reviewed long-video inputs')
                    state['native_input_staging_seconds'] = time.monotonic() - stage_started
                prepared = job/'model-source'
                paths = sorted(prepared.glob('*.png'))
                conditioning = [client.upload(path) for path in sorted((job/'conditioning-masks').glob('*.png'))]
                state['conditioning_mask_hashes'] = validate_frames(
                    sorted((job/'conditioning-masks').glob('*.png')), dimensions, args.length)
                state['source_frame_hashes'] = [digest(job/'source'/f'{i:03d}.png') for i in range(args.length)]
                workflow = graph(names, [client.upload(path) for path in paths], *dimensions,
                                 args.seed, args.prompt, args.steps, masks=conditioning, reference=reference_upload)
                state['staged_frame_hashes'] = staged_hashes(job)
                check_stamp(source, stamp)
            else:
                prepared.mkdir()
                width, height = dimensions
                filter_str = (f'select=between(n\\,{args.start}\\,{args.start+args.length-1}),'
                              f'scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,'
                              f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1')
                command('ffmpeg', '-nostdin', '-v', 'error', '-noautorotate', '-i', str(source),
                        '-map', f"0:{stream['index']}", '-vf', filter_str, '-fps_mode', 'passthrough',
                        '-start_number', '0', str(prepared/'%03d.png'))
                paths = sorted(prepared.glob('*.png'))
                state['source_frame_hashes'] = validate_frames(paths, dimensions, args.length)
                video(prepared, job/'source.mp4', fps)
                check_stamp(source, stamp)
                workflow = graph(names, [client.upload(path) for path in paths], *dimensions,
                                 args.seed, args.prompt, args.steps, reference=reference_upload)
            schemas = client.validate(workflow)
            write(job/'workflow.json', workflow)
            write(job/'schemas.json', schemas)
            state['workflow_sha256'] = digest(job/'workflow.json')
            samples = [first]
            observer = observe(endpoint.rstrip('/'), str(uuid.uuid4()), job)
            previous_prompt_ids = getattr(args, 'previous_prompt_ids', ())
            failed_prompt = getattr(args, 'retry_failed_prompt_id', None)
            if failed_prompt:
                client.terminal_failure(failed_prompt)
            if window_contract is not None or getattr(args, 'retry_blocked_attempt', False):
                client.require_idle()
                samples.append(cuda_preflight(cuda, first))
            if window_contract is not None:
                write(samples_path, {'thresholds': cuda['limits'], 'samples': samples})
                publish_summary(samples_path)
            submit_once(client, workflow, state, persist, observer, previous_prompt_ids)
        try:
            history = client.completed(state['prompt_id']) if recovering else None
            if history is None and recovering and window_contract is not None:
                if not client.prompt_active(state['prompt_id']):
                    # Close the queue/history race before declaring the prompt unresolved.
                    history = client.completed(state['prompt_id'])
                    if history is None:
                        raise TimeoutError('Known native prompt has no history or active queue entry')
            if history is None:
                history = watch(client, state['prompt_id'], args.timeout, args.backend_pid, job, samples or [first], cuda)
        except BackendExecutionError as error:
            state.update(status='failed', error=str(error),
                         node_wall_seconds=node_times(job/'events.jsonl', state['prompt_id']))
            persist()
            try:
                history = client.history(state['prompt_id'])
                if history:
                    write(job/'history.json', history)
            except (ValueError, RuntimeError, httpx.HTTPError):
                pass
            failed_report(job, str(error))
            raise
        except (TimeoutError, httpx.HTTPError, KeyboardInterrupt) as error:
            state.update(status='uncertain', error=str(error))
            persist()
            raise
        state['execution_seconds'] = execution_seconds(history)
        write(job/'history.json', history)
        state['node_wall_seconds'] = node_times(job/'events.jsonl', state['prompt_id'])
        state['node_timing'] = ({'status': 'observed', 'basis': 'client WebSocket node boundaries'}
                                if state['node_wall_seconds'] else
                                {'status': 'unavailable', 'reason': (job/'observer-error.txt').read_text()
                                 if (job/'observer-error.txt').exists()
                                 else 'no usable prompt-correlated WebSocket events'})
        try:
            validation_started = time.monotonic()
            if masks is not None and state['staged_frame_hashes'] != staged_hashes(job):
                raise ValueError('Staged restoration inputs changed')
            images = client.outputs(history, args.length)
            if reference or window_contract is not None:
                verify_reference_outputs(images)
            if reference:
                if (digest(reference_path) != reference['original_sha256']
                        or digest(reference_stage) != reference['processed_sha256']):
                    raise ValueError('Original or staged reference changed')
            with tempfile.TemporaryDirectory(dir=job) as scratch:
                staging = Path(scratch)
                frames = staging/('model-generated' if masks is not None else 'generated')
                frames.mkdir()
                for index, item in enumerate(images):
                    (frames/f'{index:03d}.png').write_bytes(client.download(item))
                state['output_frame_hashes'] = validate_frames(sorted(frames.glob('*.png')), dimensions, args.length)
                if masks is not None:
                    frames = native_restore.publish_frames(job, staging, mapping, masks, frames)
                    publish_masked_media(job, staging, frames, mapping, time_base)
                else:
                    video(frames, staging/'generated.mp4', fps)
                    command('ffmpeg', '-nostdin', '-v', 'error', '-i', str(job/'source.mp4'), '-i',
                            str(staging/'generated.mp4'), '-filter_complex', 'hstack', '-c:v', 'libx264',
                            '-pix_fmt', 'yuv420p', str(staging/'comparison.mp4'))
                    for name in ('generated.mp4', 'comparison.mp4'):
                        info, _ = probe_video(staging/name)
                        count = sum(1 for _ in frame_inventory(staging/name, info['video']))
                        expected_size = (dimensions[0]*(2 if name == 'comparison.mp4' else 1), dimensions[1])
                        if count != args.length or tuple(info['video'][d] for d in ('width', 'height')) != expected_size:
                            raise ValueError('Encoded video failed count or dimensions verification')
                if digest(source) != spec['source_sha256']:
                    raise ValueError('Original source identity changed')
                for artifact in staging.iterdir():
                    artifact.rename(job/artifact.name)
            if masks is not None:
                complete_masked(job, state, args.length)
            else:
                report(job, args.length)
                state['outputs'] = {str(path.relative_to(job)): digest(path) for path in
                                    [*sorted((job/'generated').glob('*.png')), *sorted((job/'source').glob('*.png')),
                                     job/'source.mp4', job/'generated.mp4', job/'comparison.mp4', job/'report.html']}
                state['status'] = 'completed'
            if reference:
                state['outputs']['reference.png'] = reference['processed_sha256']
            if window_contract is not None:
                state['native_output_validation_and_publication_seconds'] = time.monotonic() - validation_started
        except (httpx.HTTPError, subprocess.CalledProcessError, OSError, ValueError, KeyError) as error:
            state.update(status='corrupt', error=str(error))
            raise
        finally:
            persist()
    return job
