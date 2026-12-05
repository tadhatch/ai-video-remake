"""Opt-in local Wan VACE clip inference, independent of still-image repair."""
import asyncio
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from fractions import Fraction
from html import escape
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import yaml
from PIL import Image

from .comfy import BackendExecutionError, ComfyClient, execution_seconds
from .video_manifest import atomic_bytes
from .video_media import check_stamp, digest, frame_inventory, probe_video

STOP = {'critical_samples': 3, 'sample_seconds': 2, 'swap_growth_bytes': 2**31, 'minimum_free_bytes': 5*2**30}


def write(path, value):
    atomic_bytes(path, json.dumps(value, indent=2, allow_nan=False).encode())


def storage(paths, minimum=25*2**30):
    snapshot = {str(path): shutil.disk_usage(path).free for path in paths}
    if min(snapshot.values()) < minimum:
        raise ValueError('Native-video storage gate failed')
    return snapshot


def components(config, models):
    profile = yaml.safe_load(config.read_text())
    result = {}
    for name, (size, sha) in profile['components'].items():
        path = models/name
        if not path.is_file() or path.stat().st_size != size or digest(path) != sha:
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


def graph(names, paths, width, height, seed, prompt, steps):
    if len(paths) < 5 or len(paths) % 4 != 1 or min(width, height) < 16 or width % 16 or height % 16:
        raise ValueError('Wan requires 16-pixel dimension multiples and 4n+1 frames')
    nodes = {}

    def add(name, kind, **inputs):
        nodes[name] = {'class_type': kind, 'inputs': inputs}
        return [name, 0]

    model = add('model', 'UNETLoader', unet_name=names['diffusion_models']['filename'], weight_dtype='default')
    clip = add('encoder', 'CLIPLoader', clip_name=names['text_encoders']['filename'], type='wan', device='cpu')
    vae = add('vae', 'VAELoader', vae_name=names['vae']['filename'])
    positive = add('positive', 'CLIPTextEncode', clip=clip, text=prompt)
    negative = add('negative', 'CLIPTextEncode', clip=clip, text='blur, flicker, distorted geometry, text, watermark')
    frames = [add(f'frame-{i}', 'LoadImage', image=path) for i, path in enumerate(paths)]
    batch = frames[0]
    for index, frame in enumerate(frames[1:], 1):
        batch = add(f'batch-{index}', 'ImageBatch', image1=batch, image2=frame)
    add('condition', 'WanVaceToVideo', width=width, height=height, length=len(paths), batch_size=1,
        strength=1., positive=positive, negative=negative, vae=vae, control_video=batch)
    latents = add('sample', 'KSampler', model=model, positive=['condition', 0], negative=['condition', 1],
                  latent_image=['condition', 2], seed=seed, steps=steps, cfg=5.,
                  sampler_name='euler', scheduler='simple', denoise=1.)
    decoded = add('decode', 'VAEDecode', samples=latents, vae=vae)
    add('save', 'SaveImage', images=decoded, filename_prefix='phase5b/wan')
    return nodes


def validate_graph(graph_data, schemas):
    for node in graph_data.values():
        kind, values = node['class_type'], node['inputs']
        item = schemas.get(kind, {})
        required = item.get('input', {}).get('required', {})
        available = {**required, **item.get('input', {}).get('optional', {})}
        if not item or not required.keys() <= values.keys() or not values.keys() <= available.keys():
            raise ValueError(f'Incompatible schema for {kind}')
        for key, value in values.items():
            spec = available[key][0]
            if isinstance(value, list):
                source, slot = value
                outputs = schemas.get(graph_data[source]['class_type'], {}).get('output', [])
                if slot >= len(outputs) or outputs[slot] != spec:
                    raise ValueError(f'Incompatible {kind}.{key} link')
            elif isinstance(spec, list) and value not in spec and key != 'image':
                raise ValueError(f'Unsupported value for {kind}.{key}: {value}')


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
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Wan VACE smoke test</title>
<style>body{{font:16px system-ui;max-width:900px;margin:2em auto}}video{{width:45%}}img{{width:256px}}</style>
<h1>Wan VACE smoke test</h1><h2>Source and generated</h2>
<video id="a" controls src="source.mp4"></video> <video id="b" controls muted src="generated.mp4"></video>
<p><a href="comparison.mp4">Side-by-side video</a> · <a href="job.json">Settings and provenance</a>
 · <a href="resources.json">Resource usage</a></p>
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


def node_times(event_path, prompt_id):
    if not event_path.exists():
        return {}
    nodes = [entry for entry in map(json.loads, event_path.read_text().splitlines())
             if entry['type'] == 'executing' and entry['data'].get('prompt_id') == prompt_id]
    return {a['data']['node']: round(b['epoch']-a['epoch'], 4)
            for a, b in zip(nodes, nodes[1:]) if a['data']['node'] is not None}


def watch(client, prompt_id, timeout, pid, job, samples):
    stop = time.monotonic()+timeout
    critical = 0
    while time.monotonic() < stop:
        row = sample_resource(pid, job)
        samples.append(row)
        write(job/'resources.json', {'thresholds': STOP, 'samples': samples})
        first, current = samples[0]['swap_used_bytes'], row['swap_used_bytes']
        critical = critical+1 if (row['pressure_level'] or 0) >= 4 else 0
        if (critical >= STOP['critical_samples'] or row['disk_free_bytes'] < STOP['minimum_free_bytes']
                or (first is not None and current is not None and current-first >= STOP['swap_growth_bytes'])):
            running = client._json('GET', 'queue')['queue_running']
            if len(running) == 1 and running[0][1] == prompt_id:
                response = client.http.post('interrupt', json={'prompt_id': prompt_id})
                response.raise_for_status()
            raise BackendExecutionError('Resource stopping threshold exceeded')
        result = client.completed(prompt_id)
        if result is not None:
            return result
        time.sleep(STOP['sample_seconds'])
    raise TimeoutError(f'Prompt {prompt_id} may still be active')


def observe(endpoint, client_id, job):
    """Best-effort stage timestamps from the stock ComfyUI WebSocket."""
    try:
        import aiohttp
    except ImportError:
        return None
    received = threading.Event()

    async def listen():
        with (job/'events.jsonl').open('a') as log:
            async with aiohttp.ClientSession(trust_env=False) as session:
                async with session.ws_connect(endpoint.replace('http://', 'ws://', 1)+'/ws',
                                              params={'clientId': client_id}) as socket:
                    async for message in socket:
                        if message.type != aiohttp.WSMsgType.TEXT:
                            continue
                        received.set()
                        payload = message.json()
                        if payload['type'] in {'executing', 'executed', 'execution_start', 'execution_success',
                                               'execution_error', 'execution_interrupted', 'execution_cached'}:
                            log.write(json.dumps({'epoch': time.time(), **payload})+'\n')
                            log.flush()

    def collect():
        try:
            asyncio.run(listen())
        except Exception as error:
            (job/'observer-error.txt').write_text(str(error))

    threading.Thread(target=collect, daemon=True).start()
    received.wait(timeout=3)
    return client_id if received.is_set() else None


def submit_once(client, workflow, state, persist, client_id=None):
    state['status'] = 'submitting'
    persist()
    try:
        state['prompt_id'] = (client.submit(workflow, client_id=client_id) if client_id else client.submit(workflow))
    except (RuntimeError, httpx.HTTPError) as error:
        state.update(status='uncertain', error=str(error))
        persist()
        raise
    state['status'] = 'queued'
    persist()


def run(args, config, project, endpoint):
    url = urlsplit(endpoint)
    if url.scheme != 'http' or url.hostname not in {'127.0.0.1', 'localhost', '::1'}:
        raise ValueError('Phase 5B requires a local loopback ComfyUI backend')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,48}', args.name):
        raise ValueError('Invalid native-video job name')
    if not (0 <= args.seed < 2**64 and 1 <= args.steps <= 100 and args.timeout > 0 and args.backend_pid > 0):
        raise ValueError('Invalid native-video inference settings')
    root = project/'native-video'
    job = root/args.name
    if root.resolve() != root or job.resolve() != job:
        raise ValueError('Native-video job must remain inside the project')
    receipt = job/'job.json'
    source = args.source.resolve(strict=True)
    fps = Fraction(args.fps)
    models = args.models.resolve(strict=True)
    space = storage((models, project, Path(tempfile.gettempdir()), Path('/private/var/vm')),
                    minimum=STOP['minimum_free_bytes'])
    model, names = components(config/'native-video.yaml', models)
    dimensions = (args.width, args.height)
    graph(names, ['pending']*args.length, *dimensions, args.seed, args.prompt, args.steps)
    metadata, stamp = probe_video(source)
    stream = metadata['video']
    mapping = select_frames(frame_inventory(source, stream), args.start, args.length,
                            Fraction(stream['time_base']), fps)
    spec = {'source': str(source), 'source_sha256': metadata['sha256'], 'model': model,
            'components': names, 'dimensions': list(dimensions), 'seed': args.seed, 'prompt': args.prompt,
            'steps': args.steps, 'fps': str(fps), 'frame_mapping': json.loads(json.dumps(mapping)),
            'transform': 'disable autorotation, select by decoded index, aspect-fit Lanczos and center black pad '
                         'to square pixels, one frame per model slot, constant declared playback FPS, no temporal padding',
            'backend': endpoint, 'comfy_revision': args.comfy_revision}
    if receipt.exists():
        state = json.loads(receipt.read_text())
        if state['spec'] != spec:
            raise ValueError('Choose a new job name for different inputs')
        if state['status'] == 'completed':
            if any(digest(job/name) != value for name, value in state['outputs'].items()):
                state['status'] = 'corrupt'
                write(receipt, state)
                raise ValueError('Published native-video output hash changed')
            return job
        if not state.get('prompt_id') or state['status'] in {'failed', 'corrupt'}:
            raise ValueError('Existing attempt requires review before another submission')
    else:
        state = {'spec': spec, 'status': 'preparing', 'resource_limits': STOP, 'storage_preflight': space}
        root.mkdir(exist_ok=True)
        job.mkdir()
        write(receipt, state)

    def persist():
        write(receipt, state)

    samples_path = job/'resources.json'
    samples = json.loads(samples_path.read_text())['samples'] if samples_path.exists() else []
    first = sample_resource(args.backend_pid, job)
    if any(first[key] is None for key in ('rss_bytes', 'swap_used_bytes', 'pressure_level')):
        raise ValueError(f'Required MPS monitoring telemetry unavailable: {first}')
    if first['pressure_level'] >= 4 or first['disk_free_bytes'] < STOP['minimum_free_bytes']:
        raise ValueError('System is already under resource pressure')
    recovering = bool(state.get('prompt_id'))
    with ComfyClient(endpoint) as client:
        if not recovering:
            if any(client._json('GET', 'queue').values()):
                raise ValueError('Backend queue is already occupied')
            stats = client._json('GET', 'system_stats')
            if not any(x.get('type') == 'mps' for x in stats['devices']):
                raise ValueError('Native Phase 5B requires MPS')
            state['runtime'] = stats
            prepared = job/'source'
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
                             args.seed, args.prompt, args.steps)
            schemas = {kind: client._json('GET', f'object_info/{kind}').get(kind)
                       for kind in sorted({node['class_type'] for node in workflow.values()})}
            validate_graph(workflow, schemas)
            write(job/'workflow.json', workflow)
            write(job/'schemas.json', schemas)
            state['workflow_sha256'] = digest(job/'workflow.json')
            samples = [first]
            observer = observe(endpoint.rstrip('/'), str(uuid.uuid4()), job)
            submit_once(client, workflow, state, persist, observer)
        try:
            history = client.completed(state['prompt_id']) if recovering else None
            if history is None:
                history = watch(client, state['prompt_id'], args.timeout, args.backend_pid, job, samples or [first])
        except BackendExecutionError as error:
            state.update(status='failed', error=str(error),
                         node_wall_seconds=node_times(job/'events.jsonl', state['prompt_id']))
            persist()
            try:
                history = client._json('GET', f"history/{state['prompt_id']}").get(state['prompt_id'])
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
        try:
            images = history['outputs']['save']['images']
            if len(images) != args.length or any(x.get('type') != 'output' for x in images):
                raise ValueError('Backend output manifest has an unexpected count or type')
            with tempfile.TemporaryDirectory(dir=job) as scratch:
                staging = Path(scratch)
                frames = staging/'generated'
                frames.mkdir()
                for index, item in enumerate(images):
                    (frames/f'{index:03d}.png').write_bytes(client.download(item))
                state['output_frame_hashes'] = validate_frames(sorted(frames.glob('*.png')), dimensions, args.length)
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
            report(job, args.length)
            state['outputs'] = {str(path.relative_to(job)): digest(path) for path in
                                [*sorted((job/'generated').glob('*.png')), *sorted((job/'source').glob('*.png')),
                                 job/'source.mp4', job/'generated.mp4', job/'comparison.mp4', job/'report.html']}
            state['status'] = 'completed'
        except (httpx.HTTPError, subprocess.CalledProcessError, OSError, ValueError, KeyError) as error:
            state.update(status='corrupt', error=str(error))
            raise
        finally:
            persist()
    return job
