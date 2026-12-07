"""Stock ComfyUI implementation for source-conditioned video clips."""
import asyncio
import json
import re
import threading
import time

from .comfy import ComfyClient
from .inference import Capabilities


REFERENCE_REVISION = 'fbed745c8d7d62573b099cd61fe51cb64b9b807e'


class ComfyVideo(ComfyClient):
    provider = 'comfyui'
    capabilities = Capabilities(image_generation=True, inpainting=True, video_to_video=True,
                                mask_conditioning=True, reference_conditioning=True, asynchronous=True, cancellation=True, recovery=True)

    def idle(self):
        return not any(self._json('GET', 'queue').values())

    def runtime(self):
        return self._json('GET', 'system_stats')

    def history(self, job_id):
        return self._json('GET', f'history/{job_id}').get(job_id)

    def cancel_if_running(self, job_id):
        running = self._json('GET', 'queue')['queue_running']
        if len(running) == 1 and running[0][1] == job_id:
            self.http.post('interrupt', json={'prompt_id': job_id}).raise_for_status()

    def require_idle(self):
        queue = self._json('GET', 'queue')
        if not isinstance(queue, dict) or any(queue.get(key) != []
                                               for key in ('queue_running', 'queue_pending')):
            raise ValueError('ComfyUI queue is active or ambiguous')

    def prompt_active(self, prompt_id):
        queue = self._json('GET', 'queue')
        if not isinstance(queue, dict):
            raise ValueError('ComfyUI queue state is ambiguous')
        entries = []
        for key in ('queue_running', 'queue_pending'):
            items = queue.get(key)
            if not isinstance(items, list) or any(not isinstance(item, list) or len(item) < 2
                                                  or not isinstance(item[1], str) for item in items):
                raise ValueError('ComfyUI queue state is ambiguous')
            entries.extend(item[1] for item in items)
        return prompt_id in entries

    def terminal_failure(self, prompt_id):
        """Require live, prompt-correlated evidence and a strictly idle queue."""
        self.require_idle()
        entries = self._json('GET', f'history/{prompt_id}')
        history = entries.get(prompt_id) if isinstance(entries, dict) else None
        status = history.get('status') if isinstance(history, dict) else None
        messages = status.get('messages') if isinstance(status, dict) else None
        if (not isinstance(messages, list) or status.get('status_str') != 'error'
                or status.get('completed') is not False):
            raise ValueError('ComfyUI did not confirm a terminal unsuccessful prompt')
        failure = None
        for message in messages:
            if not isinstance(message, list) or len(message) != 2 or not isinstance(message[1], dict):
                raise ValueError('Ambiguous ComfyUI history event')
            event, data = message
            if event == 'execution_success':
                raise ValueError('ComfyUI history includes successful execution')
            if event in ('execution_interrupted', 'execution_error'):
                if data.get('prompt_id') != prompt_id or failure is not None:
                    raise ValueError('Ambiguous ComfyUI terminal event')
                failure = message
        if failure is None:
            raise ValueError('ComfyUI terminal failure event is missing')
        self.require_idle()
        return history

    def validate(self, workflow):
        schemas = {kind: self._json('GET', f'object_info/{kind}').get(kind)
                   for kind in sorted({node['class_type'] for node in workflow.values()})}
        validate_graph(workflow, schemas)
        if 'reference' in workflow:
            condition = workflow['condition']['inputs']
            limits = schemas['WanVaceToVideo']['input']['required']
            for key in ('width', 'height', 'length'):
                bounds = limits[key][1]
                if not bounds['min'] <= condition[key] <= bounds['max']:
                    raise ValueError(f'Unsupported Wan reference workflow {key}')
        return schemas

    def outputs(self, history, length):
        images = history['outputs']['save']['images']
        if len(images) != length or any(item.get('type') != 'output' for item in images):
            raise ValueError('Backend output manifest has an unexpected count or type')
        return images


def graph(names, paths, width, height, seed, prompt, steps, masks=None, reference=None):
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
    conditioning = {}
    if masks is not None:
        if len(masks) != len(paths):
            raise ValueError('Wan needs one conditioning mask per frame')
        mask_batch = add('mask-frame-0', 'LoadImage', image=masks[0])
        for index, path in enumerate(masks[1:], 1):
            frame = add(f'mask-frame-{index}', 'LoadImage', image=path)
            mask_batch = add(f'mask-batch-{index}', 'ImageBatch', image1=mask_batch, image2=frame)
        conditioning['control_masks'] = add('control-masks', 'ImageToMask', image=mask_batch, channel='red')
    if reference is not None:
        conditioning['reference_image'] = add('reference', 'LoadImage', image=reference)
    add('condition', 'WanVaceToVideo', width=width, height=height, length=len(paths), batch_size=1,
        strength=1., positive=positive, negative=negative, vae=vae, control_video=batch, **conditioning)
    latents = add('sample', 'KSampler', model=model, positive=['condition', 0], negative=['condition', 1],
                  latent_image=['condition', 2], seed=seed, steps=steps, cfg=5.,
                  sampler_name='euler', scheduler='simple', denoise=1.)
    if reference is not None:
        latents = add('trim-reference', 'TrimVideoLatent', samples=latents, trim_amount=['condition', 3])
    decoded = add('decode', 'VAEDecode', samples=latents, vae=vae)
    add('save', 'SaveImage', images=decoded, filename_prefix='phase5b/wan')
    return nodes


def verify_reference_outputs(images):
    """Check SaveImage batch order without sorting or dropping any frame."""
    names = [re.fullmatch(r'wan_(\d+)_\.png', item.get('filename', '')) for item in images]
    if not all(names) or len({item.get('subfolder') for item in images}) != 1:
        raise ValueError('Unexpected reference-conditioned SaveImage sequence')
    counters = [int(name[1]) for name in names]
    if counters != list(range(counters[0], counters[0]+len(images))):
        raise ValueError('Reference-conditioned frames are not in SaveImage batch order')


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


def node_times(event_path, prompt_id):
    if not event_path.exists():
        return {}
    events = []
    for line in event_path.read_text().splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue  # The observer may still be writing its last line.
    nodes = [entry for entry in events if entry['type'] == 'executing'
             and entry['data'].get('prompt_id') == prompt_id]
    return {a['data']['node']: round(b['epoch']-a['epoch'], 4)
            for a, b in zip(nodes, nodes[1:]) if a['data']['node'] is not None}


def observe(endpoint, client_id, job):
    """Best-effort stage timestamps from the stock ComfyUI WebSocket."""
    try:
        import aiohttp
    except ImportError:
        (job/'observer-error.txt').write_text('aiohttp is missing from the client environment')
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
    if received.is_set():
        return client_id
    error = job/'observer-error.txt'
    if not error.exists():
        error.write_text('The ComfyUI WebSocket did not acknowledge the client within three seconds')
    return None
