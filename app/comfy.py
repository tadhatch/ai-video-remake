"""ComfyUI HTTP transport with bounded polling and explicit failures."""
import time
import uuid
from json import JSONDecodeError
from pathlib import Path

import httpx


class BackendExecutionError(RuntimeError):
    """ComfyUI confirmed a submitted prompt failed or was interrupted."""


class SubmissionUncertain(RuntimeError):
    """ComfyUI responded to submission without a usable acknowledgement."""


def execution_seconds(history, *, include_failures=False):
    events = dict(history.get('status', {}).get('messages', []))
    start = events.get('execution_start', {}).get('timestamp')
    terminal_events = ('execution_success', 'execution_interrupted', 'execution_error') if include_failures else (
        'execution_success',)
    end = next((events[event].get('timestamp') for event in terminal_events if event in events), None)
    return (end - start) / 1000 if start is not None and end is not None and end >= start else None


class ComfyClient:
    def __init__(self, base_url, timeout=30, transport=None):
        self.http = httpx.Client(base_url=base_url.rstrip('/') + '/', timeout=timeout,
                                 transport=transport, trust_env=False)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.http.close()

    def _json(self, method, path, **kwargs):
        response = self.http.request(method, path, **kwargs)
        if response.is_error:
            raise RuntimeError(f'ComfyUI {path}: HTTP {response.status_code}: {response.text[:2000]}')
        return response.json()

    def upload(self, path):
        with Path(path).open('rb') as stream:
            result = self._json('POST', 'upload/image',
                                files={'image': (uuid.uuid4().hex + '.png', stream, 'image/png')},
                                data={'type': 'input', 'overwrite': 'false'})
        return '/'.join(filter(None, [result.get('subfolder'), result['name']]))

    def submit(self, graph, *, client_id=None):
        try:
            result = self._json('POST', 'prompt', json={'prompt': graph, 'client_id': client_id or str(uuid.uuid4())})
        except JSONDecodeError as error:
            raise SubmissionUncertain('ComfyUI returned a malformed submission acknowledgement') from error
        if not isinstance(result, dict):
            raise SubmissionUncertain('ComfyUI returned an invalid submission acknowledgement')
        if result.get('error') or result.get('node_errors'):
            raise RuntimeError(f'Workflow rejected: {result}')
        prompt_id = result.get('prompt_id')
        if not isinstance(prompt_id, str) or not prompt_id:
            raise SubmissionUncertain('ComfyUI did not return a prompt identifier')
        return prompt_id

    def validate_inpaint_schema(self, checkpoint, unet):
        def schema(node):
            entry = self._json('GET', f'object_info/{node}').get(node)
            if not entry:
                raise ValueError(f'ComfyUI does not expose {node}')
            return entry['input']['required'], entry['output']

        inputs, outputs = schema('CheckpointLoaderSimple')
        if checkpoint not in inputs.get('ckpt_name', [[]])[0] or outputs != ['MODEL', 'CLIP', 'VAE']:
            raise ValueError(f'ComfyUI cannot load CLIP and VAE from {checkpoint}')
        inputs, outputs = schema('UNETLoader')
        if (unet not in inputs.get('unet_name', [[]])[0] or outputs != ['MODEL']
                or 'default' not in inputs.get('weight_dtype', [[]])[0]):
            raise ValueError(f'ComfyUI cannot load dedicated diffusion model {unet}')
        inputs, outputs = schema('InpaintModelConditioning')
        required = {'positive': 'CONDITIONING', 'negative': 'CONDITIONING', 'vae': 'VAE',
                    'pixels': 'IMAGE', 'mask': 'MASK', 'noise_mask': 'BOOLEAN'}
        if ({key: value[0] for key, value in inputs.items()} != required
                or outputs != ['CONDITIONING', 'CONDITIONING', 'LATENT']):
            raise ValueError('ComfyUI exposes an incompatible InpaintModelConditioning schema')

    def wait(self, prompt_id, timeout=1800, interval=1):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            item = self.completed(prompt_id)
            if item is not None:
                return item
            time.sleep(min(interval, max(0, deadline - time.monotonic())))
        raise TimeoutError(f'Timed out waiting for {prompt_id}; it may still be queued/running in ComfyUI')

    def completed(self, prompt_id):
        item = self._json('GET', f'history/{prompt_id}').get(prompt_id)
        if item is None:
            return None
        status = item.get('status', {})
        if status.get('status_str') == 'error' or any(
            message[0] in ('execution_error', 'execution_interrupted') for message in status.get('messages', [])
        ):
            raise BackendExecutionError(f'ComfyUI execution failed: {status}')
        return item if status.get('completed') else None

    def download(self, descriptor):
        response = self.http.get('view', params={key: descriptor.get(key, '')
                                                for key in ('filename', 'subfolder', 'type')})
        response.raise_for_status()
        return response.content
