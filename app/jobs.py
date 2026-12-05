"""Project media and auditable single-frame generation jobs."""
import hashlib
import math
import re
import secrets
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .comfy import ComfyClient
from .config import render_workflow


def now():
    return datetime.now(timezone.utc).isoformat()


def write_yaml(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(yaml.safe_dump(value, sort_keys=False))
    temporary.replace(path)


def project_path(settings, name):
    return resolve_project(settings.projects, name)


def resolve_project(projects, name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError('Project name must be 1–80 letters, digits, underscores or hyphens')
    path = projects / name
    if path.resolve().parent != projects.resolve():
        raise ValueError('Project must remain inside the projects directory')
    return path


def create_project(settings, name, source):
    source = Path(source).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError('Source must be a file')
    path = project_path(settings, name)
    path.mkdir(parents=True, exist_ok=False)
    (path / 'frames').mkdir()
    (path / 'generations').mkdir()
    write_yaml(path / 'project.yaml', {'name': name, 'source': str(source), 'created_at': now()})
    return path


def extract_frame(settings, name, at=0):
    if not math.isfinite(at) or at < 0:
        raise ValueError('Frame time must be finite and nonnegative seconds')
    project = project_path(settings, name)
    manifest = yaml.safe_load((project / 'project.yaml').read_text())
    source = Path(manifest['source']).resolve(strict=True)
    target = project / 'frames' / f'{uuid.uuid4().hex}.png'
    result = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
                             '-ss', str(at), '-i', str(source), '-map', '0:v:0',
                             '-frames:v', '1', str(target)], capture_output=True, text=True)
    if result.returncode or not target.exists() or not target.stat().st_size:
        target.unlink(missing_ok=True)
        raise RuntimeError(f'Frame extraction failed (timestamp may exceed duration): {result.stderr}')
    write_yaml(target.with_suffix('.yaml'), {'source': str(source), 'time_seconds': at,
                                           'created_at': now()})
    return target


def generation_parameters(settings, prompt, seed, timeout, overrides, *, dimension_multiple=8):
    parameters = dict(settings.model['defaults'])
    parameters.update({key: value for key, value in overrides.items() if value is not None})
    parameters.update(prompt=prompt, seed=secrets.randbits(63) if seed is None else seed,
                      checkpoint=settings.model['checkpoint'])
    if not isinstance(parameters['seed'], int) or not 0 <= parameters['seed'] < 2**64:
        raise ValueError('Seed must be an integer in [0, 2**64)')
    for key in ('width', 'height', 'steps'):
        if not isinstance(parameters[key], int) or parameters[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if parameters['width'] % dimension_multiple or parameters['height'] % dimension_multiple:
        raise ValueError(f'Width and height must be multiples of {dimension_multiple}')
    if not math.isfinite(parameters['strength']) or not 0 <= parameters['strength'] <= 1:
        raise ValueError('Strength must be between 0 and 1')
    if not math.isfinite(parameters['cfg']) or parameters['cfg'] < 0:
        raise ValueError('CFG must be finite and nonnegative')
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Timeout must be finite and positive')
    return parameters


def generate(settings, name, frame, prompt, seed=None, timeout=1800, **overrides):
    if not settings.model.get('enabled', True):
        raise ValueError(f'Model {settings.model_name} is not enabled; its workflow is deferred')
    if settings.model['type'] != 'image-to-image':
        raise ValueError('This milestone supports image-to-image generation only')
    project = project_path(settings, name)
    if not (project / 'project.yaml').is_file():
        raise ValueError(f'Project does not exist: {name}')
    frame = Path(frame).expanduser().resolve(strict=True)
    if frame.suffix.lower() != '.png':
        raise ValueError('Use a PNG input frame')
    parameters = generation_parameters(settings, prompt, seed, timeout, overrides)
    job_id = uuid.uuid4().hex
    parameters.update(image=frame.name, output_prefix=f'ai-video-remake/{name}/{job_id}')
    graph = render_workflow(settings, parameters)  # validate before contacting the backend
    job = project / 'generations' / job_id
    job.mkdir()
    metadata = {'job_id': job_id, 'status': 'created', 'created_at': now(),
                'profile': settings.profile_name, 'runtime': settings.profile,
                'model': settings.model_name, 'model_config': settings.model,
                'comfy_url': settings.comfy_url, 'input_frame': str(frame),
                'input_sha256': hashlib.sha256(frame.read_bytes()).hexdigest(),
                'parameters': parameters, 'workflow': graph}
    provenance = frame.with_suffix('.yaml')
    if provenance.exists():
        metadata['frame_provenance'] = yaml.safe_load(provenance.read_text())
    record = job / 'job.yaml'
    write_yaml(record, metadata)
    try:
        with ComfyClient(settings.comfy_url) as client:
            parameters['image'] = client.upload(frame)
            graph = render_workflow(settings, parameters)
            metadata['workflow'] = graph
            metadata['status'] = 'submitting'
            write_yaml(record, metadata)
            metadata['prompt_id'] = client.submit(graph)
            metadata['status'] = 'queued'
            write_yaml(record, metadata)
            history = client.wait(metadata['prompt_id'], timeout=timeout)
            metadata['history'] = history
            descriptors = [item for node in settings.model['output_nodes']
                           for item in history.get('outputs', {}).get(str(node), {}).get('images', [])
                           if item.get('type') == 'output']
            if not descriptors:
                raise RuntimeError('Workflow completed without saved output images')
            metadata['outputs'] = []
            for index, descriptor in enumerate(descriptors):
                suffix = Path(descriptor['filename']).suffix.lower()
                if suffix not in ('.png', '.jpg', '.jpeg', '.webp'):
                    raise RuntimeError(f'Unexpected output image format: {suffix}')
                output = job / f'image-{index:03d}{suffix}'
                output.write_bytes(client.download(descriptor))
                metadata['outputs'].append(output.name)
            metadata.update(status='completed', completed_at=now())
            write_yaml(record, metadata)
            for filename in metadata['outputs']:
                write_yaml((job / filename).with_suffix('.yaml'), metadata)
    except (Exception, KeyboardInterrupt) as error:
        metadata.update(status='unknown' if isinstance(error, (TimeoutError, KeyboardInterrupt)) else 'failed',
                        error=str(error), updated_at=now())
        write_yaml(record, metadata)
        raise
    return job
