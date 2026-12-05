"""Opt-in, mask-constrained spatial processing of verified still-image repairs."""
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from errno import EEXIST, ENOTEMPTY
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np
import yaml
from PIL import Image

from .inpaint import validate_output
from .jobs import resolve_project
from .masks import read_source, validate_mask
from .regions import blending_mask

VERSION = '1'
TEMPORAL_METHODS = ('temporal-blend', 'temporal-color')
TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,39}')
DEFAULTS = {
    'color-luma': dict(strength=.7, boundary_width=4, min_context_pixels=12, max_shift=24),
    'color-chroma': dict(strength=.8, boundary_width=4, min_context_pixels=12, max_shift=45),
    'edge-blend': dict(strength=.75, boundary_width=4, min_context_pixels=12),
    'feather': dict(boundary_width=6),
    'poisson': dict(strength=.9, boundary_width=2, min_context_pixels=12, max_shift=50, iterations=180, screening=.025),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate_config(method, settings):
    if method not in DEFAULTS:
        raise ValueError(f'Unknown postprocessing method: {method}')
    if not isinstance(settings, dict) or settings.keys() - DEFAULTS[method].keys():
        raise ValueError(f'Invalid configuration for {method}')
    result = {**DEFAULTS[method], **settings}
    for key, value in result.items():
        if key in ('boundary_width', 'min_context_pixels', 'iterations'):
            upper = {'boundary_width': 128, 'min_context_pixels': 100_000, 'iterations': 2000}[key]
            valid = type(value) is int and 1 <= value <= upper
        else:
            upper = {'strength': 1, 'max_shift': 128, 'screening': 1}[key]
            valid = type(value) in (int, float) and math.isfinite(value) and 0 <= value <= upper
        if not valid:
            raise ValueError(f'Out-of-range parameter {key} for {method}')
    return result


def load_methods(config_path=None, selected=None):
    payload = yaml.safe_load(config_path.read_text()) if config_path and config_path.is_file() else {}
    if not isinstance(payload, dict) or payload.keys() - {'methods'} or not isinstance(payload.get('methods', {}), dict):
        raise ValueError('Postprocessing configuration needs a methods mapping')
    configured = payload.get('methods', {})
    for name, parameters in configured.items():
        validate_config(name, parameters)
    methods = list(DEFAULTS) if selected is None else selected
    return {name: validate_config(name, configured.get(name, {})) for name in methods}


def reference_context(mask, width, minimum):
    if mask.all():
        return None
    distance, labels = cv2.distanceTransformWithLabels(mask.astype(np.uint8), cv2.DIST_L2, 5,
                                                        labelType=cv2.DIST_LABEL_PIXEL)
    boundary = mask & (distance <= width)
    paired = labels[boundary]
    # Sample each known boundary pixel once for the color-statistics fit.
    distinct, samples = np.unique(paired, return_index=True)
    if len(distinct) < minimum:
        return None
    yy, xx = np.where(~mask)
    lookup_y, lookup_x = np.empty(labels.max()+1, np.int32), np.empty(labels.max()+1, np.int32)
    outside_labels = labels[yy, xx]
    lookup_y[outside_labels], lookup_x[outside_labels] = yy, xx
    return distance, boundary, samples, lookup_y[labels], lookup_x[labels], int(len(distinct))


def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32)/255, cv2.COLOR_RGB2Lab)


def rgb(image):
    clipped = image.copy()
    clipped[..., 0] = np.clip(clipped[..., 0], 0, 100)
    return np.rint(np.clip(cv2.cvtColor(clipped, cv2.COLOR_Lab2RGB), 0, 1)*255).astype(np.uint8)


def color_adjust(method, repaired, known, boundary, samples, config):
    residual = known[boundary][samples] - repaired[boundary][samples]
    shift = np.clip(np.median(residual, axis=0), -config['max_shift'], config['max_shift']) * config['strength']
    if method == 'color-luma':
        shift[1:] = 0
    else:
        shift[0] = 0
    return repaired + shift, {'lab_shift': shift.tolist()}


def edge_blend(repaired, known, distances, config):
    weight = config['strength'] * np.clip(1 - (distances - 1)/config['boundary_width'], 0, 1)
    return repaired + (known - repaired) * weight[..., None], {}


def poisson(repaired, known, boundary, mask, config):
    # A harmonic correction preserves the repair's interior gradient guidance.
    # Fix its values on the inner mask band using only valid source neighbors.
    ys, xs = np.where(mask)
    window = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
    area, fixed = mask[window], boundary[window]
    interior = area & ~fixed
    difference = known[window] - repaired[window]
    correction = np.zeros_like(difference)
    correction[fixed] = config['strength'] * np.clip(difference[fixed], -config['max_shift'], config['max_shift'])
    iterations = config['iterations'] if interior.any() else 0
    kernel = np.array([[0,1,0], [1,0,1], [0,1,0]], np.float32) / (4 + config['screening'])
    for _ in range(iterations):
        candidates = cv2.filter2D(correction, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
        correction[interior] = candidates[interior]
    result = repaired.copy()
    result[window] += correction
    return result, {'iterations_used': iterations, 'interior_pixels': int(np.count_nonzero(interior))}


def run_method(method, source, baseline, approved, settings=None):
    config = validate_config(method, {} if settings is None else settings)
    if approved.mode != 'L' or approved.size != source.size or any(approved.histogram()[1:255]):
        raise ValueError('Postprocessing requires a source-sized binary mask')
    validate_output(source, approved, baseline)
    if not approved.getbbox():
        return baseline.copy(), {'state': 'empty-mask', 'configuration': config}
    if method == 'feather':
        candidate = Image.composite(baseline, source, blending_mask(approved, config['boundary_width']))
        details = {'role': 'existing feathering comparator', 'uses_damaged_pixels': True}
    else:
        mask = np.asarray(approved) == 255
        context = reference_context(mask, config['boundary_width'], config['min_context_pixels'])
        if context is None:
            return baseline.copy(), {'state': 'insufficient-context', 'configuration': config}
        distance, boundary, samples, iy, ix, count = context
        repaired = lab(np.asarray(baseline.convert('RGB')))
        # The only source values selected are outside the approved mask.
        known = lab(np.asarray(source.convert('RGB')))[iy, ix]
        if method.startswith('color-'):
            result, details = color_adjust(method, repaired, known, boundary, samples, config)
        elif method == 'edge-blend':
            result, details = edge_blend(repaired, known, distance, config)
        else:
            result, details = poisson(repaired, known, boundary, mask, config)
        candidate = Image.fromarray(rgb(result))
        if source.mode == 'RGBA':
            candidate.putalpha(source.getchannel('A'))
        details.update(trusted_context_pixels=count, uses_damaged_pixels=False)
    output = Image.composite(candidate, source, approved)
    validate_output(source, approved, output)
    return output, {'state': 'completed', 'configuration': config, **details}


@dataclass(frozen=True)
class JobInputs:
    job: Path
    source: Image.Image
    baseline: Image.Image
    mask: Image.Image
    hashes: dict
    approved_snapshot_sha256: str


def checked_path(path):
    if path.absolute() != path.resolve():
        raise ValueError(f'Unsafe postprocessing artifact: {path}')
    return path


def read_job(job, expected_baseline=None):
    checked_path(job)
    metadata = yaml.safe_load(checked_path(job/'job.yaml').read_text())
    status = metadata.get('status')
    if status not in ('completed', 'skipped') or not metadata.get('outside_mask_verified'):
        raise ValueError('Postprocessing requires a completed verified still-image job')
    source_data = Path(metadata['input_frame']).read_bytes()
    mask_data = checked_path(job/'mask.png').read_bytes()
    generated = checked_path(job/'image-000.png').read_bytes()
    hashes = {'source_sha256': sha(source_data), 'mask_sha256': sha(mask_data), 'baseline_sha256': sha(generated)}
    if (hashes['source_sha256'] != metadata['input_sha256']
            or hashes['mask_sha256'] != metadata['mask']['snapshot_sha256']
            or (expected_baseline and hashes['baseline_sha256'] != expected_baseline)):
        raise ValueError('Verified repair source, mask, or baseline identity changed')
    source, baseline = read_source(source_data), read_source(generated)
    mask = validate_mask(BytesIO(mask_data), source.size)
    validate_output(source, mask, baseline)
    if bool(mask.getbbox()) != (status == 'completed'):
        raise ValueError('Verified repair receipt disagrees with its approved mask')
    return JobInputs(job, source, baseline, mask, hashes, metadata.get('approved_snapshot_sha256'))


def variant_parts(selector):
    pieces = selector.split('/')
    if len(pieces) != 2 or not all(TOKEN.fullmatch(item) for item in pieces) or pieces[1] not in (*DEFAULTS, *TEMPORAL_METHODS):
        raise ValueError('Variant must have the form suite/method with a known method')
    return pieces


def variant_directory(job, selector):
    suite, method = variant_parts(selector)
    return checked_path(job/'postprocess'/suite/method)


def verify_variant(inputs, selector):
    directory = variant_directory(inputs.job, selector)
    receipt_path = checked_path(directory/'variant.json')
    result = json.loads(receipt_path.read_text())
    if not isinstance(result, dict):
        raise ValueError('Invalid postprocessing variant receipt')
    output = checked_path(directory/'image.png')
    payload = output.read_bytes()
    suite, method = variant_parts(selector)
    if (result.get('schema') != 1 or result.get('inputs') != inputs.hashes or sha(payload) != result.get('output_sha256')
            or result.get('method') != method or result.get('suite') != suite
            or result.get('version') != VERSION or not result.get('outside_mask_verified')):
        raise ValueError('Postprocessing variant identity changed')
    if method in TEMPORAL_METHODS:
        from .temporal_repair import options

        context = result.get('context', {})
        target = context.get('target', {})
        if (target.get('frame_sha256') != inputs.hashes['source_sha256']
                or target.get('mask_sha256') != inputs.hashes['mask_sha256']
                or not isinstance(context.get('neighbors'), list)):
            raise ValueError('Temporal variant provenance disagrees with its saved repair')
        configuration = asdict(options(result.get('configuration')))
        confidence = checked_path(directory/'confidence.png')
        if sha(confidence.read_bytes()) != result.get('confidence_sha256'):
            raise ValueError('Temporal confidence artifact identity changed')
    else:
        configuration = validate_config(method, result.get('configuration'))
    if configuration != result['configuration']:
        raise ValueError('Postprocessing variant configuration changed')
    validate_output(inputs.source, inputs.mask, read_source(payload))
    return result, output, receipt_path


def reuse(inputs, selector, config):
    result, output, receipt = verify_variant(inputs, selector)
    if result['configuration'] != config:
        raise ValueError('Postprocessing settings changed. Choose a new suite name.')
    return {**result, 'path': str(output), 'receipt': str(receipt), 'reused': True}


def publish(inputs, suite, method, settings):
    selector = f'{suite}/{method}'
    directory = variant_directory(inputs.job, selector)
    config = validate_config(method, settings)
    if not inputs.mask.getbbox():
        return {'method': method, 'state': 'empty-mask', 'saved': False}
    if directory.exists():
        return reuse(inputs, selector, config)
    start = monotonic()
    image, evaluation = run_method(method, inputs.source, inputs.baseline, inputs.mask, config)
    duration = monotonic() - start
    return save_variant(inputs, suite, method, config, image, evaluation, duration)


def save_variant(inputs, suite, method, config, image, evaluation, duration, confidence=None):
    selector = f'{suite}/{method}'
    directory = variant_directory(inputs.job, selector)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix='.postprocess-') as temporary:
        stage = Path(temporary) / 'publish'
        stage.mkdir()
        output = stage/'image.png'
        image.save(output, format='PNG', icc_profile=inputs.source.info.get('icc_profile'))
        payload = output.read_bytes()
        validate_output(inputs.source, inputs.mask, read_source(payload))
        result = {'schema': 1, 'version': VERSION, 'method': method, 'suite': suite,
                  **evaluation, 'inputs': inputs.hashes, 'output_sha256': sha(payload),
                  'outside_mask_verified': True, 'processing_seconds': round(duration, 7)}
        if confidence is not None:
            confidence.save(stage/'confidence.png', format='PNG')
            result['confidence_sha256'] = sha((stage/'confidence.png').read_bytes())
        (stage/'variant.json').write_text(json.dumps(result, indent=2))
        try:
            stage.rename(directory)
        except OSError as error:
            if error.errno not in (EEXIST, ENOTEMPTY):
                raise
            existing = reuse(inputs, selector, config)
            if 'context' in evaluation and existing.get('context') != evaluation['context']:
                raise ValueError('Temporal inputs changed. Choose a new suite name.')
            return existing
    return {**result, 'path': str(directory/'image.png'), 'receipt': str(directory/'variant.json'), 'reused': False}


def project_job(projects, project, job_id):
    if not re.fullmatch('[0-9a-f]{32}', job_id):
        raise ValueError('Expected a still-image repair job ID')
    return checked_path(resolve_project(projects, project)/'inpainting'/job_id)
