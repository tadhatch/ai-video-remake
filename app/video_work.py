"""Resumable extraction, frame mask analysis, and inference-free workload estimates."""
import hashlib
import json
from shutil import disk_usage
from dataclasses import asdict
from io import BytesIO
from statistics import median
from struct import unpack
from time import monotonic

import yaml
from PIL import Image

from .jobs import write_yaml
from .mask_cache import MaskCache, normalized_json
from .masks import MaskSource, acquire_mask, validate_mask
from .regions import describe_plan, plan_regions
from .video_manifest import atomic_bytes
from .video_media import check_stamp, decode_frames, digest


def size_of(row):
    return row['width'], row['height']


def extraction_layout(manifest):
    return manifest.metadata.get('extraction_layout', {'pixel_format': 'rgb24', 'bit_depth': 8, 'channels': 3})


def storage(manifest, selection=None):
    clause, params = manifest.select(selection)
    total, recorded, pixels, recorded_pixels = manifest.db.execute(
        f"""SELECT count(*),
        coalesce(sum(CASE WHEN extraction_status='extracted' THEN frame_bytes ELSE 0 END), 0),
        coalesce(sum(width*height), 0),
        coalesce(sum(CASE WHEN extraction_status='extracted' THEN width*height ELSE 0 END), 0)
        FROM frames WHERE {clause}""", params).fetchone()
    remaining_pixels = pixels - recorded_pixels
    layout = extraction_layout(manifest)
    pixel_bytes = layout['channels'] * (layout['bit_depth'] // 8)
    mask_bytes = 0
    for row in manifest.db.execute(f'SELECT mask_path FROM frames WHERE {clause} AND mask_path IS NOT NULL', params):
        try:
            mask_bytes += manifest.artifact(row['mask_path']).stat().st_size
        except FileNotFoundError:
            continue
    return {'selected_frames': total, 'recorded_png_bytes': recorded, 'raw_rgb_reference_bytes': pixels * pixel_bytes,
            'frame_pixel_format': layout['pixel_format'],
            'available_storage_bytes': disk_usage(manifest.directory).free,
            'observed_active_mask_bytes': mask_bytes, 'raw_mask_reference_bytes': pixels,
            'estimated_remaining_png_bytes': round(remaining_pixels * recorded / recorded_pixels)
            if recorded_pixels else remaining_pixels * pixel_bytes,
            'estimate_basis': 'observed PNG bytes per extracted pixel' if recorded_pixels else 'raw RGB(A) proxy'}


def valid_frame(manifest, row):
    if not row['frame_path']:
        return False
    try:
        path = manifest.artifact(row['frame_path'])
        return path.stat().st_size == row['frame_bytes'] and digest(path) == row['frame_sha256']
    except OSError:
        return False


def batches(indices):
    groups = 0
    batch = []
    for index in indices:
        if not batch or batch[-1] + 1 != index:
            if groups == 512:
                yield batch
                batch, groups = [], 0
            groups += 1
        batch.append(index)
    if batch:
        yield batch


def save_sidecar(manifest, row, base, sha):
    sidecar = manifest.artifact(f'frames/{row["frame_id"]}.yaml')
    write_yaml(sidecar, {'frame_id': row['frame_id'], 'frame_index': row['frame_index'],
                        'pts': row['pts'], 'time_base': [base.numerator, base.denominator],
                        'frame_sha256': sha})


def save_frame(manifest, row, data, base, layout):
    with Image.open(BytesIO(data)) as frame:
        bit_depth, color = unpack('BB', data[24:26])
        expected_color = 6 if layout['channels'] == 4 else 2
        if (frame.format != 'PNG' or frame.size != size_of(row) or frame.n_frames != 1
                or (bit_depth, color) != (layout['bit_depth'], expected_color)):
            raise ValueError(f'Frame {row["frame_index"]} decoded to an unexpected PNG layout')
        frame.verify()
    relative = f'frames/{row["frame_id"]}.png'
    location = manifest.artifact(relative)
    location.parent.mkdir(exist_ok=True)
    sha = hashlib.sha256(data).hexdigest()
    atomic_bytes(location, data)
    save_sidecar(manifest, row, base, sha)
    changed = row['frame_sha256'] != sha
    reset = {'analysis_status': 'pending', 'analysis_error': None, 'analysis_identity': None, 'analysis_run': None,
             'mask_result': None, 'mask_cache': None, 'mask_coverage': None, 'mask_path': None,
             'mask_sha256': None, 'repair_status': 'pending', 'skip_reason': None,
             'output_path': None, 'output_sha256': None, 'repair_key': None,
             'repair_error': None, 'repair_attempt_id': None} if changed else {}
    manifest.update(row['frame_index'], extraction_status='extracted', extraction_error=None,
                    frame_path=relative, frame_sha256=sha, frame_bytes=len(data), **reset)


def extract(manifest, source, stamp, selection):
    start = monotonic()
    missing, reused, written = [], 0, 0
    base = manifest.time_base
    layout = extraction_layout(manifest)
    dimensions = manifest.db.execute('SELECT DISTINCT width, height FROM frames LIMIT 2').fetchall()
    if len(dimensions) != 1:
        raise ValueError('Extraction requires a video stream with constant coded dimensions')
    for row in manifest.rows(selection):
        if valid_frame(manifest, row):
            reused += 1
            if not manifest.artifact(f'frames/{row["frame_id"]}.yaml').is_file():
                save_sidecar(manifest, row, base, row['frame_sha256'])
            if row['extraction_status'] != 'extracted':
                manifest.update(row['frame_index'], extraction_status='extracted', extraction_error=None)
            continue
        missing.append(row['frame_index'])
        if row['frame_path']:
            manifest.update(row['frame_index'], extraction_status='pending')
    stream = manifest.metadata['video']['index']
    try:
        for batch in batches(missing):
            frames = decode_frames(source, stream, batch, layout['pixel_format'])
            try:
                for index, data in frames:
                    check_stamp(source, stamp)
                    row = next(manifest.rows({'kind': 'frame', 'start': index}))
                    save_frame(manifest, row, data, base, layout)
                    written += 1
            finally:
                frames.close()
        check_stamp(source, stamp)
    except Exception as error:
        if written < len(missing):
            manifest.update(missing[written], extraction_status='failed', extraction_error=str(error))
        raise
    finally:
        stats = {'written': written, 'reused': reused, 'elapsed_seconds': monotonic() - start}
        manifest.set_setting('last_extraction', stats)
    return stats


def analysis_identity(provider, identity, cache_key):
    return normalized_json({'provider': provider.name, 'version': provider.version,
                            'configuration': getattr(provider, 'configuration', {}),
                            'source_sha256': identity.identifier, 'cache_key': cache_key})


def valid_snapshot(manifest, row):
    if not row['mask_path']:
        return False
    try:
        return digest(manifest.artifact(row['mask_path'])) == row['mask_sha256']
    except OSError:
        return False


def analyze(manifest, selection, provider, masks, cache_root, cache_mode, enabled=True, operation_id=None):
    cache = MaskCache(cache_root)
    base = manifest.time_base
    measured = {'written': 0, 'reused': 0}
    for row in manifest.rows(selection):
        if row['extraction_status'] != 'extracted':
            continue
        frame = manifest.artifact(row['frame_path'])
        manual = masks / f'{row["frame_id"]}.png' if masks is not None else None
        identity = MaskSource(frame, row['frame_sha256'], size_of(row), row['frame_index'],
                              row['pts'], (base.numerator, base.denominator))
        key = cache.key(provider, identity, manual)
        signature = analysis_identity(provider, identity, key)
        already_refreshed = operation_id is not None and row['analysis_run'] == operation_id
        if ((cache_mode != 'refresh' or already_refreshed) and row['analysis_identity'] == signature
                and row['analysis_status'] in ('valid', 'empty', 'review_required')
                and valid_snapshot(manifest, row)):
            measured['reused'] += 1
            continue
        if cache_mode != 'bypass' and (enabled or cache_mode == 'refresh'):
            result, mask, cache_info = cache.acquire(provider, identity, manual, cache_mode)
        else:
            result, mask = acquire_mask(provider, identity, manual)
            cache_info = {'status': 'bypass' if cache_mode == 'bypass' else 'disabled', 'key': None}
        relative, sha = None, None
        if mask is not None and result.status in ('valid', 'empty', 'review_required'):
            buffer = BytesIO()
            mask.save(buffer, format='PNG')
            data = buffer.getvalue()
            sha = hashlib.sha256(data).hexdigest()
            relative = f'masks/{row["frame_id"]}-{sha}.png'
            location = manifest.artifact(relative)
            location.parent.mkdir(exist_ok=True)
            if not location.is_file() or digest(location) != sha:
                atomic_bytes(location, data)
        repair = {'valid': 'ready', 'empty': 'skipped', 'review_required': 'blocked',
                  'invalid': 'blocked', 'provider_failed': 'blocked'}[result.status]
        same_approval = (result.status == 'valid' and row['analysis_status'] == 'valid'
                         and row['mask_sha256'] == sha and row['analysis_identity'] == signature)
        output = row['frame_path'] if result.status == 'empty' else None
        repair_updates = {} if same_approval else {
            'repair_status': repair, 'skip_reason': 'empty_mask' if result.status == 'empty' else None,
            'output_path': str(manifest.artifact(output).relative_to(manifest.directory.parent.parent))
            if output else None, 'output_sha256': row['frame_sha256'] if output else None,
            'repair_key': None, 'repair_attempt_id': None, 'repair_error': None}
        manifest.update(row['frame_index'], analysis_status=result.status, analysis_error=result.diagnostic,
                        analysis_identity=signature, analysis_run=operation_id, mask_result=json.dumps(asdict(result)),
                        mask_cache=json.dumps(cache_info), mask_coverage=result.coverage_percentage,
                        mask_path=relative, mask_sha256=sha, **repair_updates)
        measured['written'] += 1
    return measured


def benchmark_rate(path):
    path = path.expanduser().resolve(strict=True)
    manifest = yaml.safe_load(path.read_text())
    project = path.parent.parent.parent
    rates = []
    for case in manifest['cases']:
        attempts = manifest['results'].get(case['id'], [])
        if not attempts or attempts[-1]['status'] != 'completed' or attempts[-1]['timing'] != 'warm sequence':
            continue
        record = yaml.safe_load((project / attempts[-1]['job'] / 'job.yaml').read_text())
        for request, region in zip(record.get('requests', []), case['plan']['regions']):
            if request.get('status') == 'completed':
                rates.append(request['elapsed_seconds'] / (region['width'] * region['height']))
    if not rates:
        raise ValueError('Benchmark has no completed warm inference requests')
    return {'sample_count': len(rates), 'median_seconds_per_pixel': median(rates),
            'benchmark': str(path), 'basis': 'warm request wall time divided by inference pixels'}


def frame_status(manifest):
    counts = dict.fromkeys(('pending', 'valid', 'empty', 'review_required', 'invalid', 'provider_failed'), 0)
    for key, count in manifest.db.execute('SELECT analysis_status, count(*) FROM frames GROUP BY analysis_status'):
        counts[key] = count
    extracted = dict(manifest.db.execute('SELECT extraction_status, count(*) FROM frames GROUP BY extraction_status'))
    failed = manifest.db.execute(
        "SELECT count(*) FROM frames WHERE extraction_status='failed' OR analysis_status IN "
        "('invalid', 'provider_failed')").fetchone()[0]
    return {'total_frames': sum(counts.values()), 'analyzed_frames': sum(counts.values()) - counts['pending'],
            'successful_analysis_frames': counts['valid'] + counts['empty'], 'pending_analysis_frames': counts['pending'],
            'requires_repair': counts['valid'], 'eligible_for_skipping': counts['empty'],
            'requires_review': counts['review_required'], 'failed_frames': failed,
            'analysis_status': counts, 'extraction_status': extracted,
            'last_extraction': manifest.setting('last_extraction')}


def workload(manifest, options, dimensions, limits, benchmark=None):
    limits.check(*dimensions)
    requests, pixels, unresolved = 0, 0, 0
    for row in manifest.db.execute("SELECT * FROM frames WHERE analysis_status='valid'"):
        if row['extraction_status'] != 'extracted' or not valid_frame(manifest, row) or not valid_snapshot(manifest, row):
            unresolved += 1
            continue
        mask = validate_mask(manifest.artifact(row['mask_path']), size_of(row))
        components, regions = plan_regions(mask, *dimensions, options, limits)
        result = describe_plan(components, regions, row['mask_coverage'], options.strategy)
        requests += result['inference_requests']
        pixels += result['estimated_inference_pixels']
    return {**frame_status(manifest),
            'unresolved_repair_inputs': unresolved, 'estimated_inference_requests': requests,
            'estimated_inference_pixels': pixels, 'estimated_execution_seconds':
                round(pixels * benchmark['median_seconds_per_pixel'], 3) if benchmark else None,
            'execution_estimate_basis': benchmark, 'planning_geometry': {**asdict(options), 'dimensions': dimensions,
                                                                          'alignment': limits.multiple},
            'storage': storage(manifest)}
