"""Read immutable video outcomes and publish independent temporal diagnostics."""
import heapq
import json
import subprocess
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryFile
from time import monotonic

import numpy as np
import yaml
from PIL import Image

from . import assembly_media
from .temporal_metrics import Sample, analysis_size, measure_pair, reduce_sample
from .video_assembly import read_receipt, verify_published
from .video_manifest import atomic_bytes
from .video_media import digest, frame_inventory
from .video_repair import project_file
from .video_work import valid_frame


def rgb(path, size):
    with Image.open(path) as image:
        if image.size != size:
            raise ValueError(f'Unexpected diagnostic input dimensions: {path}')
        return np.asarray(image.convert('RGB'))


def binary_mask(path, size):
    if path is None:
        return np.zeros(size[::-1], dtype=bool)
    with Image.open(path) as image:
        if image.size != size:
            raise ValueError(f'Mask dimensions differ from frame: {path}')
        data = np.asarray(image.convert('L'))
        if np.any((data != 0) & (data != 255)):
            raise ValueError(f'Diagnostic mask is not binary: {path}')
        return data != 0


def decode_rgb(path, index, size, count):
    length = size[0] * size[1] * 3
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-noautorotate', '-i', str(path), '-map', f'0:{index}',
               '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24', '-threads:v', '1', '-f', 'rawvideo', 'pipe:1']
    with TemporaryFile() as errors, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as process:
        try:
            for frame in range(count):
                data = process.stdout.read(length)
                if len(data) != length:
                    raise ValueError(f'Lossless input ended at diagnostic frame {frame}')
                yield np.frombuffer(data, dtype=np.uint8).reshape(size[1], size[0], 3)
            if process.stdout.read(1) or process.wait() != 0:
                raise ValueError('Could not verify the decoded frame count')
        finally:
            if process.poll() is None:
                process.kill()


def controlled_inputs(manifest, control):
    control = control.resolve(strict=True)
    receipt = json.loads(control.read_text())
    if receipt.get('kind') != 'simulated temporal defects':
        raise ValueError('Control receipt must identify simulated temporal defects')
    if manifest.metadata['sha256'] != receipt['original_sha256']:
        raise ValueError('Control source does not match the video inventory')
    candidate = control.parent / receipt['candidate']
    if digest(candidate) != receipt['candidate_sha256']:
        raise ValueError('Control candidate identity changed')
    truth = control.parent / receipt['truth_frames']
    masks = control.parent / receipt['masks']
    repaired = set(receipt['simulated_repairs'])
    frames = []
    for row in manifest.rows():
        if not valid_frame(manifest, row):
            raise ValueError('Extract the original control frames before analysis')
        mask = masks / f'{row["frame_id"]}.png'
        if digest(mask) != receipt['frame_hashes'][row['frame_id']]['mask']:
            raise ValueError('Control mask identity changed')
        reference = truth / f'{row["frame_id"]}.png'
        if digest(reference) != receipt['frame_hashes'][row['frame_id']]['ground_truth']:
            raise ValueError('Control ground-truth identity changed')
        frames.append({'index': row['frame_index'], 'pts': str(row['pts']*manifest.time_base),
                       'original': str(manifest.artifact(row['frame_path'])), 'original_sha256': row['frame_sha256'],
                       'state': 'completed' if row['frame_index'] in repaired else 'original',
                       'mask': mask, 'mask_sha256': digest(mask)})
    return candidate, frames, truth, {'kind': receipt['kind'], 'control_receipt': str(control),
                                      'candidate_sha256': receipt['candidate_sha256'],
                                      'control_preview': str(control.parent / receipt['preview']) if receipt.get('preview') else None,
                                      'ground_truth_preview': str(control.parent / receipt['truth_preview'])
                                      if receipt.get('truth_preview') else None,
                                      'stationary_camera_frames': receipt.get('stationary_camera_frames',
                                                                             receipt.get('static_lighting_frames', [])),
                                      'injected_events': receipt.get('injected_events', {}),
                                      'expected_cut_frames': receipt.get('scene_cuts', [])}


def master_inputs(manifest, master):
    record = read_receipt(manifest, master)
    if (record is None or record['profile'] != 'master'
            or record['verification']['lossless_frames_verified'] is None):
        raise ValueError('Temporal analysis requires a published verified FFV1 master')
    verified = verify_published(manifest, master)
    frames = record['plan']['frames']
    for frame in frames:
        if frame['state'] != 'completed':
            continue
        selected = Path(frame['selected'])
        project = manifest.directory.parent.parent
        selected = project_file(manifest, str(selected.relative_to(project)))
        variant = frame.get('variant_receipt')
        job = Path(variant).parents[3] if variant else selected.parent
        receipt_path = project_file(manifest, str((job/'job.yaml').relative_to(project)))
        receipt = yaml.safe_load(receipt_path.read_text())
        if (receipt['input_sha256'] != frame['original_sha256']
                or receipt['status'] != 'completed' or not receipt['outside_mask_verified']):
            raise ValueError(f'Still-image receipt disagrees with assembled frame {frame["index"]}')
        mask = project_file(manifest, str((job/'mask.png').relative_to(project)))
        if digest(mask) != receipt['mask']['snapshot_sha256']:
            raise ValueError(f'Approved mask snapshot changed for frame {frame["index"]}')
        frame.update(mask=mask, mask_sha256=receipt['mask']['snapshot_sha256'])
    return Path(record['output']), frames, {'kind': 'verified lossless assembly', 'assembly_receipt': record['receipt'],
                                             'candidate_sha256': record['output_sha256'],
                                             'verified_lossless_frames': verified['lossless_frames_verified']}


def video_sequence(path, frames, size):
    video = next(stream for stream in assembly_media.media_info(path)['streams'] if stream['codec_type'] == 'video')
    if video['codec_name'] != 'ffv1' or (video['width'], video['height']) != size:
        raise ValueError('Diagnostics require a dimension-matched FFV1 candidate')
    inventory = list(frame_inventory(path, video))
    if len(inventory) != len(frames):
        raise ValueError('Diagnostic candidate frame count differs from the reference sequence')
    scale = Fraction(video['time_base'])
    first = Fraction(frames[0]['pts'])
    tolerance = scale + Fraction(1, 1_000_000)
    if any(abs((item[1] - inventory[0][1]) * scale - (Fraction(frame['pts']) - first)) > tolerance
           for item, frame in zip(inventory, frames)):
        raise ValueError('Diagnostic candidate timestamps differ from the original sequence')
    return decode_rgb(path, video['index'], size, len(frames))


def transition_assets(directory, previous, current, picture):
    ys, xs = np.nonzero(picture['region'])
    left, top = max(0, xs.min()-16), max(0, ys.min()-16)
    right, bottom = min(current.mask.shape[1], xs.max()+17), min(current.mask.shape[0], ys.max()+17)
    crop = np.s_[top:bottom, left:right]
    output = []
    groups = [('Original before', previous.original), ('Original after', current.original),
              ('Output before', previous.assembled), ('Output after', current.assembled)]
    if previous.truth is not None:
        groups += [('Ground truth before', previous.truth), ('Ground truth after', current.truth)]
    raw = np.clip(picture['raw_heat'].mean(axis=2) * 3, 0, 255).astype(np.uint8)
    groups.append(('Raw temporal error ×3', raw))
    if picture['motion_heat'] is not None:
        motion = np.clip(picture['motion_heat'].mean(axis=2) * 3, 0, 255).astype(np.uint8)
        motion[~picture['valid']] = 0
        reliability = picture['valid'].astype(np.uint8)*255
        groups += [('Previous output aligned', picture['aligned']),
                   ('Motion-compensated error ×3', motion), ('Reliable motion pixels', reliability)]
    directory.mkdir(parents=True, exist_ok=True)
    for number, (label, array) in enumerate(groups):
        path = directory / f'pair-{current.index:09d}-{number}.png'
        buffer = BytesIO()
        image = Image.fromarray(array[crop])
        if max(image.size) <= 240:
            image = image.resize((image.width*2, image.height*2), Image.Resampling.NEAREST)
            label = f'{label} · 2×'
        image.save(buffer, format='PNG')
        atomic_bytes(path, buffer.getvalue())
        output.append({'label': label, 'file': f'images/{path.name}'})
    return output


def run_diagnostics(manifest, directory, options, *, master='master', truth=None, control=None, top=12):
    operation_started = monotonic()
    source, _ = manifest.verify_source()
    if control:
        candidate, frames, fixture_truth, provenance = controlled_inputs(manifest, control)
        truth = truth or fixture_truth
    else:
        candidate, frames, provenance = master_inputs(manifest, master)
    if not frames:
        raise ValueError('No diagnostic frames are available')
    size = manifest.metadata['video']['width'], manifest.metadata['video']['height']
    reduced = analysis_size(*size, options.edge)
    ledger, selections, truth_hashes = [], [], {}
    previous = None
    started = monotonic()
    decoded = video_sequence(candidate, frames, size)
    try:
        for frame, assembled in zip(frames, decoded):
            index = frame['index']
            original_path = Path(frame['original'])
            if digest(original_path) != frame['original_sha256']:
                raise ValueError(f'Original image identity changed at frame {index}')
            original = rgb(original_path, size)
            if frame.get('mask') and digest(Path(frame['mask'])) != frame['mask_sha256']:
                raise ValueError(f'Approved mask identity changed at frame {index}')
            mask = binary_mask(Path(frame['mask']) if frame.get('mask') else None, size)
            ground = truth / f'frame-{index:09d}.png' if truth else None
            if ground:
                truth_hashes[ground.name] = digest(ground)
            current = reduce_sample(Sample(index, Fraction(frame['pts']), frame['state'] == 'completed',
                                           original, assembled, mask, rgb(ground, size) if ground else None), reduced)
            if previous is not None:
                record, picture = measure_pair(previous, current, options)
                ledger.append(record)
                if record['score'] is not None and record['score'] > 0:
                    entry = (record['score'], index, record, previous, current, picture)
                    if len(selections) < top:
                        heapq.heappush(selections, entry)
                    elif entry[:2] > selections[0][:2]:
                        heapq.heapreplace(selections, entry)
            previous = current
        if next(decoded, None) is not None:
            raise ValueError('Candidate has extra frames')
    finally:
        decoded.close()
    measured = monotonic() - started
    if digest(candidate) != provenance['candidate_sha256'] or digest(source) != manifest.metadata['sha256']:
        raise ValueError('Diagnostic source or candidate changed during analysis')
    for name, expected in truth_hashes.items():
        if digest(truth / name) != expected:
            raise ValueError('Ground truth changed during analysis')
    ranks = []
    for score, _, record, previous, current, picture in sorted(selections, reverse=True):
        ranks.append({'frame_index': current.index, 'score': score,
                      'images': transition_assets(directory / 'images', previous, current, picture)})
    events = {}
    for row in sorted((row for row in ledger if row['score'] is not None and row['score'] > 0
                       and row['transition'] != 'original to original'), key=lambda row: row['score'], reverse=True):
        events.setdefault(row['suspect_index'], {'frame_index': row['suspect_index'], 'pts': row['suspect_pts'],
                                                 'peak_score': row['score'], 'transition_into': row['frame_index']})
    record = {'schema': 1, 'video': manifest.directory.name, 'frames': len(frames),
              'source_sha256': manifest.metadata['sha256'], 'candidate': str(candidate), **provenance,
              'ground_truth_directory': str(truth) if truth else None, 'ground_truth_frame_hashes': truth_hashes,
              'original_dimensions': size, 'analysis_dimensions': reduced, 'settings': asdict(options),
              'first_pts': frames[0]['pts'], 'last_pts': frames[-1]['pts'], 'time_base': str(manifest.time_base),
              'measured_seconds': round(measured, 4), 'total_seconds': round(monotonic()-operation_started, 4),
              'transition_counts': dict(Counter(row['transition'] for row in ledger)),
              'cut_pts': [row['pts'] for row in ledger if row['scene_cut']], 'ranked_frames': list(events.values()),
              'ranked_transitions': ranks, 'transitions': ledger}
    directory.mkdir(parents=True, exist_ok=True)
    atomic_bytes(directory / 'diagnostics.json', json.dumps(record, indent=2, allow_nan=False).encode())
    return record
