"""Offline native window plans over the existing video frame inventory."""
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from io import BytesIO

import cv2
import numpy as np

from .jobs import now
from .masks import read_source, validate_mask
from .temporal_metrics import MotionOptions, analysis_size, scene_scores
from .video_media import check_stamp

SCHEMA = 1
EXECUTION_STATES = ('planned', 'skipped', 'ready', 'running', 'completed', 'failed',
                    'blocked', 'uncertain', 'corrupt', 'reconciliation-required')
HISTORICAL_SECONDS = {33: 68.239, 81: 234.012}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def snapshot(manifest, detect_scenes):
    source, stamp = manifest.verify_source()
    frames, cuts, previous = [], {}, None
    options = MotionOptions()
    for row in manifest.rows():
        index = row['frame_index']
        size = row['width'], row['height']
        record = {key: row[key] for key in ('frame_id', 'pts', 'pts_origin', 'duration_ticks',
                                           'width', 'height', 'frame_path', 'frame_sha256', 'frame_bytes',
                                           'mask_path', 'mask_sha256', 'analysis_identity')}
        record.update(index=index, source_pts=str(row['pts'] * manifest.time_base),
                      mask_state='unknown', masked_pixels=None, mask_provenance=None)
        picture = None
        try:
            if row['extraction_status'] != 'extracted' or not row['frame_path']:
                raise ValueError('Extract the source PNG first')
            data = manifest.artifact(row['frame_path']).read_bytes()
            if hashlib.sha256(data).hexdigest() != row['frame_sha256'] or len(data) != row['frame_bytes']:
                raise ValueError('Extracted source PNG changed')
            picture = read_source(data)
            if picture.size != size:
                picture = None
                raise ValueError('Extracted PNG dimensions differ from the inventory')
            if row['analysis_status'] not in ('valid', 'empty') or not row['mask_path'] or not row['analysis_identity']:
                raise ValueError('Run video-analyze with an authoritative mask, including an explicit empty mask')
            result = json.loads(row['mask_result'] or '{}')
            if (result.get('source_identifier') != row['frame_sha256']
                    or result.get('source_dimensions') != list(size)
                    or result.get('status') != row['analysis_status']):
                raise ValueError('Mask analysis identity does not match the extracted frame')
            payload = manifest.artifact(row['mask_path']).read_bytes()
            if hashlib.sha256(payload).hexdigest() != row['mask_sha256']:
                raise ValueError('Authoritative mask SHA-256 changed')
            mask = validate_mask(BytesIO(payload), size)
            pixels = mask.histogram()[255]
            if (bool(pixels) != (row['analysis_status'] == 'valid')
                    or 100 * pixels / (size[0] * size[1]) != result.get('coverage_percentage')):
                raise ValueError('Authoritative mask coverage does not match the recorded analysis')
            record.update(mask_state='damaged' if pixels else 'clean', masked_pixels=pixels,
                          mask_provenance=result)
        except (ValueError, OSError) as error:
            record['mask_warning'] = str(error)
        if detect_scenes and picture is not None:
            reduced = cv2.resize(np.asarray(picture.convert('RGB')), analysis_size(*size, options.edge),
                                 interpolation=cv2.INTER_AREA)
            if previous is not None and previous.shape == reduced.shape:
                histogram, rgb = scene_scores(previous, reduced)
                votes = (histogram >= options.scene_histogram) + (rgb >= options.scene_rgb)
                if votes:
                    cuts[str(index)] = {
                        'decision': 'detected' if votes == 2 else 'ambiguous',
                        'confidence': 'both thresholds' if votes == 2 else 'one threshold',
                        'reason': 'Adjacent source RGB change and joint RGB histogram distance',
                        'histogram_distance': histogram, 'mean_rgb_change': rgb}
            previous = reduced
        else:
            previous = None
        frames.append(record)
    check_stamp(source, stamp)
    return manifest.metadata, frames, cuts


def check_settings(settings):
    length, overlap, stride = (settings[key] for key in ('length', 'overlap', 'stride'))
    if not 5 <= length <= 81 or length % 4 != 1:
        raise ValueError('Wan planning supports 4n+1 frames from 5 through 81')
    if not 0 <= overlap < length or stride != length - overlap:
        raise ValueError('Stride must equal window length minus overlap, with overlap in [0, length)')
    rate = Fraction(settings['fps'])
    if rate <= 0:
        raise ValueError('Model FPS must be positive')
    if any(edge < 16 or edge % 16 for edge in settings['dimensions']):
        raise ValueError('Wan model dimensions must be positive multiples of 16')
    if settings['steps'] < 1 or not 0 <= settings['seed'] < 2**64 or not settings['prompt'].strip():
        raise ValueError('Supply positive steps, an unsigned 64-bit seed, and a nonempty prompt')
    return rate


def ranges(start, end, frames, settings):
    length, stride = settings['length'], settings['stride']
    if settings['strategy'] == 'fixed':
        while start < end:
            stop = min(start + length, end)
            yield start, stop
            if stop == end:
                break
            start += stride
        return
    # Cover as many outstanding damaged frames as possible, then shift left
    # for context without sacrificing coverage. Clean spans need no window.
    outstanding = [i for i in range(start, end) if frames[i]['mask_state'] != 'clean']
    cursor = 0
    while cursor < len(outstanding):
        first = outstanding[cursor]
        cursor += 1
        while cursor < len(outstanding) and outstanding[cursor] < first + length:
            cursor += 1
        last = outstanding[cursor - 1]
        width = min(length, end - start)
        left = min(max(start, (first + last + 1 - width) // 2), end - width)
        yield left, left + width


def references(frames, start, end, low, high, explicit):
    # Consider nearby context and explicit selections. Keep candidates local
    # to this scene and limit review clutter on long sources.
    middle = (Fraction(frames[start]['source_pts']) + Fraction(frames[end - 1]['source_pts'])) / 2
    nearby = range(max(low, start - (end - start)), min(high, end + (end - start)))
    candidates = set(nearby) | {index for index in explicit if low <= index < high}
    candidates = (index for index in candidates if frames[index]['mask_state'] != 'unknown')
    ranked = sorted(candidates, key=lambda i: (i not in explicit, frames[i]['masked_pixels'] != 0,
                                               Fraction(frames[i]['masked_pixels'],
                                                        frames[i]['width'] * frames[i]['height']),
                                               abs(Fraction(frames[i]['source_pts']) - middle), i))
    return [{'source_index': i, 'explicit': i in explicit, 'source_sha256': frames[i]['frame_sha256'],
             'masked_pixels': frames[i]['masked_pixels'], 'distance_seconds': str(abs(
                 Fraction(frames[i]['source_pts']) -
                 middle)),
             'visibility': 'unverified', 'correspondence_confidence': None} for i in ranked[:max(8, sum(index in explicit for index in ranked))]]


def choose_owner(index, candidates, policy):
    def score(window):
        start, end = window['source_range']
        if policy == 'midpoint':
            return abs(2 * index - start - end + 1), start
        # Distance is measured to real-frame edges. Repeat-edge padding
        # contributes no context and must not improve a candidate's rank.
        return -min(index - start, end - 1 - index), start

    return min(candidates, key=score)


def make_plan(metadata, frames, detected, settings):
    rate = check_settings(settings)
    if not frames or [f['index'] for f in frames] != list(range(len(frames))):
        raise ValueError('Expected a nonempty contiguous source frame inventory')
    if len({(f['width'], f['height']) for f in frames}) != 1:
        raise ValueError('Changing source dimensions are unsupported')
    times = [Fraction(f['source_pts']) for f in frames]
    intervals = [right - left for left, right in zip(times, times[1:])]
    if any(delta <= 0 for delta in intervals):
        raise ValueError('Source presentation timestamps must strictly increase')
    base = Fraction(metadata['video']['time_base'])
    terminal = frames[-1]['duration_ticks']
    final_duration = terminal * base if terminal is not None and terminal > 0 else None
    warnings = []
    if final_duration is None:
        warnings.append('Final frame duration is unavailable. Resolve it before assembly.')
    timing_exact = (all(delta == 1 / rate for delta in intervals) and final_duration == 1 / rate)
    if not timing_exact:
        warnings.append('Model cadence differs from source PTS or holds. Identity-by-index is a planning candidate; '
                        'review temporal resampling before execution.')
    if any(f['pts_origin'] != 'pts' for f in frames):
        warnings.append('Some source timestamps use FFprobe best-effort timestamps.')
    if any(frames[i]['mask_state'] == 'unknown' for i in settings['references'] if 0 <= i < len(frames)):
        warnings.append('An explicit reference has unknown coverage or an invalid source PNG.')
    if any(f['mask_state'] == 'unknown' for f in frames):
        warnings.append('Missing or invalid masks or extracted PNGs. Inspect frame warnings before execution.')
    cuts = {int(index): dict(entry) for index, entry in detected.items()}
    enabled, ignored, explicit = map(set, (settings['cuts'], settings['ignore_cuts'], settings['references']))
    count = len(frames)
    if (not (enabled | ignored) <= set(range(1, count)) or not explicit <= set(range(count))
            or enabled & ignored):
        raise ValueError('Scene boundaries must be internal, overrides disjoint, and references in range')
    for index in enabled:
        cuts.setdefault(index, {}).update(decision='confirmed', confidence='user confirmed', reason='User-supplied cut')
    for index in ignored:
        cuts.setdefault(index, {}).update(decision='ignored', confidence='user override', reason='User-supplied override')
    if any(entry['decision'] == 'ambiguous' for entry in cuts.values()):
        warnings.append('Ambiguous scene candidates remain within scenes until confirmed.')
    limits = [0, *sorted(i for i, entry in cuts.items() if entry['decision'] in ('confirmed', 'detected')), count]
    scenes, windows, memberships = [], [], defaultdict(list)
    for scene_id, (low, high) in enumerate(zip(limits, limits[1:]), 1):
        scenes.append({'id': scene_id, 'source_range': [low, high]})
        for start, end in ranges(low, high, frames, settings):
            window_id = f'w{len(windows) + 1:06d}'
            real = list(range(start, end))
            states = Counter(frames[i]['mask_state'] for i in real)
            state = 'blocked' if states['unknown'] else ('planned' if states['damaged'] else 'skipped')
            length = settings['length']
            # Round partial windows to the smallest legal Wan size.
            slots = max(5, 1 + 4 * ((len(real) + 2) // 4))
            padding = slots - len(real)
            window = {'id': window_id, 'scene': scene_id, 'source_range': [start, end],
                      'start_pts': frames[start]['source_pts'], 'last_pts': frames[end - 1]['source_pts'],
                      'source_end_exclusive_pts': str(times[end])
                      if end < count else str(times[-1] + final_duration) if final_duration is not None else None,
                      'initial_state': state, 'mask_counts': dict(states), 'padding_frames': padding,
                      'authoritative_masked_pixels': sum(frames[i]['masked_pixels'] or 0 for i in real),
                      'padding_policy': 'repeat-last-source-pixels-with-empty-conditioning-mask',
                      'references': references(frames, start, end, low, high, explicit),
                      'generation_dependencies': [], 'owned_frames': [],
                      'expected_candidate_directory': f'windows/{window_id}/candidates' if state == 'planned' else None,
                      'model_slots': [{'processing_index': slot, 'model_pts': str(slot / rate),
                                       'generated_index': slot if state == 'planned' else None,
                                       'expected_generated_pts': str(slot / rate) if state == 'planned' else None,
                                       'expected_artifact': f'windows/{window_id}/candidates/slot-{slot:03d}.png'
                                       if state == 'planned' and slot < len(real) else None,
                                       'source_index': source_index, 'source_pts': frames[source_index]['source_pts'],
                                       'synthetic': slot >= len(real), 'output_eligible': slot < len(real)}
                                      for slot, source_index in enumerate(real + [end - 1] * padding)]}
            assert slots <= length
            for index in real:
                memberships[index].append(window)
            windows.append(window)
    by_id = {window['id']: window for window in windows}
    outputs, overlap = [], defaultdict(list)
    for index, frame in enumerate(frames):
        members = memberships[index]
        for position, other in enumerate(members[1:], 1):
            for earlier in members[:position]:
                overlap[(earlier['id'], other['id'])].append(index)
        viable = [window for window in members if window['initial_state'] == 'planned']
        owner = 'source-png'
        if frame['mask_state'] != 'clean':
            owner = choose_owner(index, viable, settings['ownership'])['id'] if viable else 'blocked'
        if owner in by_id:
            by_id[owner]['owned_frames'].append(index)
        outputs.append({'source_index': index, 'source_pts': frame['source_pts'], 'owner': owner,
                        'duration_ticks': frame['duration_ticks'],
                        'presentation_hold': str(intervals[index] if index < count - 1 else final_duration)
                        if index < count - 1 or final_duration is not None else None,
                        'window_memberships': [w['id'] for w in members],
                        'repair_candidates': [w['id'] for w in viable] if frame['mask_state'] == 'damaged' else [],
                        'expected_artifact': frame['frame_path'] if owner == 'source-png' else
                        f'output/frames/{frame["frame_id"]}.png' if owner != 'blocked' else None})
    if any(entry['owner'] == 'blocked' for entry in outputs):
        warnings.append('Some frames have no verified repair owner. This plan is blocked.')
    active = [w for w in windows if w['initial_state'] == 'planned']
    slots = sum(len(w['model_slots']) for w in active)
    padded = sum(w['padding_frames'] for w in active)
    active_indices = {i for w in active for i in range(*w['source_range'])}
    width, height = settings['dimensions']
    identity = fingerprint({'source': metadata, 'frames': frames})
    source_bytes = sum(f['frame_bytes'] or 0 for f in frames)
    workload = {'source_frames': count, 'scenes': len(scenes), 'windows': len(windows),
                'generation_windows': len(active), 'skipped_windows': sum(w['initial_state'] == 'skipped' for w in windows),
                'blocked_windows': sum(w['initial_state'] == 'blocked' for w in windows),
                'processing_slots': slots, 'generation_padding_slots': padded,
                'total_planned_padding_slots': sum(w['padding_frames'] for w in windows),
                'generation_overlap_slots': slots - padded - len(active_indices),
                'temporary_model_pixel_payload_bytes': slots * width * height * 7,
                'final_source_pixel_payload_bytes': sum(f['width'] * f['height'] for f in frames)
                * metadata.get('extraction_layout', {}).get('channels', 3)
                * (metadata.get('extraction_layout', {}).get('bit_depth', 8) // 8),
                'source_png_bytes_measured': source_bytes, 'source_container_bytes_measured': metadata['size_bytes'],
                'final_encoded_video_estimate_bytes': None,
                'storage_basis': 'Uncompressed pixel payloads are planning proxies. PNG compression, internal buffers, '
                                 'encoded stream sizes and retained attempts are outside these estimates.',
                'runtime': runtime_estimate(active, settings)}
    return {'schema_version': SCHEMA, 'source': metadata, 'frame_inventory_hash': identity,
            'configuration': settings, 'frames': frames, 'scene_boundaries': [
                {'source_index': index, 'source_pts': frames[index]['source_pts'], **entry}
                for index, entry in sorted(cuts.items())],
            'scenes': scenes, 'windows': windows, 'output_ownership': outputs,
            'overlaps': [{'windows': list(pair), 'source_range': [indices[0], indices[-1] + 1]}
                         for pair, indices in overlap.items()],
            'timelines': {'source_time_base': str(base), 'model_fps': str(rate),
                          'model_mapping': 'identity-by-index with explicit synthetic padding',
                          'source_first_pts': frames[0]['source_pts'],
                          'source_pts_intervals': 'variable' if len(set(intervals)) > 1 else
                          'constant' if intervals else 'single-frame',
                          'model_cadence_matches_source': timing_exact, 'output_mapping': 'original-source-pts-and-holds',
                          'audio_and_subtitles': 'retain source stream mapping and relative timing during future assembly'},
            'assembly_dependencies': [window['id'] for window in active if window['owned_frames']],
            'execution_contract': {'states': list(EXECUTION_STATES), 'attempts': 'separate immutable attempt receipts',
                                   'execution_implemented': False, 'generated_reference_chaining': False,
                                   'requires_temporal_mapping_review': any(active) and not timing_exact},
            'status': 'blocked' if any(entry['owner'] == 'blocked' for entry in outputs) else 'planned',
            'warnings': warnings, 'workload': workload}


def runtime_estimate(windows, settings):
    lengths = Counter(len(w['model_slots']) for w in windows)
    matched = (settings['machine_profile'] == 'pc-video' and settings['profile']['device'] == 'cuda'
               and settings['dimensions'] == [512, 288] and Fraction(settings['fps']) == 12
               and settings['steps'] == 20)
    anchors = [{'frames': k, 'backend_seconds': v} for k, v in HISTORICAL_SECONDS.items()]
    seconds = sum(lengths[k] * v for k, v in HISTORICAL_SECONDS.items())
    available = matched and not (lengths.keys() - HISTORICAL_SECONDS.keys())
    return {'historical_phase6e': anchors, 'hardware': 'Rasputin RTX 2070 SUPER',
            'projected_backend_seconds': seconds if available or not lengths else None,
            'method': 'Sum of matching historical lengths; excludes startup, transfers, cooling and assembly. '
                      'Unknown lengths or configurations are not extrapolated.',
            'thermal_note': 't65 interrupted at the 83°C guard. Successful t65 and t81 used supplemental cooling.'}


def envelope(plan):
    return {'plan_hash': fingerprint(plan), 'created_at': now(), 'plan': plan}
