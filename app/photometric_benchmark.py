"""CPU-only photometric experiments on an existing published long-video selection."""
import argparse
from hashlib import sha256
from dataclasses import replace
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from . import assembly_media, video_assembly
from .adaptive_composite import bands, taper
from .long_video_execution import Execution, read
from .long_video_live import LiveExecution
from .masks import read_source, validate_mask
from .native_video import write
from .overlap_diagnostics import aggregates, preservation, rgb as load_rgb, render_crops, spatial, transition
from .postprocess import reference_context, rgb, run_method
from .temporal_metrics import lab_and_edge, motion_map, remap
from .video_manifest import Manifest
from .video_media import decode_frames, digest, probe_video

VARIANTS = {'V0': 'Raw', 'V1': 'Bounded L*', 'V2': 'Bounded Lab', 'V3': 'Relative band',
            'V4': 'Bounded Lab + relative band', 'V5': 'Screened Poisson'}
LIMITS = np.array([5, 3, 3], np.float32)
MIN_SAMPLES = 16
VERSION = 2


def fit_residual(values, *, channels=(0, 1, 2), diagnostics=None):
    """Conservative channel offset with explicit rejection evidence."""
    evidence = diagnostics if diagnostics is not None else {}
    evidence.update(inlier_count=0, inlier_fraction=0.0, estimated_lab_offset=None,
                    attenuated_lab_offset=None, capped_lab_offset=None)
    if not len(values):
        evidence['reason'] = 'no trusted boundary samples'
        return None
    median = np.median(values, axis=0)
    error = np.abs(values - median)
    inliers = np.all((error <= (5, 4, 4))[:, channels], axis=1)
    estimate = np.zeros(3, np.float32)
    estimate[list(channels)] = np.median(values[inliers][:, channels], axis=0) if inliers.any() else median[list(channels)]
    attenuated = estimate * .75
    capped = np.clip(attenuated, -LIMITS, LIMITS)
    evidence.update(inlier_count=int(inliers.sum()), inlier_fraction=float(inliers.mean()),
                    estimated_lab_offset=estimate.tolist(), attenuated_lab_offset=attenuated.tolist(),
                    capped_lab_offset=capped.tolist(), rejected_fit_outliers=int((~inliers).sum()))
    if inliers.sum() < MIN_SAMPLES:
        evidence['reason'] = 'too few inliers'
    elif inliers.mean() < .7:
        evidence['reason'] = 'inlier fraction below 70%'
    elif np.any(np.abs(median[list(channels)]) > np.array([18, 12, 12])[list(channels)]):
        evidence['reason'] = 'median exceeds fit safety limits'
    else:
        evidence['reason'] = 'robust fit accepted'
        return capped
    return None


def neighbor_reference(source, raw, mask, neighbor, neighbor_mask):
    """Estimate a local translation using only supported unmasked neighborhoods."""
    kernel = np.ones((25, 25), np.uint8)

    def safe(image, holes):
        if not holes.any():
            return image
        return cv2.inpaint(image, holes.astype(np.uint8), 3, cv2.INPAINT_TELEA)

    x, y, valid, _ = motion_map(safe(neighbor, neighbor_mask), safe(source, mask))
    expanded = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((63, 63), np.uint8)).astype(bool) & ~expanded
    invalid_neighbor = cv2.dilate(neighbor_mask.astype(np.uint8), kernel)
    context = ring & valid & (remap(invalid_neighbor, x, y, cv2.INTER_NEAREST) == 0)
    if context.sum() < 24 or context.sum() / max(1, ring.sum()) < .35:
        return None, 'insufficient unmasked flow confidence'
    yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]
    dx, dy = x - xx, y - yy
    vx, vy = np.median(dx[context]), np.median(dy[context])
    if np.quantile(np.hypot(dx[context]-vx, dy[context]-vy), .8) > .8:
        return None, 'inconsistent local translation'
    tx, ty = np.float32(xx + vx), np.float32(yy + vy)
    within = (tx >= 0) & (tx < mask.shape[1]-1) & (ty >= 0) & (ty < mask.shape[0]-1)
    available = within & (remap(cv2.dilate(neighbor_mask.astype(np.uint8), np.ones((5, 5), np.uint8)),
                               tx, ty, cv2.INTER_NEAREST) == 0)
    aligned = remap(neighbor, tx, ty)
    if (context & available).sum() < 24 or np.median(np.abs(
            aligned[context & available].astype(float) - source[context & available])) > 9:
        return None, 'unreliable unmasked correspondence'
    target_lab, target_edge = lab_and_edge(raw)
    aligned_lab, aligned_edge = lab_and_edge(aligned)
    residual = aligned_lab - target_lab
    usable = (mask & available & (target_edge < 3) & (aligned_edge < 3)
              & (np.linalg.norm(residual, axis=2) < 19))
    if usable.sum() / mask.sum() < .35:
        return None, 'occlusion or generated structure disagreement'
    offset = fit_residual(residual[usable])
    if offset is None:
        return None, 'inconsistent aligned photometry'
    return offset, 'aligned unmasked neighbor'


def corrections(source, raw, mask, neighbors=()):
    """Fit from source and candidates only. There is no truth input to this API."""
    preservation(source, raw, mask)
    variants = {key: raw.copy() for key in VARIANTS}
    decisions = {key: {'status': 'baseline' if key == 'V0' else 'refused', 'reason': 'published raw baseline'}
                 for key in VARIANTS}
    receipt = {'state': 'clean skip' if not mask.any() else 'evaluated', 'variants': decisions,
               'boundary_sample_count': 0, 'trusted_samples': 0, 'rejected_samples': 0,
               'rejection_reasons': {}, 'fits': {}, 'motion': {'eligible': False, 'reason': 'no reliable Lab fit'}}
    if not mask.any():
        for key in VARIANTS:
            if key != 'V0':
                decisions[key] = {'status': 'clean skip', 'reason': 'authoritative mask is empty'}
        return variants, receipt

    context = reference_context(mask, 1.5, 1)
    original_lab, original_edge = lab_and_edge(raw)
    offsets = {}
    single_component = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] == 2

    def record(key, reason, pixels=None, **details):
        if pixels is not None:
            variants[key] = pixels
        decisions[key] = {'status': 'refused' if pixels is None else
                          'no pixel change' if np.array_equal(raw, pixels) else 'applied',
                          'reason': reason, **details}

    def convert(change):
        adjusted = raw.copy()
        active = mask & np.any(change != 0, axis=-1)
        adjusted[active] = rgb(original_lab + np.asarray(change, dtype=np.float32))[active]
        return adjusted

    if context is not None:
        distance, boundary, samples, iy, ix, count = context
        residual = original_lab[iy, ix] - original_lab
        boundary_values = residual[boundary][samples]
        edge_rejected = original_edge[boundary][samples] > 8
        color_rejected = np.linalg.norm(boundary_values, axis=1) > 22
        trusted = ~(edge_rejected | color_rejected)
        receipt.update(boundary_sample_count=count, trusted_samples=int(trusted.sum()),
                       rejected_samples=int((~trusted).sum()),
                       rejection_reasons={'edge_only': int((edge_rejected & ~color_rejected).sum()),
                                          'residual_only': int((color_rejected & ~edge_rejected).sum()),
                                          'edge_and_residual': int((edge_rejected & color_rejected).sum())})
        # Keep the existing boundary prefilter and coverage threshold for both fits.
        for key, channels in (('V1', (0,)), ('V2', (0, 1, 2))):
            evidence = {}
            receipt['fits'][key] = evidence
            offset = fit_residual(boundary_values[trusted], channels=channels, diagnostics=evidence)
            if not single_component:
                evidence['reason'] = 'global offset withheld for disconnected repairs'
            elif trusted.mean() < .55:
                evidence['reason'] = 'trusted boundary fraction below 55%'
            elif offset is not None:
                offsets[key] = offset
            record(key, evidence['reason'])
    else:
        for key in ('V1', 'V2'):
            receipt['fits'][key] = {'reason': 'no outside-mask boundary', 'inlier_count': 0,
                                    'inlier_fraction': 0.0, 'estimated_lab_offset': None,
                                    'attenuated_lab_offset': None, 'capped_lab_offset': None}
            record(key, 'no outside-mask boundary')

    lab_offset = offsets.get('V2')
    if lab_offset is not None:
        temporal, attempts = [], []
        for neighbor, neighbor_mask in neighbors:
            match, reason = neighbor_reference(source, raw, mask, neighbor, neighbor_mask)
            if match is not None and np.all(np.abs(match - lab_offset) <= (3, 2, 2)):
                temporal.append(match)
            elif match is not None:
                reason = 'neighbor disagrees with boundary fit'
            attempts.append(reason)
        if temporal:
            lab_offset = np.clip(.75 * lab_offset + .25 * np.median(temporal, axis=0), -LIMITS, LIMITS)
        receipt['motion'] = {'eligible': bool(neighbors), 'accepted_neighbors': len(temporal),
                             'reason': 'neighbor confidence checks evaluated' if neighbors else 'no same-scene neighbors',
                             'neighbor_evidence': attempts}
        receipt['fits']['V2']['applied_lab_offset'] = lab_offset.tolist()
        record('V2', 'robust Lab fit accepted', convert(lab_offset))
    if 'V1' in offsets:
        record('V1', 'robust luminance fit accepted', convert(offsets['V1']))

    # Phase 6H uses the nearest known boundary, clipped residual and relative taper.
    band_eligible = context is not None and receipt['boundary_sample_count'] >= MIN_SAMPLES
    band_reason = 'sufficient outside-mask boundary samples' if band_eligible else 'insufficient outside-mask boundary samples'
    if band_eligible:
        band = .65 * taper(distance, bands(mask, distance))
        record('V3', band_reason, convert(np.clip(residual, -20, 20) * band[..., None]))
    else:
        record('V3', band_reason)

    stages = {'photometric': lab_offset is not None, 'boundary': band_eligible}
    if all(stages.values()):
        remaining = np.clip(residual - lab_offset, -20, 20) * band[..., None]
        record('V4', 'both stages eligible', convert(np.clip(lab_offset + remaining, -LIMITS, LIMITS)), stages=stages)
    elif any(stages.values()):
        key = 'V2' if stages['photometric'] else 'V3'
        partial = variants['V2'] if stages['photometric'] else convert(
            np.clip(np.clip(residual, -20, 20) * band[..., None], -LIMITS, LIMITS))
        record('V4', f'partial application: {key} stage only', partial, stages=stages)
    else:
        record('V4', 'neither stage eligible', stages=stages)

    poisson, info = run_method('poisson', Image.fromarray(source), Image.fromarray(raw),
                               Image.fromarray(mask.astype(np.uint8) * 255))
    record('V5', 'screened Poisson context accepted' if info['state'] == 'completed' else info['state'],
           np.asarray(poisson) if info['state'] == 'completed' else None, algorithm=info)
    return variants, receipt


def pixel_changes(raw, pixels, mask):
    difference = np.abs(pixels.astype(np.int16) - raw)
    changed = np.any(difference, axis=2)
    return {'changed_inside': int((changed & mask).sum()), 'changed_outside': int((changed & ~mask).sum()),
            'maximum_channel_change': int(difference.max()), 'absolute_inside_sum': int(difference[mask].sum()),
            'inside_channel_count': int(mask.sum()) * 3,
            'mean_inside_channel_change': float(difference[mask].mean()) if mask.any() else None,
            'rgb_sha256': sha256(pixels.tobytes()).hexdigest()}


def effectiveness(entries):
    diagnostics = [x['correction'] for x in entries]
    changes = [x['pixel_changes'] for x in entries]
    counts = {status: sum(x['status'] == status for x in diagnostics)
              for status in ('applied', 'refused', 'no pixel change', 'clean skip')}
    eligible = counts['applied'] + counts['no pixel change']
    inside = sum(x['changed_inside'] for x in changes)
    outside = sum(x['changed_outside'] for x in changes)
    return {'eligible_repaired_frames': eligible, 'corrections_attempted': eligible, **counts,
            'changed_pixels_inside': inside, 'changed_pixels_outside': outside,
            'max_channel_change': max(x['maximum_channel_change'] for x in changes),
            'mean_inside_channel_change': sum(x['absolute_inside_sum'] for x in changes) /
            max(1, sum(x['inside_channel_count'] for x in changes)),
            'result': 'NO-OP' if inside + outside == 0 else 'PIXELS CHANGED'}


def effectiveness_verdict(summary):
    if all(summary[key]['effectiveness']['result'] == 'NO-OP' for key in VARIANTS if key != 'V0'):
        return ('Technically valid but inconclusive for correction effectiveness. '
                'All experimental variants are NO-OP.')
    return 'At least one experimental variant changed pixels. Compare quality metrics and playback.'


def render_videos(execution, folder, series):
    results = {}
    with Manifest.open(execution.video, readonly=True) as manifest:
        for profile in ('master', 'comparison'):
            settings = {'profile': profile, 'partial': True, 'audio': 'auto', 'crf': 19, 'preset': 'medium',
                        'magnify': False, 'masks': False, 'annotate': False}
            original = video_assembly.build_assembly(manifest, Path(execution.plan['source']['source']),
                                                      settings, original_only=True)
            frames = [replace(frame, selected=path, selected_sha256=digest(path))
                      for frame, path in zip(original.frames, series, strict=True)]
            plan = replace(original, frames=frames)
            name = 'master.mkv' if profile == 'master' else 'comparison.mp4'
            output = folder / name
            with TemporaryDirectory(dir=folder) as work:
                path = Path(work)
                assembly_media.run(assembly_media.encoder_command(plan, path, output))
                results[profile] = {**video_assembly.verify_output(plan, output, path), 'asset': name,
                                    'sha256': digest(output)}
                if profile == 'master':
                    stream = probe_video(output)[0]['video']
                    results[profile]['decoded_rgb_sha256'] = [
                        sha256(read_source(payload).convert('RGB').tobytes()).hexdigest()
                        for _, payload in decode_frames(output, stream['index'], list(range(len(series))))]
                (path / 'duration.bsf').rename(folder / f'{profile}.duration.bsf')
            video_assembly.check_inputs(plan)
    return results


def score(sequence):
    active = [entry for entry in sequence if entry['truth'] is not None and entry['mask'].any()]
    return {entry['index']: spatial(entry['truth'], entry['selected'], entry['mask']) for entry in active}


def summarize(spatial_stats, timeline, baseline):
    keys = ('rgb_mae', 'delta_e76', 'luma_edge_mae')
    means, regressions = {}, {}
    for key in keys:
        pairs = [(i, row['mask'][key]) for i, row in spatial_stats.items()]
        means[key] = sum(value for _, value in pairs) / len(pairs) if pairs else None
        regressions[key] = sorted(({'frame': i, 'increase': value - baseline[i]['mask'][key]}
                                   for i, value in pairs if value > baseline[i]['mask'][key]),
                                  key=lambda val: -val['increase'])[:5]
    zones = {}
    for zone in ('mask', 'inner_boundary', 'core'):
        samples = [row[zone] for row in spatial_stats.values() if row[zone]['pixels']]
        if samples:
            zones[zone] = {key: sum(row[key] for row in samples) / len(samples)
                           for key in (*keys, 'luminance_mae', 'chroma_mae')}
            zones[zone]['signed_lab'] = np.mean([row['signed_lab'] for row in samples], axis=0).tolist()
            zones[zone]['measured_frames'] = len(samples)
    return {'means_vs_truth': means, 'regions_vs_truth': zones, 'worst_regressions_vs_raw': regressions,
            'transition_groups': aggregates(timeline)}


def report(data):
    import json

    def show(obj):
        return escape(json.dumps(obj, indent=2))

    sections = []
    for key, label in VARIANTS.items():
        sections.append(f'<h2>{key} · {label}</h2><video controls preload="metadata" src="{key}/comparison.mp4"></video>'
                        f'<p><a href="{key}/master.mkv">Verified lossless master</a></p>'
                        f'<p><strong>{data["summary"][key]["effectiveness"]["result"]}</strong></p>'
                        f'<details><summary>Aggregates and worst regressions</summary><pre>{show(data["summary"][key])}</pre></details>')
    if data['alternate_ownership_experiment']:
        sections.append('<details><summary>Corrected saved candidates under alternate ownership</summary>'
                        f'<pre>{show(data["alternate_ownership_experiment"])}</pre></details>')
    for row in data['crops']:
        images = ''.join(f'<figure><img src="{a["asset"]}" alt="{escape(a["label"])}">'
                         f'<figcaption>{escape(a["label"])}</figcaption></figure>' for a in row['images'])
        sections.append(f'<details open><summary>Frame {row["index"]} · {escape(row["pts"])} s · '
                        f'{escape(row["owner"])}</summary>{images}</details>')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Photometric benchmark</title>
<style>body{{font:16px system-ui;max-width:80rem;margin:2rem auto;padding:0 1rem;background:#faf9f5}}
video,img{{max-width:100%}} figure{{display:inline-block;margin:.5rem}} pre{{white-space:pre-wrap}}</style>
<h1>Offline adaptive photometric correction benchmark</h1><p>{escape(data['mode'])} · published ownership retained.</p>
<p><a href="benchmark.json">Per-frame, temporal and alternate-candidate metrics</a></p>
<p>{escape(data["effectiveness_verdict"])}</p>
<p>Review playback for flashing, and compare core and edge errors before drawing a conclusion.
The benchmark does not choose an ownership or correction winner.</p>
<button onclick="document.querySelectorAll('video').forEach(v=>v.playbackRate=1)">Normal speed</button>
<button onclick="document.querySelectorAll('video').forEach(v=>v.playbackRate=.5)">Half speed</button>
{''.join(sections)}</html>"""


def benchmark(execution, output, selection_sha, truth):
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(execution.video.resolve()):
        raise ValueError('Choose a new benchmark directory outside the accepted video')
    if truth is not None and output.resolve().is_relative_to(truth.resolve()):
        raise ValueError('Keep benchmark outputs outside ground truth')
    selection_path = execution.root / 'selected-frames.json'
    if digest(selection_path) != selection_sha:
        raise ValueError('Accepted selection checksum differs')
    selected = read(selection_path)
    if selected['plan_hash'] != execution.plan_hash or selected['frames'] != execution.final_frames():
        raise ValueError('Accepted selection differs from verified ownership')
    windows = execution.candidates()
    inputs = {selection_path: selection_sha, execution.path: digest(execution.path),
              Path(execution.plan['source']['source']): execution.plan['source']['sha256']}
    with Manifest.open(execution.video, readonly=True) as manifest:
        for profile in ('master', 'comparison'):
            receipt = video_assembly.read_receipt(manifest, f'{execution.assembly_prefix}-{execution.plan_hash[:24]}-{profile}')
            if receipt:
                inputs.update({Path(receipt['receipt']): digest(Path(receipt['receipt'])),
                               Path(receipt['output']): receipt['output_sha256']})
    source_frames, masks, truths = [], [], []
    rows = execution.plan['frames']
    scenes = {i: scene['id'] for scene in execution.plan['scenes'] for i in range(*scene['source_range'])}
    for row in rows:
        size = row['width'], row['height']
        source_path = execution.video / row['frame_path']
        mask = execution.video / row['mask_path']
        source_frames.append(load_rgb(source_path, size))
        masks.append(np.asarray(validate_mask(mask, size)) > 0)
        inputs.update({source_path: row['frame_sha256'], mask: row['mask_sha256']})
        if truth:
            path = truth / f'{row["frame_id"]}.png'
            inputs[path] = digest(path)
            reference = load_rgb(path, size)
            preservation(source_frames[-1], reference, masks[-1])
            truths.append(reference)
        else:
            truths.append(None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.photometric-') as scratch:
        stage = Path(scratch) / 'benchmark'
        stage.mkdir()
        paths = {key: [] for key in VARIANTS}
        frames = {key: [] for key in VARIANTS}
        for key in VARIANTS:
            (stage / key).mkdir()
        alternates, crops, fits = [], [], []
        for i, selected_frame in enumerate(selected['frames']):
            source, mask, reference = source_frames[i], masks[i], truths[i]
            neighbors = [(source_frames[j], masks[j]) for j in (i-1, i+1)
                         if 0 <= j < len(rows) and scenes[j] == scenes[i]] if mask.any() else []
            path = Path(selected_frame['path'])
            inputs[path] = selected_frame['sha256']
            raw = load_rgb(path, (source.shape[1], source.shape[0]))
            variants, fit = corrections(source, raw, mask, neighbors)
            fits.append({'index': i, 'owner': selected_frame['owner'], **fit})
            for key, pixels in variants.items():
                preservation(source, pixels, mask)
                target = stage / key / f'{i:06d}.png'
                if key == 'V0' or not mask.any() or np.array_equal(raw, pixels):
                    target.write_bytes(path.read_bytes())
                else:
                    Image.fromarray(pixels).save(target)
                if not mask.any() and digest(target) != rows[i]['frame_sha256']:
                    raise ValueError('Clean frame bytes changed')
                paths[key].append(target)
                frames[key].append({'index': i, 'pts': rows[i]['source_pts'], 'source': source,
                                    'selected': pixels, 'mask': mask, 'truth': reference,
                                    'owner': selected_frame['owner'], 'kind': 'repaired' if mask.any() else 'original'})
            if mask.any():
                views = [('Source and boundary', source), *([('Truth', reference)] if reference is not None else []),
                         *((f'{k} {VARIANTS[k]}', v) for k, v in variants.items())]
                crops.append({'index': i, 'pts': rows[i]['source_pts'], 'owner': selected_frame['owner'],
                              'images': render_crops(stage, i, mask, views)})
            if len(selected_frame['repair_candidates']) > 1:
                for window in selected_frame['repair_candidates']:
                    manifest = windows[window][str(i)]
                    alternate_path = Path(manifest['path'])
                    inputs[alternate_path] = manifest['sha256']
                    candidate = load_rgb(alternate_path, (source.shape[1], source.shape[0]))
                    results, fit = corrections(source, candidate, mask, neighbors)
                    alternates.append({'frame': i, 'window': window, 'published_owner': selected_frame['owner'],
                                       'fit': fit, 'input_sha256': manifest['sha256'],
                                       'variants': {k: {'outside_mask_changed_pixels': preservation(source, p, mask),
                                                        'vs_raw': spatial(candidate, p, mask),
                                                        'pixel_changes': pixel_changes(candidate, p, mask),
                                                        'vs_truth': spatial(reference, p, mask)
                                                        if reference is not None else None}
                                                    for k, p in results.items()}})
        baseline = score(frames['V0'])
        summary, results, videos = {}, {}, {}
        for key, sequence in frames.items():
            timeline = [transition(a, b, scenes[a['index']] != scenes[b['index']])
                        for a, b in zip(sequence, sequence[1:])]
            stats = score(sequence)
            results[key] = {'frames': {item['index']: {
                'vs_truth': stats.get(item['index']),
                'vs_raw': spatial(frames['V0'][item['index']]['selected'], item['selected'], item['mask']),
                'correction': fits[item['index']]['variants'][key],
                'pixel_changes': pixel_changes(frames['V0'][item['index']]['selected'], item['selected'], item['mask']),
                'outside_mask_changed_pixels': 0, 'png_sha256': digest(paths[key][item['index']])}
                                       for item in sequence}, 'transitions': timeline}
            summary[key] = summarize(stats, timeline, baseline)
            summary[key]['effectiveness'] = effectiveness(list(results[key]['frames'].values()))
            if key == 'V0':
                summary[key]['effectiveness']['result'] = 'BASELINE'
            baseline_transitions = results['V0']['transitions']
            summary[key]['worst_temporal_regressions_vs_raw'] = []
            for original, current in zip(baseline_transitions, timeline, strict=True):
                for metric in ('fixed', 'compensated'):
                    if (original[metric] and current[metric] and original[metric]['masked_rgb_error'] is not None
                            and current[metric]['masked_rgb_error'] is not None):
                        difference = current[metric]['masked_rgb_error'] - original[metric]['masked_rgb_error']
                        if difference > 0:
                            summary[key]['worst_temporal_regressions_vs_raw'].append(
                                {'into_frame': current['to'], 'measurement': metric, 'increase': difference})
            summary[key]['worst_temporal_regressions_vs_raw'] = sorted(
                summary[key]['worst_temporal_regressions_vs_raw'], key=lambda v: -v['increase'])[:8]
            videos[key] = render_videos(execution, stage / key, paths[key])
            if 'master' in videos[key]:
                hashes = videos[key]['master']['decoded_rgb_sha256']
                expected = [row['pixel_changes']['rgb_sha256'] for row in results[key]['frames'].values()]
                if hashes != expected:
                    raise ValueError(f'{key} decoded master pixels disagree with metric inputs')
                baseline_hashes = videos['V0']['master']['decoded_rgb_sha256']
                summary[key]['decoded_frames_changed_vs_v0'] = sum(
                    left != right for left, right in zip(baseline_hashes, hashes, strict=True))
        data = {'schema': VERSION, 'plan_hash': execution.plan_hash, 'selection_sha256': selection_sha,
                'mode': execution.mode, 'truth_evaluation_only': truth is not None,
                'limits_lab': LIMITS.tolist(), 'minimum_samples': MIN_SAMPLES,
                'software_versions': {'numpy': np.__version__, 'opencv': cv2.__version__},
                'evaluation_basis': 'matched truth' if truth is not None else 'damaged source temporal delta and raw spatial delta',
                'input_hashes': {str(p): h for p, h in inputs.items()}, 'variants': results, 'summary': summary,
                'alternate_ownership_experiment': alternates, 'crops': crops, 'fits': fits, 'videos': videos}
        data['effectiveness_verdict'] = effectiveness_verdict(summary)
        write(stage / 'benchmark.json', data)
        (stage / 'review.html').write_text(report(data), encoding='utf-8')
        if any(digest(path) != expected for path, expected in inputs.items()):
            raise ValueError('An accepted input changed during the benchmark')
        if output.exists():
            raise ValueError('Benchmark directory appeared during execution')
        stage.rename(output)
    return output / 'review.html'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--live', action='store_true', help='Read the accepted live artifacts offline')
    parser.add_argument('--selection-sha256', required=True)
    parser.add_argument('--truth', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        ex = (LiveExecution if args.live else Execution)(args.plan)
        print(benchmark(ex, args.output, args.selection_sha256, args.truth))
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        parser.exit(2, f'Photometric benchmark: {error}\n')


if __name__ == '__main__':
    main()
