"""Read-only overlap and temporal diagnostics for a published long-video selection."""
import argparse
import json
from collections import defaultdict
from fractions import Fraction
from html import escape
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from .long_video import fingerprint
from .long_video_execution import Execution, read
from .long_video_live import LiveExecution
from .masks import read_source, validate_mask
from .native_video import write
from .temporal_metrics import average, delta, lab_and_edge, mask_boundary, measures, motion_map, remap
from .video_assembly import read_receipt
from .video_manifest import Manifest
from .video_media import digest

SCHEMA = 1
BAND = 3
MIN_FLOW_FRACTION = .4
MIN_FLOW_PIXELS = 12


def rgb(path, size):
    im = read_source(path.read_bytes())
    if im.mode != 'RGB' or im.size != size:
        raise ValueError(f'Expected source-resolution RGB PNG: {path}')
    return np.asarray(im)


def spatial(reference, candidate, mask):
    ref_lab, ref_edge = lab_and_edge(reference)
    cand_lab, cand_edge = lab_and_edge(candidate)
    difference = cand_lab - ref_lab
    rgb_error = np.abs(delta(reference, candidate))
    inner_band = mask & mask_boundary(mask, BAND)

    def region(pixels):
        return {'pixels': int(pixels.sum()), 'rgb_mae': average(rgb_error, pixels),
                'signed_lab': [average(channel, pixels) for channel in np.moveaxis(difference, -1, 0)],
                'delta_e76': average(np.linalg.norm(difference, axis=2), pixels),
                'luminance_mae': average(np.abs(difference[..., 0]), pixels),
                'chroma_mae': average(np.linalg.norm(difference[..., 1:], axis=2), pixels),
                'luma_edge_mae': average(np.abs(cand_edge - ref_edge), pixels)}

    return {'mask': region(mask), 'inner_boundary': region(inner_band), 'core': region(mask & ~inner_band)}


def preservation(source, candidate, mask):
    count = int(np.count_nonzero(np.any(source != candidate, axis=2) & ~mask))
    if count:
        raise ValueError(f'Candidate changed {count} pixels outside the authoritative mask')
    return count


def transition(previous, current, cut=False):
    a, b = previous, current
    region = a['mask'] | b['mask']
    truth = a['truth'] is not None and b['truth'] is not None
    ref_a, ref_b = (a['truth'], b['truth']) if truth else (a['source'], b['source'])
    label = f'{a["kind"]}-to-{b["kind"]}'
    record = {'from': a['index'], 'to': b['index'], 'source_pts': b['pts'],
              'interval_seconds': str(Fraction(b['pts']) - Fraction(a['pts'])),
              'type': label, 'owners': [a['owner'], b['owner']],
              'window_change': label == 'repaired-to-repaired' and a['owner'] != b['owner'],
              'basis': 'ground truth' if truth else 'damaged source baseline (reference-free delta)',
              'fixed': None, 'compensated': None, 'motion': None, 'signed_l_delta_residual': None}
    if cut:
        record['motion'] = {'status': 'unavailable: planned scene boundary'}
        return record
    raw, _ = measures(a['selected'], b['selected'], ref_a, ref_b, region,
                      mask_boundary(region, BAND), np.ones_like(region), lambda image: image)
    record['fixed'] = raw
    error_a = lab_and_edge(a['selected'])[0][..., 0] - lab_and_edge(ref_a)[0][..., 0]
    error_b = lab_and_edge(b['selected'])[0][..., 0] - lab_and_edge(ref_b)[0][..., 0]
    record['signed_l_delta_residual'] = average(error_b - error_a, region)
    if not region.any():
        record['motion'] = {'status': 'unavailable: no repair support'}
        return record
    if not truth:
        record['motion'] = {'status': 'unavailable: no trustworthy masked-region motion reference',
                            'excluded_mask_pixels': int(region.sum())}
        return record
    if min(region.shape) < 16:
        record['motion'] = {'status': 'unavailable: small frame'}
        return record
    x, y, valid, confidence = motion_map(ref_a, ref_b)
    warp = lambda image: remap(image, x, y)
    aligned = remap(a['mask'].astype(np.uint8), x, y, cv2.INTER_NEAREST).astype(bool) | b['mask']
    local = int((aligned & valid).sum())
    fraction = local / max(1, int(aligned.sum()))
    usable = fraction >= MIN_FLOW_FRACTION and local >= MIN_FLOW_PIXELS
    record['motion'] = {**confidence, 'motion_input': 'undamaged truth', 'local_valid_pixels': local,
                        'local_invalid_pixels': int(aligned.sum()) - local,
                        'local_reliable_fraction': fraction,
                        'status': 'available' if usable else 'unavailable: insufficient local flow confidence'}
    if usable:
        record['compensated'], _ = measures(a['selected'], b['selected'], ref_a, ref_b, aligned,
                                           mask_boundary(aligned, BAND), valid, warp)
    return record


def aggregates(transitions):
    groups = defaultdict(list)
    for row in transitions:
        groups[row['type']].append(row)
        if row['window_change']:
            groups['cross-window'].append(row)
    output = {}
    for name, rows in groups.items():
        output[name] = {'count': len(rows)}
        for basis in ('fixed', 'compensated'):
            for field in ('masked_rgb_error', 'local_luminance_discontinuity',
                          'local_color_discontinuity', 'local_edge_discontinuity', 'boundary_rgb_error',
                          'reference_frame_difference'):
                values = [row[basis][field] for row in rows if row[basis] and row[basis][field] is not None]
                output[name][f'{basis}_{field}'] = {'count': len(values),
                                                    'mean': sum(values) / len(values) if values else None}
    return output


def interpret(frames, transitions, truth):
    result = {
        'systematic_repair_color_bias': {'basis': 'signed Lab vs truth' if truth else 'unavailable without truth'},
        'activation_deactivation': {'transition_types': ['original-to-repaired', 'repaired-to-original'],
                                    'basis': 'compare with stable repaired and clean transitions'},
        'cross_window_inconsistency': {'direct_overlap_frames': sum(bool(f['direct_overlap']) for f in frames),
                                       'adjacent_owner_changes': sum(t['window_change'] for t in transitions)},
        'boundary_discontinuity': {'basis': 'compare inner-band vs core errors and transition boundary residuals'},
        'structural_error': {'basis': 'luma-edge differences also respond to contrast and are a structure proxy'},
        'natural_motion': {'basis': 'reference frame differences are observed source/truth motion, not repair error',
                           'usable_flow_pairs': sum(t['compensated'] is not None for t in transitions)},
        'conclusion': ('Several mechanisms can coexist. Compare activation/deactivation with adjacent ownership '
                       'changes and same-frame alternatives. Small samples do not establish causation.')}
    groups = aggregates(transitions)
    result['activation_deactivation']['fixed_rgb_by_group'] = {
        name: items['fixed_masked_rgb_error'] for name, items in groups.items()}
    activation = [row['fixed']['masked_rgb_error'] for row in transitions
                  if row['type'] in result['activation_deactivation']['transition_types'] and row['fixed']
                  and row['fixed']['masked_rgb_error'] is not None]
    switching = [row['fixed']['masked_rgb_error'] for row in transitions if row['window_change']
                 and row['fixed'] and row['fixed']['masked_rgb_error'] is not None]
    if not switching:
        result['conclusion'] += ' No measured adjacent repaired-to-repaired ownership changes support a direct window-switch explanation.'
    if activation and switching and truth:
        result['conclusion'] += (' Observed activation/deactivation residuals are higher than adjacent window-switch '
                                 'residuals.' if sum(activation)/len(activation) > sum(switching)/len(switching)
                                 else ' Observed adjacent window-switch residuals are at least as high as activation/deactivation residuals.')
    if activation and truth:
        result['activation_deactivation']['mean_rgb_residual'] = sum(activation) / len(activation)
        result['activation_deactivation']['measured_count'] = len(activation)
    if truth:
        signed = [f['selected']['versus_truth']['mask']['signed_lab'] for f in frames if f['masked_pixels']]
        if signed:
            result['systematic_repair_color_bias']['mean_signed_lab'] = [sum(col)/len(col) for col in zip(*signed)]
    else:
        result['conclusion'] += ' Damaged-source subtraction includes intended repair changes; flicker is unconfirmed.'
    return result


def render_crops(output, index, mask, items):
    ys, xs = np.where(mask)
    if not len(xs):
        return []
    box = np.s_[max(0, ys.min()-12):ys.max()+13, max(0, xs.min()-12):xs.max()+13]
    boundary = mask_boundary(mask, BAND)
    images = []
    for number, (label, pixels) in enumerate(items):
        name = f'frame-{index:06d}-{number:02d}.png'
        pic = pixels.copy()
        if number == 0:
            pic[boundary] = (255, 180, 0)
        image = Image.fromarray(pic[box])
        image.resize((image.width*3, image.height*3), Image.Resampling.NEAREST).save(output / name)
        images.append({'label': label, 'asset': name})
    return images


def report_html(data):
    rows = []
    for frame in data['frames']:
        if not frame['masked_pixels']:
            continue
        images = ''.join(f'<figure><img loading="lazy" src="{escape(x["asset"])}" alt="{escape(x["label"])}">'
                         f'<figcaption>{escape(x["label"])}</figcaption></figure>' for x in frame['images'])
        stats = {k: frame[k] for k in ('selected', 'candidates', 'direct_overlap', 'ownership', 'lowest_truth_rgb_mae')}
        rows.append(f'<details open><summary>Frame {frame["index"]} · {frame["source_pts"]} s · '
                    f'{escape(frame["ownership"]["owner"])}</summary><div>{images}</div>'
                    f'<pre>{escape(pretty(stats))}</pre></details>')
    frames = data['frames']
    start, end = (float(Fraction(frames[i]['source_pts'])) for i in (0, -1))
    channels = []
    for field, color, name in ((0, '#222', 'L*'), (1, '#ad2952', 'a*'), (2, '#176f89', 'b*')):
        points = []
        basis = 'versus_truth' if data['truth_available'] else 'versus_damaged_source'
        for f in frames:
            if f['selected'][basis] is not None:
                value = f['selected'][basis]['mask']['signed_lab'][field]
                if value is not None:
                    points.append((20+640*(float(Fraction(f['source_pts']))-start)/max(end-start, 1e-9), value))
        limit = max((abs(y) for _, y in points), default=1) or 1
        dots = ''.join(f'<circle cx="{x:.3f}" cy="{55-40*y/limit:.3f}" r="3" fill="{color}"><title>{y:.3f}</title></circle>'
                       for x, y in points)
        reference = 'truth' if data['truth_available'] else 'damaged source (change, not error)'
        channels.append(f'<p>{name} signed delta vs {reference} · ±{limit:.2f} · {start:.3f} to {end:.3f} s</p>'
                        f'<svg viewBox="0 0 680 110" role="img" aria-label="{name} bias over source PTS">'
                        f'<path d="M20 55H660" stroke="#aaa"/>{dots}</svg>')

    timeline = ' · '.join(f'{f["index"]}: {f["ownership"]["owner"]}' for f in frames)
    video = '<video controls preload="metadata" src="comparison.mp4"></video>' if data['comparison'] else ''
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Overlap quality diagnostics</title>
<style>body{{font:16px system-ui;max-width:75rem;margin:2rem auto;padding:0 1rem;background:#faf9f5}}
figure{{display:inline-block;margin:.5rem}} img,video{{max-width:100%}} svg{{max-width:42rem;display:block}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere}} details{{padding:.4rem}}</style>
<h1>Offline overlap and temporal diagnostics</h1><p>{escape(data['mode'])} · {escape(data['plan_hash'])}</p>
<p><a href="diagnostics.json">Machine-readable report, provenance and all frame/transition metrics</a></p>{video}
<h2>Interpretation</h2><pre>{escape(pretty(data['interpretation']))}</pre>
<h2>Ownership timeline</h2><p>{escape(timeline)}</p><h2>Signed luminance and chroma bias by source PTS</h2>{''.join(channels)}
<h2>Transition groups</h2><pre>{escape(pretty(data['aggregate']))}</pre>
<h2>Largest measured deviations</h2><pre>{escape(pretty(data['worst']))}</pre>
<h2>Repair and boundary comparisons</h2>{''.join(rows)}</html>"""


def pretty(value):
    return json.dumps(value, indent=2, allow_nan=False)


def diagnose(execution, output, expected_sha, truth=None):
    if output.exists() or output.is_symlink():
        raise ValueError('Choose a new diagnostics directory')
    if output.resolve().is_relative_to(execution.video.resolve()):
        raise ValueError('Keep diagnostics outside the accepted video artifact directory')
    path = execution.root / 'selected-frames.json'
    if digest(path) != expected_sha:
        raise ValueError('Published selection SHA-256 does not match the expected value')
    selected = read(path)
    if (selected['plan_hash'] != execution.plan_hash or selected['mode'] != execution.mode
            or selected['frames'] != execution.final_frames()):
        raise ValueError('Published selection differs from verified plan owners')
    candidates = execution.candidates()
    plan = execution.plan
    inputs = {path: expected_sha, execution.path: digest(execution.path),
              Path(plan['source']['source']): plan['source']['sha256']}
    for wid in candidates:
        attempt, state = execution.attempts(wid)[-1]
        for artifact in (attempt / 'job.json', attempt / 'mapping.json', attempt / 'outputs' / 'validation.json'):
            inputs[artifact] = digest(artifact)
        if state.get('native_job'):
            inputs[Path(state['native_job']) / 'job.json'] = state['native_receipt_sha256']
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.diagnostics-') as tmp:
        build = Path(tmp) / 'report'
        build.mkdir()
        frames, transitions = [], []
        previous = None
        cuts = {x['source_index'] for x in plan['scene_boundaries'] if x['decision'] in ('confirmed', 'detected')}
        for row, chosen in zip(plan['frames'], selected['frames'], strict=True):
            index, size = row['index'], (row['width'], row['height'])
            source_path = execution.video / row['frame_path']
            mask_path = execution.video / row['mask_path']
            inputs.update({source_path: row['frame_sha256'], mask_path: row['mask_sha256']})
            source = rgb(source_path, size)
            mask = np.asarray(validate_mask(mask_path, size)) > 0
            reference = None
            if truth is not None:
                truth_path = truth / f'{row["frame_id"]}.png'
                inputs[truth_path] = digest(truth_path)
                reference = rgb(truth_path, size)
                preservation(source, reference, mask)
            def evaluate(item):
                pixel_path = Path(item['path'])
                inputs[pixel_path] = item['sha256']
                if digest(pixel_path) != item['sha256']:
                    raise ValueError(f'Input PNG hash changed: {pixel_path}')
                pixels = rgb(pixel_path, size)
                outside = preservation(source, pixels, mask)
                if not mask.any() and item['sha256'] != row['frame_sha256']:
                    raise ValueError('Clean output is not the original PNG')
                return pixels, {'outside_mask_changed_pixels': outside,
                                'versus_damaged_source': spatial(source, pixels, mask),
                                'versus_truth': spatial(reference, pixels, mask) if reference is not None else None}

            picked, selection_stats = evaluate(chosen)
            options, pixels_by_window = {}, {}
            for window in chosen['repair_candidates']:
                pixels, stats = evaluate(candidates[window][str(index)])
                stats['sha256'] = candidates[window][str(index)]['sha256']
                options[window], pixels_by_window[window] = stats, pixels
            names = list(options)
            direct = [{'first': x, 'second': y, **spatial(pixels_by_window[x], pixels_by_window[y], mask)}
                      for i, x in enumerate(names) for y in names[i+1:]]
            best = None
            if options and reference is not None:
                ranked = {k: v['versus_truth']['mask']['rgb_mae'] for k, v in options.items()}
                minimum = min(ranked.values())
                best = {'windows': [k for k, score in ranked.items() if score == minimum], 'rgb_mae': minimum,
                        'alternative_strictly_better': minimum < ranked[chosen['owner']]}
            views = [('Damaged source with boundary marked', source)]
            if reference is not None:
                views.append(('Ground truth', reference))
            views += [(k, v) for k, v in pixels_by_window.items()] + [('Published selection', picked)]
            record = {'index': index, 'source_pts': row['source_pts'], 'masked_pixels': int(mask.sum()),
                      'selected': selection_stats, 'candidates': options, 'direct_overlap': direct,
                      'lowest_truth_rgb_mae': best,
                      'ownership': {'owner': chosen['owner'], 'policy': plan['configuration']['ownership'],
                                    'candidate_ranges': {w['id']: w['source_range'] for w in plan['windows']
                                                         if w['id'] in options}},
                      'images': render_crops(build, index, mask, views)}
            frames.append(record)
            current = {'index': index, 'pts': row['source_pts'], 'mask': mask, 'source': source,
                       'truth': reference, 'selected': picked, 'owner': chosen['owner'],
                       'kind': 'repaired' if mask.any() else 'original'}
            if previous is not None:
                transitions.append(transition(previous, current, index in cuts))
            previous = current
        with Manifest.open(execution.video, readonly=True) as manifest:
            comparison = read_receipt(manifest, f'{execution.assembly_prefix}-{execution.plan_hash[:24]}-comparison')
        if comparison:
            receipt = Path(comparison['receipt'])
            inputs[receipt] = digest(receipt)
            video = Path(comparison['output'])
            inputs[video] = comparison['output_sha256']
            shutil.copyfile(video, build / 'comparison.mp4')
            if digest(build / 'comparison.mp4') != comparison['output_sha256']:
                raise ValueError('Comparison video hash changed')
        metrics = {k: f['selected']['versus_truth' if truth else 'versus_damaged_source']['mask']['rgb_mae']
                   for k, f in enumerate(frames) if f['masked_pixels']}
        t_metrics = {t['to']: t['fixed']['masked_rgb_error'] for t in transitions
                     if t['fixed'] and t['fixed']['masked_rgb_error'] is not None}
        def worst(values):
            return [{'frame': key, 'rgb_mae': score} for key, score in
                    sorted(values.items(), key=lambda pair: (-pair[1], pair[0]))[:8]]
        settings = {'band_radius_px': BAND, 'min_flow_fraction': MIN_FLOW_FRACTION,
                    'min_flow_pixels': MIN_FLOW_PIXELS, 'flow': 'Phase 4C Farneback on verified truth only',
                    'opencv_version': cv2.__version__, 'numpy_version': np.__version__}
        data = {'schema': SCHEMA, 'implementation': 'phase7c1-v1', 'mode': execution.mode,
                'plan_hash': execution.plan_hash, 'selection_sha256': expected_sha, 'truth_available': truth is not None,
                'settings': settings, 'input_hashes': {str(p): sha for p, sha in inputs.items()},
                'frames': frames, 'transitions': transitions, 'aggregate': aggregates(transitions),
                'interpretation': interpret(frames, transitions, truth is not None),
                'worst': {'frame_basis': 'truth' if truth else 'damaged-source delta',
                          'frames': worst(metrics), 'transitions': worst(t_metrics)},
                'comparison': bool(comparison)}
        data['diagnostic_identity'] = fingerprint(data)
        write(build / 'diagnostics.json', data)
        (build / 'review.html').write_text(report_html(data), encoding='utf-8')
        for file, expected in inputs.items():
            if digest(file) != expected:
                raise ValueError(f'Original diagnostic input changed: {file}')
        if output.exists():
            raise ValueError('Diagnostics directory appeared during execution')
        build.rename(output)
    return output / 'review.html'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--live', action='store_true', help='Read the completed live ledger offline')
    parser.add_argument('--selection-sha256', required=True)
    parser.add_argument('--truth', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        execution = (LiveExecution if args.live else Execution)(args.plan)
        print(diagnose(execution, args.output, args.selection_sha256, args.truth))
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        parser.exit(2, f'Overlap diagnostics: {error}\n')


if __name__ == '__main__':
    main()
