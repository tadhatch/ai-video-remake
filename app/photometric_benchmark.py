"""CPU-only photometric experiments on an existing published long-video selection."""
import argparse
from hashlib import sha256
from dataclasses import replace
from html import escape
from pathlib import Path
from time import monotonic
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from . import assembly_media, video_assembly
from .long_video_execution import Execution, read
from .long_video_live import LiveExecution
from .masks import read_source, validate_mask
from .native_video import write
from .overlap_diagnostics import aggregates, preservation, rgb as load_rgb, render_crops, spatial, transition
from .video_manifest import Manifest
from .video_media import decode_frames, digest, probe_video

from .photometric_correction import LIMITS, MIN_SAMPLES, VARIANTS, corrections, fit_residual, neighbor_reference

VERSION = 2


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
            started = monotonic()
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
            results[profile]['assembly_and_verification_seconds'] = round(monotonic() - started, 3)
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
    for key, label in data.get('labels', VARIANTS).items():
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
                        f'{escape(row["owner"])}</summary>{images}'
                        f'<pre>{show(data["fits"][row["index"]]["variants"])}</pre></details>')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Photometric benchmark</title>
<style>body{{font:16px system-ui;max-width:80rem;margin:2rem auto;padding:0 1rem;background:#faf9f5}}
video,img{{max-width:100%}} figure{{display:inline-block;margin:.5rem}} pre{{white-space:pre-wrap}}</style>
<h1>Offline adaptive photometric correction benchmark</h1><p>{escape(data['mode'])} · published ownership retained.</p>
<p><a href="benchmark.json">Per-frame, temporal and alternate-candidate metrics</a></p>
<p>{escape(data["effectiveness_verdict"])}</p>
<p>Review playback for flashing, and compare core and edge errors before drawing a conclusion.
The benchmark does not choose an ownership or correction winner.</p>
<button onclick="syncPlayback(1)">Play together · normal speed</button>
<button onclick="syncPlayback(.5)">Play together · half speed</button>
<button onclick="document.querySelectorAll('video').forEach(v=>v.pause())">Pause all</button>
<script>
function syncPlayback(rate) {{
  const videos = Array.from(document.querySelectorAll('video'));
  const time = videos[0].currentTime;
  videos.forEach(video => {{ video.currentTime = time; video.playbackRate = rate; }});
  videos.forEach(video => video.play().catch(() => {{}}));
}}
</script>
{''.join(sections)}</html>"""


def benchmark(execution, output, selection_sha, truth, *, labels=None, identity=None):
    labels = VARIANTS if labels is None else labels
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
        paths = {key: [] for key in labels}
        frames = {key: [] for key in labels}
        for key in labels:
            (stage / key).mkdir()
        alternates, crops, fits = [], [], []
        for i, selected_frame in enumerate(selected['frames']):
            source, mask, reference = source_frames[i], masks[i], truths[i]
            neighbors = [(source_frames[j], masks[j]) for j in (i-1, i+1)
                         if 0 <= j < len(rows) and scenes[j] == scenes[i]] if mask.any() else []
            path = Path(selected_frame['path'])
            inputs[path] = selected_frame['sha256']
            raw = load_rgb(path, (source.shape[1], source.shape[0]))
            variants, fit = corrections(source, raw, mask, neighbors, **({'experimental': True} if 'V6' in labels else {}))
            variants = {key: variants[key] for key in labels}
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
                         *((f'{k} {labels[k]}', v) for k, v in variants.items())]
                crops.append({'index': i, 'pts': rows[i]['source_pts'], 'owner': selected_frame['owner'],
                              'images': render_crops(stage, i, mask, views)})
            if identity is None and len(selected_frame['repair_candidates']) > 1:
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
        data['effectiveness_verdict'] = effectiveness_verdict(summary) if identity is None else (
            'Raw baseline.' if len(labels) == 1 else f"Correction result: {summary[next(reversed(labels))]['effectiveness']['result']}.")
        if identity is not None:
            data['labels'] = labels
        write(stage / 'benchmark.json', data)
        (stage / 'review.html').write_text(report(data), encoding='utf-8')
        if identity is not None:
            write(stage / 'correction.json', {'identity': identity, 'inputs': data['input_hashes'],
                  'fits': fits, 'frames': {key: value['frames'] for key, value in results.items()},
                  'outputs': {str(file.relative_to(stage)): digest(file)
                              for file in sorted(stage.rglob('*')) if file.is_file()}})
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
