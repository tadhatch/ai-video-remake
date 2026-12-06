"""Offline boundary variants and diagnostics for completed native restoration jobs."""
from fractions import Fraction
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from .benchmark_report import quality_metrics
from .inpaint import validate_output
from .masks import read_source, validate_mask
from .native_restore import expand_mask, inverse_region, plan_geometry, render_clip
from .postprocess import lab, rgb, run_method
from .temporal_metrics import MotionOptions, Sample, lab_and_edge, measure_pair
from .video_manifest import atomic_bytes
from .video_media import digest, probe_video

METHODS = ('poisson', 'boundary-color')
COLOR = {'minimum_pixels': 24, 'max_lab_shift': 14, 'max_median_spread': 12, 'strength': .75}


def boundary_color(source, restored, mask, generated, frame, radius):
    crop = tuple(frame.get('crop', (0, 0, *source.size)))
    margin = np.asarray(expand_mask(mask, radius).crop(crop)) > np.asarray(mask.crop(crop))
    count = int(margin.sum())
    if generated is None or count < COLOR['minimum_pixels']:
        return restored.copy(), {'state': 'insufficient generated margin', 'samples': count, **COLOR}
    patch = inverse_region(generated, tuple(frame['canvas_box']), crop)
    residual = lab(np.asarray(source.crop(crop)))[margin]-lab(np.asarray(patch))[margin]
    shift = np.median(residual, axis=0)
    spread = float(np.median(np.linalg.norm(residual-shift, axis=1)))
    if spread > COLOR['max_median_spread']:
        return restored.copy(), {'state': 'inconsistent generated margin', 'samples': count, 'spread': spread, **COLOR}
    shift = np.clip(shift, -COLOR['max_lab_shift'], COLOR['max_lab_shift'])*COLOR['strength']
    corrected = Image.fromarray(rgb(lab(np.asarray(restored))+shift))
    result = Image.composite(corrected, source, mask)
    validate_output(source, mask, result)
    return result, {'state': 'applied', 'samples': count, 'spread': spread, 'lab_shift': shift.tolist(), **COLOR}


def write_json(path, contents):
    atomic_bytes(path, (json.dumps(contents, indent=2, allow_nan=False)+'\n').encode())


def verified_job(job):
    record = json.loads((job/'job.json').read_text())
    if (record['status'] != 'completed' or record['spec'].get('mode') != 'masked-restoration'
            or not record.get('outside_mask_verified')):
        raise ValueError('A completed verified native restoration job is required')
    for name, sha in record['outputs'].items():
        path = job/name
        if not path.is_file() or digest(path) != sha:
            raise ValueError(f'Native artifact failed verification: {name}')
    return record


def pictures(job, index):
    name = f'{index:03d}.png'
    source = read_source((job/'source'/name).read_bytes())
    restored = read_source((job/'generated'/name).read_bytes())
    mask = validate_mask(job/'authoritative-masks'/name, source.size)
    raw_path = job/'model-generated'/name
    raw = read_source(raw_path.read_bytes()) if raw_path.is_file() else None
    validate_output(source, mask, restored)
    return name, source, restored, mask, raw


def derive(job, method):
    if method not in METHODS:
        raise ValueError('Unknown regional postprocessing method')
    record = verified_job(job)
    parent = job/'regional-variants'
    output = parent/method
    mapping = record['spec']['frame_mapping']
    identity = digest(job/'job.json')
    if output.exists():
        existing = json.loads((output/'variant.json').read_text())
        if existing['job_sha256'] != identity or any(
                not (output/name).is_file() or digest(output/name) != sha
                for name, sha in existing['output_hashes'].items()):
            raise ValueError('Existing variant no longer matches its recorded provenance')
        return output
    parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=parent) as scratch:
        stage = Path(scratch)/'publish'
        frames = stage/'frames'
        frames.mkdir(parents=True)
        ledger = []
        start = monotonic()
        for index, frame in enumerate(mapping):
            name, source, restored, mask, generated = pictures(job, index)
            before = monotonic()
            if not mask.getbbox():
                candidate, details = source, {'state': 'empty-mask'}
            elif method == 'poisson':
                candidate, details = run_method('poisson', source, restored, mask)
            else:
                radius = record['spec'].get('regional_geometry', {}).get('expansion_radius', 0)
                candidate, details = boundary_color(source, restored, mask, generated, frame, radius)
            validate_output(source, mask, candidate)
            path = frames/name
            if not mask.getbbox():
                path.write_bytes((job/'source'/name).read_bytes())
            else:
                candidate.save(path)
            ledger.append({'frame': index, 'seconds': monotonic()-before, **details})
        stream = probe_video(job/'restored-lossless.mp4')[0]['video']
        time_base = Fraction(stream['time_base'])
        # Original absolute PTS may use a finer grid than the normalized master.
        origin = Fraction(mapping[0]['source_pts'])
        timeline = [{**row, 'source_pts': str(Fraction(row['source_pts'])-origin)} for row in mapping]
        render_clip(frames, stage/'preview.mp4', timeline, time_base)
        render_clip(frames, stage/'lossless.mp4', timeline, time_base, lossless=True)
        artifacts = [*frames.glob('*.png'), stage/'preview.mp4', stage/'lossless.mp4']
        write_json(stage/'variant.json', {'method': method, 'version': 1, 'job_sha256': identity,
                                          'output_hashes': {str(path.relative_to(stage)): digest(path)
                                                            for path in artifacts},
                                          'frames': ledger, 'elapsed_seconds': monotonic()-start,
                                          'outside_mask_verified': True})
        stage.rename(output)
    return output


def measured(reference, source, output, mask, annotation=None):
    if reference is None:
        return None
    stats = quality_metrics(reference, source, output, mask)
    selected = np.asarray(mask) != 0
    ref_lab, ref_edge = lab_and_edge(np.asarray(reference))
    out_lab, out_edge = lab_and_edge(np.asarray(output))
    diff = out_lab-ref_lab
    stats.update(luminance_mae=float(np.abs(diff[..., 0])[selected].mean()) if selected.any() else None,
                 chroma_mae=float(np.linalg.norm(diff[..., 1:], axis=2)[selected].mean()) if selected.any() else None,
                 edge_magnitude_mae=float(np.abs(ref_edge-out_edge)[selected].mean()) if selected.any() else None)
    if annotation is not None:
        foreground = np.asarray(annotation) != 0
        difference = np.abs(np.asarray(reference, dtype=float)-np.asarray(output, dtype=float))
        for region, pixels in (('foreground', selected & foreground), ('background', selected & ~foreground)):
            stats[f'{region}_rgb_mae'] = float(difference[pixels].mean()) if pixels.any() else None
    return stats


def timeline(record, job):
    frames = record['spec']['frame_mapping']
    origin = Fraction(frames[0]['source_pts'])
    base = Fraction(probe_video(job/'restored-lossless.mp4')[0]['video']['time_base'])
    return [{**row, 'source_pts': str(Fraction(row['source_pts'])-origin)} for row in frames], base


def compare(jobs, output, truth=None, annotation=None, methods=METHODS, evaluation_indices=None):
    from html import escape
    from urllib.parse import quote

    records = [(job, verified_job(job)) for job in jobs]
    specs = [record['spec'] for _, record in records]
    keys = ('source_sha256', 'components', 'seed', 'steps', 'dimensions', 'fps', 'prompt', 'comfy_revision')
    identity = lambda spec: ([spec[key] for key in keys],
                             [(row['index'], row['source_pts'], row['source_duration'])
                              for row in spec['frame_mapping']],
                             [mask['sha256'] for mask in spec['authoritative_masks']])
    if any(identity(spec) != identity(specs[0]) for spec in specs):
        raise ValueError('Comparison jobs differ in source, masks, timeline or inference settings')
    output.mkdir(parents=True, exist_ok=False)
    base_job = records[0][0]
    frames, base = timeline(records[0][1], base_job)
    def link(path):
        return escape(quote(os.path.relpath(path, output)), quote=True)

    panels = {}
    table = []
    conditioning = []
    players = [('damaged source', base_job/'source.mp4')]
    if truth:
        refs = output/'reference-frames'
        refs.mkdir()
        for i, frame in enumerate(frames):
            path = truth/f"frame-{frame['index']:09d}.png"
            (refs/f'{i:03d}.png').write_bytes(path.read_bytes())
        render_clip(refs, output/'reference.mp4', frames, base)
        players.append(('undamaged reference', output/'reference.mp4'))
    for job_index, (job, record) in enumerate(records):
        mapping = record['spec']['frame_mapping']
        conditioning_reference = record['spec'].get('reference_image')
        if conditioning_reference:
            conditioning.append(
                f'<figure><figcaption>{escape(job.name)} reference</figcaption>'
                f'<img src="{link(job/"reference.png")}" alt="Processed conditioning reference">'
                f'<details><summary>Preprocessing and hashes</summary>'
                f'<pre>{escape(json.dumps(conditioning_reference, indent=2))}</pre></details></figure>')
        geometry = record['spec'].get('regional_geometry')
        if geometry is None:
            geometry = plan_geometry([pictures(job, i)[3] for i in range(len(mapping))],
                                     mapping[0]['source_dimensions'], record['spec']['dimensions'])
        radius = geometry['expansion_radius']
        options = [('raw', job/'generated', job/'generated.mp4', None)]
        for method in methods:
            candidate = job/'regional-variants'/method
            if candidate.is_dir():
                candidate = derive(job, method)  # Verify the existing immutable variant.
                details = json.loads((candidate/'variant.json').read_text())
                options.append((method, candidate/'frames', candidate/'preview.mp4', details['elapsed_seconds']))
        for method, directory, video, time in options:
            label = f'{job.name} / {method}'
            players.append((label, video))
            entry = {'label': label, 'geometry': geometry, 'backend_seconds': record.get('execution_seconds'),
                     'sampling_seconds': record.get('node_wall_seconds', {}).get('sample'),
                     'conditioning_seconds': record.get('node_wall_seconds', {}).get('condition'),
                     'decode_seconds': record.get('node_wall_seconds', {}).get('decode'),
                     'cpu_postprocessing_seconds': time, 'outside_mask_verified': True, 'frames': [],
                     'reference_image': conditioning_reference}
            history = job/'history.json'
            cached = [payload.get('nodes', []) for event, payload in
                      json.loads(history.read_text()).get('status', {}).get('messages', [])
                      if event == 'execution_cached'] if history.exists() else []
            entry['backend_cached_nodes'] = cached if cached else None
            summary = job/'resource-summary.json'
            if summary.exists():
                entry['resources'] = json.loads(summary.read_text())
            previous = None
            for i, row in enumerate(mapping):
                name, source, _, mask, raw = pictures(job, i)
                restored = read_source((directory/name).read_bytes())
                validate_output(source, mask, restored)
                if not mask.getbbox() and (directory/name).read_bytes() != (job/'source'/name).read_bytes():
                    raise ValueError('Unmasked PNG is not byte-identical')
                if evaluation_indices is not None and row['index'] not in evaluation_indices:
                    previous = None
                    continue
                basename = f"frame-{row['index']:09d}.png"
                reference = read_source((truth/basename).read_bytes()) if truth else None
                annotated = validate_mask(annotation/basename, source.size) if annotation else None
                sample = Sample(i, Fraction(row['source_pts']), bool(mask.getbbox()), np.asarray(source),
                                np.asarray(restored), np.asarray(mask) != 0,
                                np.asarray(reference) if reference else None)
                temporal = measure_pair(previous, sample, MotionOptions())[0] if previous else None
                previous = sample
                entry['frames'].append({'source_frame': row['index'], 'source_pts': row['source_pts'],
                                        'against_ground_truth': measured(reference, source, restored, mask, annotated),
                                        'temporal': temporal})
                crop = tuple(row.get('crop', (0, 0, *source.size)))
                bounds = mask.getbbox() or crop
                zoom = (max(0, bounds[0]-12), max(0, bounds[1]-12),
                        min(source.width, bounds[2]+12), min(source.height, bounds[3]+12))
                overlay = Image.composite(Image.blend(source, Image.new('RGB', source.size, '#e5a034'), .5),
                                          source, expand_mask(mask, radius))
                overlay = Image.composite(Image.blend(source, Image.new('RGB', source.size, '#d62e75'), .6),
                                          overlay, mask)
                ImageDraw.Draw(overlay).rectangle((crop[0], crop[1], crop[2]-1, crop[3]-1), outline='#40dcff', width=2)
                views = [('Source and mask/crop', overlay), ('Damaged zoom', source.crop(zoom)),
                         ('Restored zoom', restored.crop(zoom))]
                if reference:
                    views.extend([('Ground truth zoom', reference.crop(zoom)),
                                  ('Difference from truth', ImageChops.difference(restored, reference).crop(zoom))])
                if raw:
                    views.append(('Raw generated crop', inverse_region(raw, tuple(row['canvas_box']), crop)))
                figures = []
                for column, (title, image) in enumerate(views):
                    asset = f'{job_index}-{method}-{i}-{column}.png'
                    image.save(output/asset)
                    figures.append(f'<figure><figcaption>{title}</figcaption><img src="{asset}" alt="{title}"></figure>')
                panels.setdefault(i, []).append(f'<h3>{escape(label)}</h3><div class="panels">{"".join(figures)}</div>')
            spatial = [row['against_ground_truth'] for row in entry['frames'] if row['against_ground_truth']]
            entry['spatial_means'] = {}
            for key in ('mae', 'luminance_mae', 'chroma_mae', 'boundary_mae', 'edge_magnitude_mae',
                        'foreground_rgb_mae', 'background_rgb_mae'):
                values = [row[key] for row in spatial if row.get(key) is not None]
                entry['spatial_means'][key] = mean(values) if values else None
            transitions = [row['temporal'] for row in entry['frames'] if row['temporal']]
            entry['temporal_means'] = {}
            for kind in ('repaired to repaired', 'repaired to original', 'original to repaired'):
                values = [row['score'] for row in transitions if row['transition'] == kind and row['score'] is not None]
                entry['temporal_means'][kind] = mean(values) if values else None
            table.append(entry)
    write_json(output/'results.json', {'reference': 'ground truth' if truth else 'unavailable',
                                      'methods': table, 'frame_count': len(frames),
                                      'evaluation_indices': evaluation_indices})
    videos = ''.join(f'<figure><figcaption>{escape(label)}</figcaption>'
                     f'<video controls muted playsinline src="{link(path)}"></video></figure>' for label, path in players)
    buttons = ''.join(f'<button type="button" data-frame="{index}" data-time="{float(Fraction(row["source_pts"]))}">'
                      f'Frame {row["index"]}</button>' for index, row in enumerate(frames) if index in panels)
    initial_panel = next(iter(panels), None)
    sections = ''.join(f'<section data-panel="{i}"{" hidden" if i != initial_panel else ""}>{"".join(rows)}</section>'
                       for i, rows in panels.items())
    raw = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>Regional restoration review</title>
<style>body{margin:2rem auto;padding:0 1rem;max-width:1250px;font:15px system-ui;color:#1d2b36;background:#f8fafc}
.panels{display:flex;flex-wrap:wrap;gap:1rem}figure{width:220px;margin:0}img,video{max-width:100%}
img{image-rendering:pixelated}button{margin:.3rem}</style><h1>Regional restoration review</h1>
<p>Pink marks authoritative damage, amber marks the expanded conditioning mask, and cyan marks the inference crop.
<a href="results.json">Metrics and performance</a></p>'''
    script = '''<script>
const videos=[...document.querySelectorAll('video')];
for (const a of videos) {
  const peers=videos.filter(b=>a!==b);
  a.onplay=()=>peers.forEach(b=>{if(b.paused&&b.readyState){b.currentTime=a.currentTime;b.play().catch(()=>{});}});
  a.onpause=()=>peers.forEach(b=>{if(!b.paused)b.pause();});
  a.onseeked=()=>peers.forEach(b=>{if(b.readyState&&Math.abs(a.currentTime-b.currentTime)>.006)b.currentTime=a.currentTime;});
}
for (const button of document.querySelectorAll('button[data-frame]')) button.onclick=()=>{
  for(const panel of document.querySelectorAll('[data-panel]'))panel.hidden=panel.dataset.panel!==button.dataset.frame;
  for(const video of videos){video.pause();if(video.readyState)video.currentTime=Number(button.dataset.time);}
};
</script></html>'''
    def number(value):
        return '—' if value is None else f'{value:.3f}'

    metric_rows = []
    for entry in table:
        quantities = (*[entry['spatial_means'][key] for key in ('mae', 'luminance_mae', 'chroma_mae',
                                                               'boundary_mae', 'edge_magnitude_mae',
                                                               'foreground_rgb_mae', 'background_rgb_mae')],
                      entry['temporal_means']['repaired to repaired'], entry['temporal_means']['repaired to original'],
                      entry['backend_seconds'], entry['conditioning_seconds'], entry['sampling_seconds'],
                      entry['decode_seconds'], entry['cpu_postprocessing_seconds'])
        metric_rows.append(f'<tr><th>{escape(entry["label"])}</th>'
                           + ''.join(f'<td>{number(value)}</td>' for value in quantities) + '</tr>')
    metrics = ('<table><caption>Mean error and observed seconds</caption><thead><tr>'
               '<th>Variant</th><th>RGB</th><th>Luminance</th><th>Chroma</th><th>Boundary</th><th>Edges</th>'
               '<th>Foreground RGB</th><th>Background RGB</th><th>Repair to repair</th><th>Repair to clean</th>'
               '<th>Backend</th><th>Conditioning</th><th>Sampling</th><th>Decode</th><th>CPU</th>'
               '</tr></thead><tbody>' + ''.join(metric_rows) + '</tbody></table>')
    reference_panels = '<div class="panels">'+''.join(conditioning)+'</div>' if conditioning else ''
    atomic_bytes(output/'report.html', (raw+metrics+f'<div class="panels">{videos}</div>'
                                       +reference_panels+buttons+sections+script).encode())
    return output/'report.html'


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    variants = subcommands.add_parser('derive')
    variants.add_argument('job', type=Path)
    variants.add_argument('--method', choices=METHODS, action='append')
    review = subcommands.add_parser('compare')
    review.add_argument('output', type=Path)
    review.add_argument('jobs', type=Path, nargs='+')
    review.add_argument('--truth', type=Path)
    review.add_argument('--foreground', type=Path)
    args = parser.parse_args()
    if args.command == 'derive':
        for method in args.method or METHODS:
            print(derive(args.job, method))
    else:
        print(compare(args.jobs, args.output, args.truth, args.foreground))


if __name__ == '__main__':
    main()
