"""Compare saved Phase 2 and 3 repairs on CPU and publish an offline report."""
import argparse
import json
import os
import runpy
from fractions import Fraction
from html import escape
from pathlib import Path
from statistics import mean
from urllib.parse import quote

import cv2
import numpy as np
import yaml
from PIL import Image

from app.benchmark_report import quality_metrics, read_image
from app.config import configuration_directory, projects_directory
from app.jobs import resolve_project
from app.postprocess import load_methods, publish, read_job, variant_parts
from app.postprocess_cli import video_jobs
from app.temporal_metrics import MotionOptions, average, lab_and_edge, mask_boundary
from app.video_assembly import read_receipt, verify_published
from app.video_assembly_cli import execute
from app.video_manifest import Manifest, atomic_bytes
from app.video_temporal import run_diagnostics

VIDEOS = ('phase3b-motion', 'phase3b-vfr')
STILLS = (('landscape-mps', 'landscape'), ('quality-mps', 'brick'))
BASE = 'baseline'
HEADINGS = {'mae': 'Masked RGB MAE', 'chroma': 'Masked Lab chroma error', 'luma': 'Masked Lab L error',
            'edge': 'Boundary gradient error', 'boundary_mae': 'Boundary RGB jump error',
            'outside_changed_pixels': 'Changed outside pixels', 'processing_ms': 'Processing ms'}
PLAYER = """
<label>Candidate <select id="variant"></select></label>
<button data-jump="0.160">Seek to 0.160 s</button>
<button data-jump="0.520">Seek to 0.520 s</button>
<div class="grid">
  <figure><figcaption>Generated baseline</figcaption><video id="baseline" controls playsinline></video></figure>
  <figure><figcaption>Selected candidate (muted)</figcaption><video id="candidate" controls muted playsinline></video></figure>
</div>
<script type="application/json" id="media">MEDIA</script>
<script>
const sources = JSON.parse(document.querySelector('#media').textContent);
const baseline = document.querySelector('#baseline'), candidate = document.querySelector('#candidate');
const variants = document.querySelector('#variant');
let target = null;
baseline.src = sources.baseline;
for (const method of Object.keys(sources).filter(k => k !== 'baseline')) variants.add(new Option(method, method));
candidate.src = sources[variants.value];
function seek(player, position) {
  if (player.readyState && Math.abs(player.currentTime - position) > 0.006) player.currentTime = position;
}
variants.addEventListener('change', () => {
  target = baseline.currentTime;
  candidate.src = sources[variants.value];
});
candidate.addEventListener('loadedmetadata', () => {
  seek(candidate, target ?? baseline.currentTime);
  target = null;
  if (!baseline.paused) candidate.play().catch(() => {});
});
for (const [left, right] of [[baseline, candidate], [candidate, baseline]]) {
  left.addEventListener('play', () => {
    seek(right, left.currentTime);
    if (right.paused && right.readyState) right.play().catch(() => {});
  });
  left.addEventListener('pause', () => { if (!right.paused) right.pause(); });
  left.addEventListener('seeking', () => seek(right, left.currentTime));
}
baseline.addEventListener('timeupdate', () => {
  if (!baseline.paused && Math.abs(baseline.currentTime - candidate.currentTime) > 0.050)
    seek(candidate, baseline.currentTime);
});
for (const button of document.querySelectorAll('[data-jump]')) button.addEventListener('click', () => {
  baseline.pause(); candidate.pause();
  const time = Number(button.dataset.jump);
  seek(baseline, time); seek(candidate, time);
});
</script>
"""


def link(directory, path):
    return escape(quote(os.path.relpath(path, directory)), quote=True)


def still(project, name, fixture):
    directory = project/'benchmarks'/name
    report = yaml.safe_load((directory/'benchmark.yaml').read_text())
    case = next(c for c in report['cases'] if c['fixture'] == fixture and c['stage'] == 'baseline')
    attempts = report['results'][case['id']]
    attempt = next(item for item in attempts if item['status'] == 'completed')
    return read_job(project/attempt['job']), directory/case['fixtures']['reference']


def references(project, manifest, directory, video):
    if video == VIDEOS[0]:
        return project/'fixtures'/'phase3b-motion'/'reference'
    generate = runpy.run_path(str(Path(__file__).with_name('video-acceptance.py')))['clean_frame']
    truth = directory/'vfr-reference'
    truth.mkdir(exist_ok=True)
    for row in manifest.rows():
        clean = generate(row['frame_index'], (row['width'], row['height']))
        source = read_image(manifest.artifact(row['frame_path']))
        mask = read_image(manifest.artifact(row['mask_path'])).convert('L')
        if Image.composite(source, clean, mask).tobytes() != source.convert('RGB').tobytes():
            raise ValueError('Reconstructed VFR reference disagrees with undamaged source pixels')
        destination = truth/f'{row["frame_id"]}.png'
        if not destination.exists():
            clean.save(destination)
        elif read_image(destination).tobytes() != clean.tobytes():
            raise ValueError('Published VFR reference changed')
    return truth


def spatial(inputs, truth, output, seconds):
    mask = np.asarray(inputs.mask) != 0
    expected = np.asarray(truth.convert('RGB'))
    actual = np.asarray(output.convert('RGB'))
    truth_lab, truth_edge = lab_and_edge(expected)
    actual_lab, actual_edge = lab_and_edge(actual)
    delta = actual_lab - truth_lab
    result = quality_metrics(truth, inputs.source, output, inputs.mask)
    return {**result, 'chroma': average(np.linalg.norm(delta[..., 1:], axis=2), mask),
            'luma': average(np.abs(delta[..., 0]), mask),
            'edge': average(np.abs(actual_edge - truth_edge), mask_boundary(mask, 2)),
            'processing_ms': seconds*1000}


def comparison(directory, name, inputs, truth_path, variants):
    truth = read_image(truth_path)
    entries = {BASE: (inputs.baseline, None), **{key: (read_image(Path(record['path'])), record)
                                                 for key, record in variants.items()}}
    metrics = {key: spatial(inputs, truth, image, record['processing_seconds'] if record else 0)
               for key, (image, record) in entries.items()}
    figures = []
    panels = []
    ordered = [('damaged', inputs.source), ('reference', truth),
               *((key, entry[0]) for key, entry in entries.items())]
    for method, image in ordered:
        path = f'images/{name}-{method}-full.png'
        image.save(directory/path)
        panels.append(f'<figure><figcaption>{method}</figcaption><a href="{path}">'
                      f'<img src="{path}" alt="{method} full image"></a></figure>')
    figures.append(f'<details><summary>Full images</summary><div class="grid">{"".join(panels)}</div></details>')
    mask = np.asarray(inputs.mask)
    count, _, components, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for component, (x, y, w, h, _) in enumerate(components[1:count], 1):
        crop = (max(0, x-12), max(0, y-12), min(truth.width, x+w+12), min(truth.height, y+h+12))
        panels = []
        for method, image in ordered:
            expected, actual = (np.asarray(im.crop(crop).convert('RGB'), dtype=np.int16)
                                for im in (truth, image))
            heat = np.minimum(np.abs(actual-expected).mean(axis=2)*2, 255).astype(np.uint8)
            heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            stem = f'{name}-{component}-{method}'
            for suffix, asset in [('crop', image.crop(crop)), ('error', Image.fromarray(heat_rgb))]:
                asset.save(directory/'images'/f'{stem}-{suffix}.png')
            panels.append(f'<figure><figcaption>{method}</figcaption>'
                          f'<img src="images/{stem}-crop.png" alt="{method} repair crop">'
                          f'<img src="images/{stem}-error.png" alt="{method} absolute error against reference"></figure>')
        figures.append(f'<h4>Repair region {component}</h4><div class="grid">{"".join(panels)}</div>')
    return {'case': name, 'reference': str(truth_path), 'inputs': inputs.hashes,
            'variants': variants, 'spatial': metrics}, ''.join(figures)


def temporal_summary(record):
    rows = [row for row in record['transitions'] if row['score'] is not None]
    return {'transition_score': mean(row['score'] for row in rows),
            'repair_residual': mean(row['raw']['masked_rgb_error'] for row in rows),
            'repair_to_skip': mean(row['score'] for row in rows if row['transition'] == 'repaired to original'),
            'events': {f'{float(Fraction(event["pts"])):.3f}': event['peak_score']
                       for event in record['ranked_frames']}}


def video_results(project, directory, config, video, suite, methods):
    with Manifest.open(project/'videos'/video) as manifest:
        jobs = {index: read_job(job, digest) for index, job, digest in video_jobs(manifest) if job}
        variants = {index: {method: publish(inputs, suite, method, settings) for method, settings in methods.items()}
                    for index, inputs in jobs.items()}
        truth = references(project, manifest, directory, video)
        media, temporal = {}, {}
        baseline = read_receipt(manifest, 'master')
        for method in (BASE, *methods):
            selector = f'{suite}/{method}'
            labels = {profile: profile if method == BASE else f'{profile}-{suite}-{method}'
                      for profile in ('preview', 'master')}
            records = {}
            for profile, label in labels.items():
                if method != BASE:
                    args = dict(output_profile=profile, output_name=label, variant=selector, replace=False,
                                partial_preview=False, audio=None, crf=None, preset=None,
                                magnify=False, show_masks=False, annotate=False)
                    execute(manifest, 'video-assemble', args, config)
                checked = verify_published(manifest, label)
                records[profile] = read_receipt(manifest, label)
                if [row['pts'] for row in records[profile]['plan']['frames']] != [
                        row['pts'] for row in baseline['plan']['frames']]:
                    raise ValueError('Variant assembly changed source PTS')
                if profile == 'master' and checked['lossless_frames_verified'] != len(baseline['plan']['frames']):
                    raise ValueError('Variant assembly did not verify all lossless frames')
                for row in records[profile]['plan']['frames']:
                    if row['state'] == 'skipped' and row['original_sha256'] != row['selected_sha256']:
                        raise ValueError('Variant assembly changed a skipped frame')
            diagnostic_path = directory/'temporal'/video/method
            diagnostic = run_diagnostics(manifest, diagnostic_path, MotionOptions(),
                                         master=labels['master'], truth=truth, top=4)
            temporal[method] = temporal_summary(diagnostic)
            media[method] = {profile: records[profile]['output'] for profile in records}
        cases = [comparison(directory, f'{video}-{index:02d}', inputs, truth/f'frame-{index:09d}.png',
                            variants[index]) for index, inputs in jobs.items()]
    return cases, {'temporal': temporal, 'media': media}


def table(columns, rows):
    headings = ''.join(f'<th>{escape(str(name))}</th>' for name in columns)
    body = ''.join('<tr>'+''.join(f'<td>{f"{value:.3f}" if isinstance(value,float) else escape(str(value))}</td>'
                                  for value in row)+'</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>'


def render(directory, cases, videos, methods):
    content = ['<h1>Phase 4B spatial repair comparison</h1><p>Saved repairs were processed on CPU. Reference frames '
               'were used only to measure error. The second image of each pair shows absolute RGB error against '
               'the reference, with brighter colors indicating larger errors.</p>',
               '<p><a href="results.json">Measurements, timings, settings, hashes, and media paths</a></p>']
    files = videos[VIDEOS[0]]['media']
    content += ['<h2>Sailboat playback</h2>',
                PLAYER.replace('MEDIA', json.dumps({key: link(directory, data['preview'])
                                                   for key, data in files.items()}))]
    content.append('<h2>Temporal measurements</h2><p>Masked RGB residual measures frame-difference error versus '
                   'undamaged references. Transition scores are Phase 4A weighted local Lab and gradient differences. '
                   'The table averages all repair-related transitions and separately reports repair-to-skip transitions.</p>')
    for name, video in videos.items():
        temporal, media = video['temporal'], video['media']
        times = sorted(temporal[BASE]['events'])
        content += [f'<h3>{name}</h3>',
                    table(('Method', 'Masked RGB residual', 'Transition score', 'Repair-to-skip score', *times),
                          [(method, row['repair_residual'], row['transition_score'], row['repair_to_skip'],
                            *(row['events'].get(time) for time in times)) for method, row in temporal.items()])]
        content.append('<ul>'+''.join(f'<li>{method} · <a href="{link(directory, paths["preview"])}">preview</a>'
                                      f' · <a href="{link(directory, paths["master"])}">lossless master</a>'
                                      f' · <a href="temporal/{name}/{method}/diagnostics.json">temporal ledger</a></li>'
                                      for method, paths in media.items())+'</ul>')
    content += ['<h2>Spatial measurements and crops</h2>',
                '<p>Lower errors are better. Boundary gradient error uses a two-pixel band around the approved mask. '
                'Zero changed outside pixels is verified against the original source on every candidate PNG and '
                'through pixel-exact decoding of the FFV1 masters.</p>']
    for row, figures in cases:
        name = row['case']
        metrics = row['spatial']
        content += [f'<h3>{name}</h3>', table(('Method', *HEADINGS.values()),
                    [(method, *(data[key] for key in HEADINGS)) for method, data in metrics.items()]), figures]
    timings = {method: [row['spatial'][method]['processing_ms'] for row, _ in cases] for method in methods}
    content += ['<h2>CPU processing time</h2><p>Per-image method time excludes PNG I/O and video encoding. '
                'First-use OpenCV initialization is included where it occurred.</p>',
                table(('Method', 'Mean ms', 'Minimum ms', 'Maximum ms'),
                      [(method, mean(values), min(values), max(values)) for method, values in timings.items()])]
    notes = directory/'observations.html'
    if notes.is_file():
        content.insert(2, notes.read_text())
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Phase 4B spatial repair comparison</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:1240px;margin:auto;padding:1.5rem;color:#18232d;background:#f5f8fa}
h2{margin-top:2.2rem} h3{margin-top:1.6rem} a{color:#17537e} .scroll{overflow:auto} table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:.45rem .65rem;border-bottom:1px solid #ced9df} th{background:#e8eef1}
.grid{display:flex;flex-wrap:wrap;gap:.65rem;margin:0 0 1.4rem} figure{margin:0;flex:1 1 135px;max-width:46%}
figure img,video{width:100%;display:block} img{image-rendering:pixelated;margin-bottom:3px} video{background:#111}
figcaption{font-weight:600;overflow-wrap:anywhere} button,select{font:inherit;margin:.3rem}.grid video{min-width:190px}
</style>'''
    atomic_bytes(directory/'report.html', (html+''.join(content)+'</html>').encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='pvrs')
    parser.add_argument('--suite', default='phase4b')
    args = parser.parse_args()
    project = resolve_project(projects_directory(), args.project).resolve()
    directory = project/'benchmarks'/f'{args.suite}-spatial'
    config = configuration_directory()
    methods = load_methods(config/'postprocessing.yaml')
    variant_parts(f'{args.suite}/poisson')
    (directory/'images').mkdir(parents=True, exist_ok=True)
    videos, cases = {}, []
    for video in VIDEOS:
        results, videos[video] = video_results(project, directory, config, video, args.suite, methods)
        cases.extend(results)
    for name, fixture in STILLS:
        inputs, truth = still(project, name, fixture)
        variants = {method: publish(inputs, args.suite, method, settings) for method, settings in methods.items()}
        cases.append(comparison(directory, fixture, inputs, truth, variants))
    result = {'methods': methods, 'cases': [row for row, _ in cases], 'videos': videos, 'inference_requests': 0}
    atomic_bytes(directory/'results.json', json.dumps(result, indent=2, allow_nan=False).encode())
    render(directory, cases, videos, methods)
    print(directory/'report.html')


if __name__ == '__main__':
    main()
