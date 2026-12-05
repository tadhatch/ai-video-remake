"""Benchmark confidence-gated temporal repair and generate an offline comparison."""
import argparse
from collections import Counter
from dataclasses import replace
from html import escape
import json
from pathlib import Path
import runpy
from statistics import mean
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from app import assembly_media
from app.benchmark_report import read_image
from app.config import configuration_directory, projects_directory
from app.jobs import resolve_project
from app.postprocess import load_methods, publish, read_job
from app.postprocess_cli import video_jobs
from app.temporal_metrics import MotionOptions
from app.temporal_repair import METHODS, load_options
from app.temporal_repair_cli import generate
from app.video_assembly import Assembly, read_receipt, verify_published
from app.video_assembly_cli import execute
from app.video_manifest import Manifest, atomic_bytes
from app.video_media import digest
from app.video_temporal import run_diagnostics

ROOT = Path(__file__).parent
SPATIAL = runpy.run_path(str(ROOT/'postprocess-acceptance.py'))
FIXTURE = runpy.run_path(str(ROOT/'temporal-repair-fixture.py'))
BASE = 'baseline'
VARIANTS = (BASE, 'poisson', *METHODS, 'combined-blend', 'combined-color')
DEMOS = ('phase3b-motion', 'phase3b-vfr', 'phase4c-controls', 'phase4c-motion-controls')
LABELS = dict(zip(VARIANTS, ('Baseline', 'Screened Poisson', 'Temporal blend', 'Temporal color',
                            'Poisson + temporal blend', 'Poisson + temporal color')))


def reference_movie(directory, reference, preview):
    if directory.is_file():
        return
    plan = Assembly.from_receipt(preview['plan'])
    frames = [replace(frame, selected=reference/f'frame-{frame.index:09d}.png') for frame in plan.frames]
    plan = replace(plan, frames=frames, tracks=[])
    with TemporaryDirectory(dir=directory.parent) as temporary:
        stage = Path(temporary)
        output = stage/'truth.mp4'
        assembly_media.run(assembly_media.encoder_command(plan, stage, output))
        output.rename(directory)


def publication(manifest, config, profile, name, selector):
    args = dict(output_profile=profile, output_name=name, variant=selector, replace=False, partial_preview=False,
                audio=None, crf=None, preset=None, magnify=False, show_masks=False, annotate=False)
    if not read_receipt(manifest, name):
        execute(manifest, 'video-assemble', args, config)
    receipt = read_receipt(manifest, name)
    verification = verify_published(manifest, name)
    if receipt['plan']['settings'].get('variant') != selector:
        raise ValueError('Unexpected variant for verified output')
    if profile == 'master' and verification['lossless_frames_verified'] != len(receipt['plan']['frames']):
        raise ValueError('Master failed lossless frame verification')
    return receipt


def spatial_case(inputs, reference, record):
    truth = read_image(reference)
    output = read_image(Path(record['path'])) if record else inputs.baseline
    result = SPATIAL['spatial'](inputs, truth, output, record['processing_seconds'] if record else 0)
    mask = np.asarray(inputs.mask) != 0
    truth_rgb, output_rgb, baseline = (np.asarray(image.convert('RGB'), dtype=np.float32)
                                      for image in (truth, output, inputs.baseline))
    truth_error = np.abs(output_rgb-truth_rgb).mean(axis=2)
    old_error = np.abs(baseline-truth_rgb).mean(axis=2)
    # An evaluation-only flag for pixels made substantially less faithful by the intervention.
    result['new_error_over_15_percent'] = 100*float(((truth_error-old_error > 15) & mask).sum()/mask.sum())
    return result


def collect(project, location, name, config, control=None):
    all_options = load_options(config/'temporal-repair.yaml')
    poisson = load_methods(config/'postprocessing.yaml', ['poisson'])['poisson']
    with Manifest.open(project/'videos'/name) as manifest:
        jobs = {i: read_job(job, checksum) for i, job, checksum in video_jobs(manifest) if job}
        suites = {BASE: None}
        spatial_suite = 'phase4b' if control is None else 'phase4c-spatial'
        poisson_selector = f'{spatial_suite}/poisson'
        suites['poisson'] = poisson_selector
        records = {'poisson': {index: publish(inputs, spatial_suite, 'poisson', poisson)
                               for index, inputs in jobs.items()}}
        for suite, prefix, spatial in [('phase4c', 'temporal', None), ('phase4c-combined', 'combined', poisson_selector)]:
            generated = generate(manifest, suite, METHODS, all_options, spatial)
            for method in METHODS:
                label = method.replace('temporal', prefix)
                suites[label] = f'{suite}/{method}'
                records[label] = {r['context']['target']['frame_index']: r for r in generated if r['method'] == method}
        # References enter only after all variants have been computed.
        if control:
            data = json.loads(control.read_text())
            truth = control.parent/data['truth_frames']
            for file, hashes in data['frame_hashes'].items():
                expected = hashes.get('ground_truth', hashes.get('truth'))
                if digest(truth/Path(file).with_suffix('.png')) != expected:
                    raise ValueError('Synthetic ground truth changed')
            events = data['injected_events']
        else:
            truth = SPATIAL['references'](project, manifest, location, name)
            events = {}
        summaries, media = {}, {}
        for label, selector in suites.items():
            published = {}
            for profile in ('preview', 'master'):
                if label == BASE:
                    publication_name = profile
                else:
                    publication_name = f'{profile}-{selector.replace("/", "-")}'
                published[profile] = publication(manifest, config, profile, publication_name, selector)
            if label == BASE:
                baseline = published
            for profile, result in published.items():
                expected = baseline[profile]['verification']
                measured = result['verification']
                for key in ('pts_ticks', 'playback_duration_ticks', 'frame_count', 'tracks'):
                    if measured[key] != expected[key]:
                        raise ValueError(f'Assembly variant changed {key}')
                if any(frame['state'] == 'skipped' and frame['original_sha256'] != frame['selected_sha256']
                       for frame in result['plan']['frames']):
                    raise ValueError('Assembly changed a skipped frame')
            diagnostic = run_diagnostics(manifest, location/'temporal'/name/label, MotionOptions(),
                                         master=published['master']['name'], truth=truth, top=4)
            frames = {str(index): spatial_case(inputs, truth/f'frame-{index:09d}.png',
                                                records.get(label, {}).get(index)) for index, inputs in jobs.items()}
            if any(row['outside_changed_pixels'] for row in frames.values()):
                raise ValueError('Temporal benchmark changed an outside-mask pixel')
            stage_records = records.get(label, {})
            regions = Counter(region['state'] for record in stage_records.values()
                              for region in record.get('regions', []))
            total_regions = sum(regions.values())
            active = regions['accepted'] / total_regions if total_regions else None
            rejections = Counter(region['reason'] for record in stage_records.values()
                                 for region in record.get('regions', []) if region['state'] == 'rejected')
            target_pixels = sum(record.get('mask_pixels', 0) for record in stage_records.values())
            accepted_pixels = sum(record.get('accepted_pixels', 0) for record in stage_records.values())
            summaries[label] = {'spatial': {key: mean(row[key] for row in frames.values()) for key in
                                 ('mae', 'chroma', 'luma', 'edge', 'boundary_mae', 'new_error_over_15_percent',
                                  'processing_ms')}, 'frames': frames, 'temporal': SPATIAL['temporal_summary'](diagnostic),
                                 'regions': dict(regions), 'region_acceptance_fraction': active,
                                 'rejection_reasons': dict(rejections), 'accepted_pixels': accepted_pixels,
                                 'mask_pixels': target_pixels, 'variants': stage_records}
            if label.startswith('combined'):
                summaries[label]['spatial']['processing_ms'] += summaries['poisson']['spatial']['processing_ms']
            media[label] = {profile: item['output'] for profile, item in published.items()}
        ref_video = location/f'{name}-reference.mp4'
        reference_movie(ref_video, truth, baseline['preview'])
        media['reference'] = {'preview': str(ref_video)}
        visual = []
        for index, inputs in jobs.items():
            key = str(index)
            _, crops = SPATIAL['comparison'](location, f'{name}-{index:02}', inputs, truth/f'frame-{index:09d}.png',
                                           {label: values[index] for label, values in records.items()})
            confidence_assets = []
            for label in (*METHODS, 'combined-blend', 'combined-color'):
                entry = records[label][index]
                raw = read_image(Path(entry['path']).with_name('confidence.png')).convert('L')
                mask = inputs.mask
                array = np.asarray(raw)
                selected = (array > 0) & (np.asarray(mask) != 0)
                # Regions rejected as a whole are shown as rejected even if some pixels had useful flow.
                region_ids = {item['label'] for item in entry['regions'] if item['state'] == 'accepted'}
                _, labels = cv2.connectedComponents(np.asarray(mask))
                accepted = selected & np.isin(labels, list(region_ids))
                overlay = np.zeros((*array.shape, 3), np.uint8)
                overlay[np.asarray(mask) != 0] = (190, 58, 42)
                overlay[accepted] = (10, 110, 85)
                overlay[..., 1][accepted] = np.maximum(array[accepted], 110)
                x0, y0, x1, y1 = mask.getbbox()
                crop = (max(0, x0-10), max(0, y0-10), min(mask.width, x1+10), min(mask.height, y1+10))
                filename = f'{name}-{index:02}-{label}-confidence.png'
                Image.fromarray(overlay).crop(crop).save(location/'images'/filename)
                reasons = ', '.join(sorted({region['reason'] for region in entry['regions']}))
                confidence_assets.append(f'<figure><figcaption>{label}<br>{escape(reasons)}</figcaption>'
                                         f'<img src="images/{filename}" alt="Accepted and rejected repair pixels"></figure>')
            visual.append(f'<h4>Frame {index} {escape(events.get(key, ""))}</h4>{crops}'
                          f'<div class="grid">{"".join(confidence_assets)}</div>')
    return {'summary': summaries, 'media': media}, ''.join(visual)


def horizontal_chart(summary, field, title, category):
    scale = max(data[category][field] for data in summary.values()) or 1
    bars = ''.join(f'<div class="bar"><span>{LABELS[key]}</span><meter min="0" max="{scale}" '
                   f'value="{value[category][field]}"></meter><span>{value[category][field]:.2f}</span></div>'
                   for key, value in summary.items())
    return f'<div><h4>{title}</h4>{bars}</div>'


def render(directory, results, visual):
    link, table = SPATIAL['link'], SPATIAL['table']
    content = ['<h1>Phase 4C temporal repair comparison</h1>',
               '<p>Local CPU benchmark using saved real repairs and synthetic controls. '
               'References were used only for evaluation.</p><p><a href="results.json">Detailed measurements '
               'and provenance</a></p>']
    notes = directory/'observations.html'
    if notes.is_file():
        content.append(notes.read_text())
    names = ''.join(f'<option>{name}</option>' for name in results)
    sources = {name: {key: link(directory, role['preview']) for key, role in data['media'].items()}
               for name, data in results.items()}
    player = SPATIAL['PLAYER'].replace('MEDIA', json.dumps(sources[DEMOS[0]]))
    player += f'<script type="application/json" id="fixtures">{json.dumps(sources)}</script>'
    player += """<script>
    const fixtures = JSON.parse(document.querySelector('#fixtures').textContent);
    document.querySelector('#fixture').addEventListener('change', e => {
      baseline.pause(); candidate.pause();
      const selected = fixtures[e.target.value];
      baseline.src = selected.baseline; candidate.src = selected[variants.value]; target=0;
      for (const key of Object.keys(sources)) delete sources[key];
      Object.assign(sources, selected);
    });
    </script>"""
    content += [f'<h2>Playback</h2><label>Fixture <select id="fixture">{names}</select></label>', player,
                '<p>Use the time buttons for the sailboat artifacts. Select the reference in the candidate menu '
                'to compare against undamaged playback.</p>']
    for name, data in results.items():
        summary = data['summary']
        content += [f'<section><h2>{name}</h2>',
                    '<div class="charts">'+horizontal_chart(summary, 'mae', 'Masked RGB MAE', 'spatial')
                    +horizontal_chart(summary, 'repair_to_skip', 'Repair-to-skip score', 'temporal')+'</div>',
                    table(('Method', 'RGB MAE', 'Chroma', 'Luminance', 'Boundary gradients', 'Boundary RGB jump',
                           'Temporal RGB residual', 'Repair-to-skip', 'Accepted / rejected regions',
                           'Approved pixel coverage', 'Mean CPU ms', 'New error +15 (%)'),
                          [(LABELS[label], *(row['spatial'][key] for key in
                            ('mae', 'chroma', 'luma', 'edge', 'boundary_mae')), row['temporal']['repair_residual'],
                            row['temporal']['repair_to_skip'],
                            (f'{row["regions"].get("accepted", 0)} / {row["regions"].get("rejected", 0)} '
                             f'({100*row["region_acceptance_fraction"]:.0f}% accepted)')
                            if row['regions'] else '—',
                            f'{100*row["accepted_pixels"]/row["mask_pixels"]:.1f}%' if row['mask_pixels'] else '—',
                            row['spatial']['processing_ms'], row['spatial']['new_error_over_15_percent'])
                           for label, row in summary.items()])]
        content.append('<ul>'+''.join(
            f'<li>{label} · <a href="{link(directory, paths["preview"])}">preview</a>'
            + (f' · <a href="{link(directory, paths["master"])}">master</a> · '
               f'<a href="temporal/{name}/{label}/diagnostics.json">diagnostics</a>' if 'master' in paths else '')
            + '</li>' for label, paths in data['media'].items())+'</ul>')
        content += ['<details><summary>Magnified regions, reference error maps and confidence</summary>'
                    '<p>In confidence maps, red marks rejected mask pixels. Green intensity shows accepted '
                    'confidence. Outside the approved mask is black. New error +15 counts mask pixels whose '
                    'RGB MAE increased by over 15 relative to baseline, a diagnostic for new artifacts.</p>',
                    visual[name], '</details></section>']
    style = """<style>
    body{font:15px/1.5 system-ui,sans-serif;margin:2rem auto;padding:0 1rem;max-width:1250px;background:#f8fafb;color:#1b2933}
    section{margin-top:2.25rem} table{width:100%;border-collapse:collapse} th,td{padding:.45em;text-align:left;border-bottom:1px solid #cbd4dc}
    th{background:#e9eff2}.scroll{overflow:auto}.grid,.charts{display:flex;flex-wrap:wrap;gap:.65rem}
    .grid figure,.charts>div{margin:0;flex:1 1 138px}.grid img,.grid video{width:100%;display:block} img{image-rendering:pixelated}
    video{background:#111}.bar{display:grid;grid-template-columns:10em 1fr 4em;align-items:center;gap:.5em}
    meter{width:100%} button,select{margin:.4em} a{color:#165579}
    </style>"""
    html = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">' \
           '<title>Phase 4C temporal comparison</title>'+style+''.join(content)+'</html>'
    atomic_bytes(directory/'report.html', html.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='pvrs')
    args = parser.parse_args()
    project = resolve_project(projects_directory(), args.project).resolve()
    directory = project/'benchmarks'/'phase4c-temporal-repair'
    (directory/'images').mkdir(parents=True, exist_ok=True)
    config = configuration_directory()
    controls = {DEMOS[2]: project/'fixtures'/'phase4a-controls'/'control.json',
                DEMOS[3]: FIXTURE['make_fixture'](project/'fixtures'/'phase4c-motion-controls')}
    results, visual = {}, {}
    for name in DEMOS:
        control = controls.get(name)
        if control:
            FIXTURE['register_simulated'](project, project/'videos'/name, control, config)
        results[name], visual[name] = collect(project, directory, name, config, control)
    atomic_bytes(directory/'results.json', json.dumps({'videos': results, 'inference_requests': 0},
                                                      indent=2, allow_nan=False).encode())
    render(directory, results, visual)
    print(directory/'report.html')


if __name__ == '__main__':
    main()
