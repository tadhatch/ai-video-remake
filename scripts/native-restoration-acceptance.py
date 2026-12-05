"""Prepare synthetic native restoration fixtures or evaluate saved inference outputs."""
import argparse
from fractions import Fraction
from html import escape
import json
from pathlib import Path
import runpy
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from app.benchmark_report import quality_metrics
from app.config import projects_directory
from app.jobs import now, write_yaml
from app.native_restore import render_clip
from app.native_video import write
from app.temporal_metrics import MotionOptions, Sample, lab_and_edge, measure_pair
from app.video_manifest import Manifest
from app.video_media import digest, frame_inventory, probe_video
from app.video_repair import inspect, project_file


CASES = ('stationary', 'moving', 'intermittent', 'empty')


def prepare(root):
    controls = root/'phase4a-controls'
    generator = runpy.run_path(str(Path(__file__).with_name('temporal-acceptance.py')))
    generator['create_fixture'](controls.resolve(), Fraction(12), 4, (320, 192))
    for case in CASES:
        directory = root/'phase6c'/case
        if (directory/'masks.json').exists():
            continue
        for name in ('truth', 'masks', 'damaged'):
            (directory/name).mkdir(parents=True, exist_ok=True)
        for index in range(5):
            frame_id = f'frame-{index:09d}.png'
            with Image.open(controls/'truth'/f'frame-{9+index:09d}.png') as frame:
                reference = frame.convert('RGB')
            mask = Image.new('L', reference.size)
            if case != 'empty' and (case != 'intermittent' or index % 2 == 0):
                x = 120+index*7 if case == 'moving' else 130
                ImageDraw.Draw(mask).rectangle((x, 85, x+26, 105), fill=255)
            source = Image.composite(Image.new('RGB', reference.size, (30, 30, 30)), reference, mask)
            for name, image in [('truth', reference), ('masks', mask), ('damaged', source)]:
                image.save(directory/name/frame_id)
        video = directory/'source.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-framerate', '12', '-i',
                        str(directory/'damaged'/'frame-%09d.png'), '-an', '-c:v', 'libx264rgb',
                        '-crf', '0', '-pix_fmt', 'rgb24', str(video)], check=True)
        metadata, _ = probe_video(video)
        stream = metadata['video']
        entries = [{'index': i, 'pts': str(pts*Fraction(stream['time_base'])),
                    'mask': f'masks/frame-{i:09d}.png'} for i, pts, _, _, _ in frame_inventory(video, stream)]
        write(directory/'masks.json', {'source_sha256': metadata['sha256'], 'frames': entries})
    project_file_path = root.parent/'project.yaml'
    if not project_file_path.exists():
        write_yaml(project_file_path, {'name': root.parent.name,
                                       'source': str(root/'phase6c'/'stationary'/'source.mp4'), 'created_at': now()})


def export_baseline(project, case, destination):
    with Manifest.open(project/'videos'/f'phase6c-{case}') as manifest:
        manifest.verify_source()
        rows = list(manifest.rows())
        current = manifest.setting('last_repair')
        if len(rows) != 5 or any(inspect(manifest, row)[0] not in ('completed', 'skipped') for row in rows):
            raise ValueError('Baseline requires five verified Juggernaut repair or skip records')
        destination.mkdir(parents=True, exist_ok=False)
        hashes = []
        elapsed = []
        for row in rows:
            if row['repair_status'] == 'completed':
                if not current or row['repair_key'] != current['key']:
                    raise ValueError('Baseline repair settings are stale')
                selected = project_file(manifest, row['output_path'])
                attempt = manifest.db.execute('SELECT elapsed_seconds FROM repair_attempts WHERE id=?',
                                              (row['repair_attempt_id'],)).fetchone()
                elapsed.append(attempt[0] if attempt else None)
            else:
                selected = manifest.artifact(row['frame_path'])
            output = destination/f"{row['frame_index']:03d}.png"
            shutil.copyfile(selected, output)
            hashes.append(digest(output))
        write(destination/'baseline.json', {'source_sha256': manifest.metadata['sha256'],
                                             'hashes': hashes, 'repair_seconds': elapsed,
                                             'repair_settings': current, 'engine': 'independent-frame'})


def evaluate(project, case, baseline):
    fixture = project/'fixtures'/'phase6c'/case
    job = project/'native-video'/f'phase6c-{case}'
    result = json.loads((job/'job.json').read_text())
    original = json.loads((baseline/'baseline.json').read_text())
    stream = probe_video(fixture/'source.mp4')[0]['video']
    time_base = Fraction(stream['time_base'])
    if (result['status'] != 'completed' or original['source_sha256'] != result['spec']['source_sha256']
            or digest(fixture/'source.mp4') != original['source_sha256']):
        raise ValueError('Comparison requires verified results from the same source')
    for name, sha in result['outputs'].items():
        if digest(job/name) != sha:
            raise ValueError('Native output identity changed')
    if [digest(baseline/f'{i:03d}.png') for i in range(5)] != original['hashes']:
        raise ValueError('Baseline output identity changed')
    output = job/'acceptance'
    output.mkdir(exist_ok=True)
    mapping = result['spec']['frame_mapping']
    metrics, previous, panels = [], {}, []
    truth_dir = output/'truth'
    truth_dir.mkdir(exist_ok=True)
    for index, frame in enumerate(mapping):
        name = f'frame-{index:09d}.png'
        filename = f'{index:03d}.png'
        roles = {key: path for key, path in [('reference', fixture/'truth'/name),
                 ('damaged', job/'source'/filename), ('native', job/'generated'/filename),
                 ('juggernaut', baseline/filename)]}
        images = {}
        for key, path in roles.items():
            with Image.open(path) as image:
                images[key] = image.convert('RGB')
        with Image.open(job/'authoritative-masks'/filename) as image:
            mask = image.copy()
        images['reference'].save(truth_dir/filename)
        row = {'index': index, 'source_pts': frame['source_pts'], 'methods': {}}
        for method in ('native', 'juggernaut'):
            spatial = quality_metrics(images['reference'], images['damaged'], images[method], mask)
            selected = np.asarray(mask) != 0
            _, truth_edges = lab_and_edge(np.asarray(images['reference']))
            _, output_edges = lab_and_edge(np.asarray(images[method]))
            spatial['masked_edge_magnitude_mae'] = (float(np.abs(output_edges-truth_edges)[selected].mean())
                                                    if selected.any() else None)
            if spatial['outside_changed_pixels']:
                raise ValueError(f'{method} changed unmasked pixels on frame {index}')
            sample = Sample(index, Fraction(frame['source_pts']), bool(mask.getbbox()),
                            np.asarray(images['damaged']), np.asarray(images[method]), np.asarray(mask) != 0,
                            np.asarray(images['reference']))
            temporal = measure_pair(previous[method], sample, MotionOptions())[0] if method in previous else None
            previous[method] = sample
            row['methods'][method] = {'spatial': spatial, 'temporal': temporal}
        metrics.append(row)
        box = mask.getbbox()
        if box:
            left, top, right, bottom = box
            box = (max(0, left-12), max(0, top-12), min(mask.width, right+12), min(mask.height, bottom+12))
        else:
            box = (0, 0, mask.width, mask.height)
        columns = []
        for key, image in images.items():
            image.crop(box).resize(((box[2]-box[0])*2, (box[3]-box[1])*2), Image.Resampling.NEAREST).save(
                output/f'{index}-{key}.png')
            columns.append(f'<figure><figcaption>{key}</figcaption><img src="{index}-{key}.png" alt="{key}"></figure>')
        panels.append(f'<h3>Frame {index} · {escape(frame["source_pts"])} s</h3><section>{"".join(columns)}</section>')
    for directory, name in [(truth_dir, 'reference.mp4'), (baseline, 'juggernaut.mp4')]:
        path = output/name
        if not path.exists():
            render_clip(directory, path, mapping, time_base)
    evidence = {'case': case, 'frames': metrics, 'native_execution_seconds': result.get('execution_seconds'),
                'baseline_repair_seconds': original['repair_seconds'], 'verified_lossless_output': 'restored-lossless.mp4',
                'native_resource_summary': json.loads((job/'resource-summary.json').read_text())
                if (job/'resource-summary.json').exists() else None}
    write(output/'results.json', evidence)
    (output/'report.html').write_text('''<!doctype html><meta charset="utf-8"><title>Native restoration acceptance</title>
<style>body{font:16px system-ui}section{display:flex;flex-wrap:wrap}video{width:30%}figure{margin:8px}</style>
<h1>Native restoration acceptance</h1>
<p>Native · independent-frame Juggernaut · undamaged reference</p>
<video controls src="../generated.mp4"></video><video controls muted src="juggernaut.mp4"></video>
<video controls muted src="reference.mp4"></video>
<p><a href="results.json">Spatial and temporal metrics and resource usage</a></p>
<script>
const videos = [...document.querySelectorAll('video')];
for (const a of videos) {
  const others = videos.filter(b => b !== a);
  a.onplay = () => others.forEach(b => { if (b.paused) { b.currentTime = a.currentTime; b.play().catch(() => {}); } });
  a.onpause = () => others.forEach(b => { if (!b.paused) b.pause(); });
  a.onseeked = () => others.forEach(b => { if (Math.abs(b.currentTime - a.currentTime) > .01) b.currentTime = a.currentTime; });
}
</script>''' + ''.join(panels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'export-baseline', 'evaluate'))
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    project = projects_directory()/'pvrs'
    if args.action == 'prepare':
        prepare(project/'fixtures')
    elif not args.case or not args.baseline:
        parser.error('--case and --baseline are required')
    elif args.action == 'export-baseline':
        export_baseline(project, args.case, args.baseline)
    else:
        evaluate(project, args.case, args.baseline)


if __name__ == '__main__':
    main()
