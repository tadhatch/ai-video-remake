"""Deterministic Phase 7D.1 fixture, plan checks and scenario report."""
import argparse
from fractions import Fraction
from html import escape
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from .long_video_cli import read_plan
from .native_video import write
from .scaling_fixture import SIZE, frame
from .video_media import digest, frame_inventory, probe_video

COUNT = 240
LONG_COUNT = 1440
FPS = 12
SEED = 42
SCENARIOS = {'isolated': (10, 110, 239), 'short': range(65, 70),
             'sustained': range(140, 156), 'ownership-boundary': range(25, 33)}


LONG_SCENARIOS = {'isolated': (10, 200, 490, 1000, 1439),
                  'short': (*range(65, 70), *range(1100, 1105)),
                  'sustained': (*range(274, 338), *range(700, 745)),
                  'ownership-boundary': range(25, 33)}


def prepare(output, count=COUNT):
    scenarios = SCENARIOS if count == COUNT else LONG_SCENARIOS
    if output.exists():
        raise ValueError('Choose a new fixture directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    grain = rng.integers(-2, 3, size=(SIZE[1], SIZE[0], 1))
    with TemporaryDirectory(dir=output.parent, prefix='.extended-') as temporary:
        stage = Path(temporary) / 'fixture'
        for group in ('damaged', 'masks', 'truth'):
            (stage / group).mkdir(parents=True, exist_ok=True)
        rows = []
        for index in range(count):
            position = round(40 + 34 * math.sin(index * math.tau / count))
            original, _, _, _ = frame(position)
            light = 5 * math.sin(index * math.tau / count)
            original = Image.fromarray(np.rint(np.clip(np.asarray(original).astype(float) + light + grain,
                                                      0, 255)).astype(np.uint8))
            labels = [name for name, indices in scenarios.items() if index in indices]
            mask = Image.new('L', SIZE)
            bounds = None
            if labels:
                x = 57 + position * 5 // 2
                ImageDraw.Draw(mask).rectangle((x - 9, 91, x + 13, 119), fill=255)
                bounds = mask.getbbox()
                labels.append('moving-edge')
            damaged = Image.composite(Image.new('RGB', SIZE, (29, 29, 29)), original, mask)
            filename = f'frame-{index:09d}.png'
            hashes = {}
            for group, image in (('truth', original), ('damaged', damaged), ('masks', mask)):
                path = stage / group / filename
                image.save(path)
                hashes[group] = digest(path)
            rows.append({'index': index, 'pts': str(Fraction(index, FPS)), 'bounds': bounds,
                         'mask_pixels': 23 * 29 if bounds else 0, 'scenarios': labels, 'sha256': hashes})
        source = stage / 'source.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-framerate', str(FPS), '-i',
                        str(stage / 'damaged/frame-%09d.png'), '-an', '-c:v', 'libx264rgb', '-crf', '0',
                        '-video_track_timescale', '12000', str(source)], check=True)
        metadata, _ = probe_video(source)
        base = Fraction(metadata['video']['time_base'])
        actual = list(frame_inventory(source, metadata['video']))
        if ([row[1] * base for row in actual] != [Fraction(i, FPS) for i in range(count)]
                or any(row[3] is None or row[3] * base != Fraction(1, FPS) for row in actual)):
            raise ValueError('Fixture did not encode the exact 12 FPS timeline')
        write(stage / 'fixture.json', {'seed': SEED, 'source_sha256': digest(source), 'frames': rows})
        stage.rename(output)


def inspect(plan_path, fixture):
    stored = read_plan(plan_path)
    plan = stored['plan']
    fixture_data = json.loads((fixture / 'fixture.json').read_text())
    expected = {'length': 33, 'overlap': 8, 'stride': 25, 'fps': '12', 'dimensions': [512, 288],
                'seed': 42, 'steps': 20, 'strategy': 'fixed', 'ownership': 'interior',
                'machine_profile': 'pc-video', 'model': 'wan-vace-1.3b', 'references': []}
    for key, value in expected.items():
        if plan['configuration'].get(key) != value:
            raise ValueError(f'Unexpected fixture plan configuration: {key}')
    if plan['status'] != 'planned' or len(plan['scenes']) != 1 or plan['source']['sha256'] != fixture_data['source_sha256']:
        raise ValueError('Fixture plan source or scene structure differs')
    rows = []
    changes = []
    previous = None
    for metadata, frame_row, owner in zip(fixture_data['frames'], plan['frames'], plan['output_ownership'], strict=True):
        expected_mask = metadata['mask_pixels']
        if (metadata['index'] != owner['source_index'] or metadata['pts'] != owner['source_pts']
                or metadata['pts'] != frame_row['source_pts'] or frame_row['masked_pixels'] != expected_mask
                or frame_row['mask_sha256'] != metadata['sha256']['masks']
                or bool(expected_mask) != bool(owner['repair_candidates'])
                or bool(expected_mask) == (owner['owner'] == 'source-png')):
            raise ValueError(f'Plan ownership or mask differs at frame {metadata["index"]}')
        row = {**metadata, 'owner': owner['owner'], 'candidates': owner['repair_candidates']}
        if previous and previous['mask_pixels'] and expected_mask and previous['owner'] != row['owner']:
            changes.append([previous['index'], row['index']])
        rows.append(row)
        previous = row
    windows = [{'id': w['id'], 'range': w['source_range'], 'state': w['initial_state'],
                'slots': len(w['model_slots']), 'padding': w['padding_frames']} for w in plan['windows']]
    if (len(rows) not in (COUNT, LONG_COUNT) or not changes or not any(w['state'] == 'skipped' for w in windows)
            or not any(w['padding'] and w['state'] == 'planned' for w in windows)):
        raise ValueError('Fixture does not exercise the required plan cases')
    return {'plan_hash': stored['plan_hash'], 'rows': rows, 'windows': windows,
            'owner_transitions': changes, 'overlap_frames': [r['index'] for r in rows if len(r['candidates']) > 1],
            'workload': plan['workload']}


def mean(values):
    values = [value for value in values if value is not None]
    return {'count': len(values), 'mean': sum(values) / len(values) if values else None}


def review(plan, fixture, root, diagnostic):
    result = inspect(plan, fixture)
    overlap = json.loads(diagnostic.read_text())
    if overlap['plan_hash'] != result['plan_hash']:
        raise ValueError('Overlap report belongs to a different plan')
    result['direct_overlap'] = [{'index': row['index'], 'candidates': row['direct_overlap']}
                                for row in overlap['frames'] if row['direct_overlap']]
    result['modes'] = {}
    count = len(result['rows'])
    links = []
    for mode, key in [('raw', 'V0'), ('adaptive', 'V4'), ('adaptive-luminance', 'V6')]:
        path = json.loads((root / f'{mode}.json').read_text())
        data = json.loads(Path(path['metrics']).read_text())
        if data['plan_hash'] != result['plan_hash'] or data['selection_sha256'] != overlap['selection_sha256']:
            raise ValueError('Correction metrics belong to another selection')
        rows = data['variants'][key]['frames']
        transitions = data['variants'][key]['transitions']
        master = data['videos'][key]['master']
        hashes = [rows[str(index)]['pixel_changes']['rgb_sha256'] for index in range(count)]
        tolerance = master['timestamp_tolerance_seconds']
        if (master['lossless_frames_verified'] != count or master['decoded_rgb_sha256'] != hashes
                or len(master['pts_ticks']) != count
                or master['max_timestamp_error_seconds'] > tolerance
                or abs(Fraction(master['video_duration_seconds']) - Fraction(count, FPS)) > tolerance):
            raise ValueError(f'{mode} master verification differs')
        if data['summary'][key]['effectiveness']['changed_pixels_outside']:
            raise ValueError(f'{mode} changed outside-mask pixels')
        groups = {}
        for scenario in (*SCENARIOS, 'moving-edge', 'adjacent owner change'):
            indices = {r['index'] for r in result['rows'] if scenario in r['scenarios']}
            pairs = [t for t in transitions if ([t['from'], t['to']] in result['owner_transitions']
                     if scenario == 'adjacent owner change' else t['to'] in indices or t['from'] in indices)]
            if scenario == 'adjacent owner change':
                indices = {i for pair in result['owner_transitions'] for i in pair}
            spatial = [rows[str(i)]['vs_truth'] for i in sorted(indices) if rows[str(i)]['vs_truth']]
            groups[scenario] = {
                'frames': len(indices),
                'spatial': {area: {metric: mean([x[area][metric] for x in spatial])
                                   for metric in ('rgb_mae', 'delta_e76', 'luma_edge_mae')}
                            for area in ('mask', 'inner_boundary', 'core')},
                'signed_lab': [mean([x['mask']['signed_lab'][i] for x in spatial]) for i in range(3)],
                'temporal': {kind: {basis: mean([t[basis]['masked_rgb_error'] for t in pairs
                                                if t['type'] == kind and t[basis]])
                                    for basis in ('fixed', 'compensated')}
                             for kind in ('original-to-repaired', 'repaired-to-original', 'repaired-to-repaired')},
            }
        report = Path(path['report']).resolve()
        relative = report.relative_to(root.resolve()).as_posix()
        preview = (report.parent / key / 'comparison.mp4').relative_to(root.resolve()).as_posix()
        links.append(f'<p><a href="{escape(relative)}">{mode} metrics, crops and playback</a></p>'
                     f'<video controls preload="metadata" src="{escape(preview)}"></video>')
        result['modes'][mode] = {'scenarios': groups, 'summary': data['summary'][key],
                                 'verified_frames': master['lossless_frames_verified']}
    navigation = ''.join(f'<button onclick="jump({r["index"]}/{FPS})">Frame {r["index"]}</button> '
                         for r in result['rows'] if r['mask_pixels'])
    switch_buttons = ''.join(f'<button onclick="jump({a}/{FPS})">Owner change {a} → {b}</button> '
                             for a, b in result['owner_transitions'])
    videos = "document.querySelectorAll('video')"
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Extended restoration review</title>
<style>body{{font:16px system-ui;max-width:76rem;margin:2rem auto}}video{{width:31%}}pre{{white-space:pre-wrap}}</style>
<h1>Extended restoration review</h1><p><a href="extended.json">Scenario metrics and ownership ledger</a></p>
<button onclick="play(1)">Play together</button><button onclick="play(.5)">Half speed</button>
<button onclick="{videos}.forEach(v=>v.pause())">Pause</button>
<p>{switch_buttons}</p><p>{navigation}</p>{''.join(links)}
<pre>{escape(json.dumps(result['modes'], indent=2))}</pre>
<script>function jump(t){{{videos}.forEach(v=>v.currentTime=t)}}
function play(r){{const vs=[...{videos}];jump(vs[0].currentTime);vs.forEach(v=>{{v.playbackRate=r;v.play()}})}}</script>"""
    if (root / 'review.html').exists() or (root / 'extended.json').exists():
        raise ValueError('Choose a new report directory')
    write(root / 'extended.json', result)
    (root / 'review.html').write_text(page, encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    preparation = commands.add_parser('prepare')
    preparation.add_argument('fixture', type=Path)
    preparation.add_argument('--count', type=int, choices=(COUNT, LONG_COUNT), default=COUNT)
    for name in ('inspect', 'review'):
        command = commands.add_parser(name)
        command.add_argument('plan', type=Path)
        command.add_argument('fixture', type=Path)
        if name == 'review':
            command.add_argument('root', type=Path)
            command.add_argument('diagnostic', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.fixture, args.count)
    else:
        result = inspect(args.plan, args.fixture) if args.command == 'inspect' else review(
            args.plan, args.fixture, args.root, args.diagnostic)
        print(json.dumps({key: result[key] for key in ('windows', 'owner_transitions', 'overlap_frames', 'workload')},
                         indent=2))


if __name__ == '__main__':
    main()
