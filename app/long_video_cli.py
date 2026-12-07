"""Create, validate and inspect offline long-video plans."""
import argparse
import errno
import json
from fractions import Fraction
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from .comfy_video import REFERENCE_REVISION, graph
from .config import configuration_directory, load_settings
from .long_video import envelope, fingerprint, make_plan, snapshot
from .native_video import components
from .video_manifest import Manifest, atomic_bytes, video_directory


def workflow_identity(settings):
    # A placeholder-only stock graph fingerprints the executable defaults
    # without reading weights, connecting to ComfyUI or building real inputs.
    workflow = graph(settings['components'], ['source'] * 5, *settings['dimensions'], settings['seed'],
                     settings['prompt'], settings['steps'], ['mask'] * 5)
    sampler = workflow['sample']['inputs']
    return {'family': 'wan-vace-masked-restoration', 'comfy_revision': REFERENCE_REVISION,
            'template_sha256': fingerprint(workflow),
            'sampling': {key: sampler[key] for key in ('cfg', 'sampler_name', 'scheduler', 'denoise')},
            'negative_prompt': workflow['negative']['inputs']['text']}

def read_options(args):
    directory = configuration_directory(args.config)
    selected = load_settings(args.profile, config_dir=directory)
    model, files = components(directory / 'native-video.yaml')
    profile = {key: selected.profile.get(key) for key in ('runtime', 'device', 'inference_provider')}
    generation = {'machine_profile': selected.profile_name, 'profile': profile, 'model': model,
                  'components': files, 'dimensions': [args.width, args.height], 'fps': str(Fraction(args.fps)),
                  'seed': args.seed, 'steps': args.steps, 'prompt': args.prompt, 'mode': 'masked-restoration',
                  'geometry': 'full-frame', 'conditioning_mask_expansion': 0}
    generation['workflow'] = workflow_identity(generation)
    overlap = args.overlap
    if overlap is None:
        overlap = args.length - args.stride if args.stride is not None else min(8, args.length - 1)
    stride = args.stride if args.stride is not None else args.length - overlap
    return selected.projects, dict(generation, length=args.length, overlap=overlap, stride=stride,
                                   strategy=args.strategy, ownership=args.ownership,
                                   detect_scenes=not args.explicit_scenes_only, cuts=sorted(set(args.cut)),
                                   ignore_cuts=sorted(set(args.ignore_cut)), references=sorted(set(args.reference)))


def inspect_inputs(directory, settings):
    path = directory / 'manifest.sqlite3'
    if not path.is_file() or path.is_symlink():
        raise ValueError(f'Video manifest does not exist: {path}')
    with Manifest.open(directory, readonly=True) as manifest:
        manifest.db.execute('BEGIN')
        return snapshot(manifest, settings['detect_scenes'])


def dump(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)


def read_plan(path):
    if path.name != 'plan.json' or any(item.is_symlink() for item in (path, path.parent, path.parent.parent)):
        raise ValueError('Select a published plan.json')
    stored = json.loads(path.read_text())
    if (stored['plan_hash'] != fingerprint(stored['plan']) or path.parent.name != stored['plan_hash']
            or stored['plan']['schema_version'] != 1):
        raise ValueError('Plan hash, location or schema does not match the published identity')
    return stored


def publish(directory, plan):
    root = directory / 'long-video-plans'
    if root.is_symlink():
        raise ValueError('Plan directory must remain inside the video directory')
    root.mkdir(exist_ok=True)
    stored = envelope(plan)
    target = root / stored['plan_hash']
    if target.is_symlink():
        raise ValueError('Plan directory must be local')
    if not target.exists():
        with TemporaryDirectory(dir=root, prefix='.planning-') as scratch:
            staging = Path(scratch) / 'plan'
            staging.mkdir()
            (staging / 'plan.json').write_text(dump(stored) + '\n')
            try:
                if not target.exists():
                    staging.rename(target)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or target.is_symlink():
                    raise
    existing = read_plan(target / 'plan.json')
    if existing['plan'] != plan:
        raise ValueError('Published plan differs from computed plan')
    return target / 'plan.json'


def validate(path, stored, config):
    settings = stored['plan']['configuration']
    directory = configuration_directory(config)
    model, files = components(directory / 'native-video.yaml')
    selected = load_settings(settings['machine_profile'], config_dir=directory)
    if (settings['components'] != files or settings['model'] != model
            or settings['workflow'] != workflow_identity(settings)
            or any(settings['profile'][key] != selected.profile.get(key) for key in settings['profile'])):
        raise ValueError('Model, workflow or machine profile has changed. Create a new plan.')
    if path.parent.parent.name != 'long-video-plans':
        raise ValueError('Expected a plan within an existing video manifest directory')
    source, frames, cuts = inspect_inputs(path.parent.parent.parent, settings)
    if make_plan(source, frames, cuts, settings) != stored['plan']:
        raise ValueError('Source, frame inventory, masks or planning rules have changed. Create a new plan.')
    return {'plan_hash': stored['plan_hash'], 'valid': True, 'status': stored['plan']['status'],
            'warnings': stored['plan']['warnings']}


def report(path, stored):
    plan = stored['plan']
    frames = plan['frames']
    count = len(frames)

    def bar(start, end, kind, label):
        left = 100 * start / count
        width = 100 * (end - start) / count
        return (f'<span class="{kind}" style="left:{left:.8f}%;width:{width:.8f}%" '
                f'title="{escape(label)}"></span>')

    def cells(*values):
        return '<tr>' + ''.join(f'<td>{escape(str(value))}</td>' for value in values) + '</tr>'

    def row(label, marks):
        return f'<div class="track"><span>{escape(label)}</span><div class="bar">{marks}</div></div>'

    scene_marks = ''.join(bar(start, end, f'scene shade{scene["id"] % 2}', f'Scene {scene["id"]} [{start}, {end})')
                          for scene in plan['scenes'] for start, end in [scene['source_range']])
    mask_marks = ''.join(bar(i, i + 1, frame['mask_state'], f'Frame {i}, {frame["source_pts"]} s')
                         for i, frame in enumerate(frames) if frame['mask_state'] != 'clean')
    overlap_marks = ''.join(bar(*entry['source_range'], 'overlap', ' / '.join(entry['windows']))
                            for entry in plan['overlaps'])
    timeline = row('Scenes', scene_marks) + row('Damage / unknown masks', mask_marks) + row('Overlap', overlap_marks)
    window_rows = []
    for window in plan['windows']:
        start, end = window['source_range']
        label = f'{window["id"]} {window["initial_state"]}'
        timeline += row(label, bar(start, end, window['initial_state'], f'[{start}, {end})'))
        window_rows.append(cells(window['id'], window['scene'], f'[{start}, {end})', window['initial_state'],
                                 len(window['model_slots']), window['padding_frames'], window['mask_counts'],
                                 ', '.join(str(ref['source_index']) for ref in window['references']),
                                 ', '.join(map(str, window['owned_frames']))))
    frame_rows = ''.join(cells(i, frame['source_pts'], frame['pts'], owner['presentation_hold'],
                               frame['mask_state'], frame['masked_pixels'], owner['owner'],
                               ', '.join(owner['repair_candidates']), frame.get('mask_warning', ''))
                         for i, (frame, owner) in enumerate(zip(frames, plan['output_ownership'])))
    cut_rows = ''.join(cells(entry['source_index'], entry['source_pts'], entry['decision'], entry['confidence'],
                             entry['reason'], entry.get('histogram_distance', ''), entry.get('mean_rgb_change', ''))
                       for entry in plan['scene_boundaries'])
    warnings = ''.join(f'<li>{escape(message)}</li>' for message in plan['warnings'])
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Long-video planning review</title>
<style>
body{{font:16px system-ui;background:#faf9f5;color:#28272b;max-width:100rem;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;width:100%}} td,th{{padding:.35rem;border-bottom:1px solid #ddd;text-align:left}}
.track{{display:grid;grid-template-columns:13rem 1fr;align-items:center;margin:.25rem 0}}
.bar{{position:relative;height:1rem;background:#e8e6e0}} .bar span{{position:absolute;height:100%}}
.scene{{background:#668999}} .shade1{{background:#a1bac7}} .damaged,.planned{{background:#276655}}
.unknown,.blocked{{background:#a04826}} .overlap{{background:#6a51a0}} .skipped{{background:#777}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
</style><h1>Long-video planning review</h1>
<p>{escape(stored['plan_hash'])} · {escape(stored['created_at'])} · {escape(plan['status'])}</p>
<p><a href="plan.json">Inspect the complete plan JSON</a></p><ul>{warnings}</ul>
<h2>Window timeline</h2><p>Horizontal position follows source frame index. Table timestamps are exact seconds.</p>
{timeline}
<h2>Windows</h2><table><tr><th>Window</th><th>Scene</th><th>Source range</th><th>Status</th><th>Slots</th>
<th>Padding</th><th>Mask states</th><th>Reference candidates</th><th>Owned frames</th></tr>{''.join(window_rows)}</table>
<h2>Source timeline and ownership</h2><table><tr><th>Frame</th><th>PTS (s)</th><th>PTS ticks</th><th>Hold (s)</th>
<th>Mask state</th><th>Masked pixels</th><th>Owner</th><th>Repair candidates</th><th>Warning</th></tr>{frame_rows}</table>
<h2>Scene boundaries</h2><table><tr><th>Frame</th><th>PTS (s)</th><th>Decision</th><th>Confidence</th>
<th>Reason</th><th>Histogram</th><th>RGB change</th></tr>{cut_rows}</table>
<h2>Workload</h2><pre>{escape(dump(plan['workload']))}</pre>
<h2>Source and timing metadata</h2><pre>{escape(dump({'source': plan['source'], 'timelines': plan['timelines']}))}</pre>
"""
    output = path.with_name('review.html')
    atomic_bytes(output, html.encode())
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('plan')
    create.add_argument('project')
    create.add_argument('video', help='Existing Phase 3 video manifest name')
    create.add_argument('--profile', default='pc-video', help='Target machine profile for this plan')
    create.add_argument('--prompt', required=True)
    for option, default in (('length', 33), ('width', 512), ('height', 288), ('seed', 42), ('steps', 20),
                            ('overlap', None), ('stride', None)):
        create.add_argument(f'--{option}', default=default, type=int)
    create.add_argument('--fps', default='12')
    create.add_argument('--strategy', choices=('fixed', 'damage-aware'), default='fixed')
    create.add_argument('--ownership', choices=('midpoint', 'interior'), default='interior')
    for flag in ('cut', 'ignore-cut', 'reference'):
        create.add_argument(f'--{flag}', type=int, action='append', default=[])
    create.add_argument('--explicit-scenes-only', action='store_true')
    create.add_argument('--dry-run', action='store_true')
    for command in ('windows', 'owner', 'validate', 'estimate', 'report'):
        action = commands.add_parser(command)
        action.add_argument('plan', type=Path)
        if command == 'owner':
            action.add_argument('frame', type=int)
    args = parser.parse_args(argv)
    try:
        if args.command == 'plan':
            projects, settings = read_options(args)
            directory = video_directory(projects, args.project, args.video)
            source, frames, cuts = inspect_inputs(directory, settings)
            plan = make_plan(source, frames, cuts, settings)
            if args.dry_run:
                result = envelope(plan)
            else:
                path = publish(directory, plan)
                result = {'path': str(path), 'plan_hash': path.parent.name, 'status': plan['status'],
                          'warnings': plan['warnings'], 'workload': plan['workload']}
        else:
            stored = read_plan(args.plan)
            plan = stored['plan']
            if args.command == 'owner':
                if not 0 <= args.frame < len(plan['frames']):
                    raise ValueError('Source frame index out of range')
                result = plan['output_ownership'][args.frame]
            elif args.command == 'validate':
                result = validate(args.plan, stored, args.config)
            elif args.command == 'report':
                result = {'report': str(report(args.plan, stored))}
            else:
                result = plan['workload' if args.command == 'estimate' else 'windows']
        print(dump(result))
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        parser.exit(2, f'Long-video planning: {error}\n')


if __name__ == '__main__':
    main()
