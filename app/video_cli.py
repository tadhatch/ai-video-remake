"""Video frame inventory commands for the existing application CLI."""
import json
import sys
import uuid
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import yaml

from . import video_assembly_cli, video_temporal_cli

from .config import load_settings, projects_directory
from .jobs import resolve_project
from .masks import load_provider
from .regions import DimensionLimits, RepairOptions
from .video_manifest import Manifest, create_manifest, video_directory
from .video_media import check_stamp, frame_inventory, probe_video
from .video_report import report
from .video_work import analyze, benchmark_rate, extract, frame_status, storage, workload

COMMANDS = ('probe-video', 'video-init', 'video-extract', 'video-analyze',
            'video-status', 'video-resume', 'video-plan', 'video-repair-plan', 'video-repair',
            'video-repair-resume', 'video-repair-retry', 'video-repair-status', 'video-validate-outputs')
REPAIR_COMMANDS = COMMANDS[7:]
COMMANDS += video_assembly_cli.COMMANDS + video_temporal_cli.COMMANDS


def register(commands):
    probe = commands.add_parser('probe-video', help='Inspect local video and stream metadata')
    probe.add_argument('source', type=Path)
    probe.add_argument('--timestamps', action='store_true', help='Include decoded frame timestamps')
    video_assembly_cli.register(commands)
    video_temporal_cli.register(commands)
    for name in COMMANDS[1:]:
        if name in (*video_assembly_cli.COMMANDS, *video_temporal_cli.COMMANDS):
            continue
        command = commands.add_parser(name)
        command.add_argument('project')
        command.add_argument('name', help='Video manifest name within the project')
        if name == 'video-init':
            command.add_argument('--source', type=Path, help='Defaults to the project source')
        if name in ('video-extract', 'video-analyze', 'video-status', *REPAIR_COMMANDS):
            selection = command.add_mutually_exclusive_group(required=name == 'video-extract')
            selection.add_argument('--frame', type=int, help='Zero-based frame index')
            selection.add_argument('--frames', nargs=2, type=int, metavar=('START', 'END'))
            selection.add_argument('--times', nargs=2, metavar=('START', 'END'),
                                   help='Half-open source PTS range in seconds')
            selection.add_argument('--all', action='store_true')
        if name == 'video-extract':
            command.add_argument('--estimate', action='store_true', help='Print storage estimate without writing')
        if name == 'video-analyze':
            command.add_argument('--provider')
            command.add_argument('--masks', type=Path, help='Directory containing frame-000000000.png masks')
            cache = command.add_mutually_exclusive_group()
            cache.add_argument('--no-cache', dest='cache_mode', action='store_const', const='bypass')
            cache.add_argument('--refresh-cache', dest='cache_mode', action='store_const', const='refresh')
        if name == 'video-plan':
            command.add_argument('--strategy', choices=('full-frame', 'regional'))
            for option in ('context-padding', 'group-gap', 'regional-min-edge', 'width', 'height'):
                command.add_argument(f'--{option}', type=int)
            command.add_argument('--benchmark', type=Path, help='Optional local benchmark.yaml for timing estimates')
        if name in ('video-repair-plan', 'video-repair', 'video-repair-resume', 'video-repair-retry'):
            command.add_argument('--limit', type=int, help='Maximum eligible frames attempted in this execution')
        if name in ('video-repair-plan', 'video-repair', 'video-repair-retry'):
            command.add_argument('--prompt')
            command.add_argument('--strategy', choices=('full-frame', 'regional'))
            for field in ('width', 'height', 'steps', 'seed', 'context-padding', 'group-gap',
                          'regional-min-edge', 'feather-radius'):
                command.add_argument(f'--{field}', type=int)
            for field in ('strength', 'cfg', 'timeout'):
                command.add_argument(f'--{field}', type=float)
            for field in ('sampler', 'scheduler', 'negative-prompt'):
                command.add_argument(f'--{field}')
        if name == 'video-repair':
            command.add_argument('--dry-run', action='store_true')
        if name in ('video-repair-plan', 'video-repair-retry'):
            command.add_argument('--replace-stale', action='store_true')
            command.add_argument('--retry-uncertain', action='store_true',
                                 help='Retry an uncertain job after confirming the backend is idle')


def select(args):
    if args.get('frame') is not None:
        if args['frame'] < 0:
            raise ValueError('Frame index must be nonnegative')
        return {'kind': 'frame', 'start': args['frame']}
    if args.get('frames') is not None:
        start, end = args['frames']
        if start < 0 or end <= start:
            raise ValueError('Use a nonempty, nonnegative frame-index range')
        return {'kind': 'frames', 'start': start, 'end': end}
    if args.get('times') is not None:
        start, end = map(Fraction, args['times'])
        if end <= start:
            raise ValueError('Use an increasing timestamp range')
        return {'kind': 'times', 'start': str(start), 'end': str(end)}
    return {'kind': 'all'}


def configured_options(config):
    settings = config / 'inpainting.yaml'
    return RepairOptions(**(yaml.safe_load(settings.read_text()) if settings.is_file() else {}))


def perform(manifest, projects, config, operation, *, resume=False):
    selection = operation['selection']
    with manifest.writer():
        source, stamp = manifest.verify_source()
        if not next(manifest.rows(selection), None):
            raise ValueError('No frames match the selected range')
        if not resume:
            manifest.set_setting('last_operation', operation)
        print(f'Extraction storage estimate {json.dumps(storage(manifest, selection))}', file=sys.stderr, flush=True)
        result = {'extraction': extract(manifest, source, stamp, selection)}
        if operation['action'] == 'video-analyze':
            provider = load_provider(operation['provider'], config)
            mask_dir = Path(operation['masks']) if operation['masks'] else None
            mode = operation['cache_mode']
            result['analysis'] = analyze(manifest, selection, provider, mask_dir, projects, mode,
                                         configured_options(config).cache_enabled, operation['id'])
        check_stamp(source, stamp)
        return result


def execute_repair(manifest, command, args, config, profile, model):
    from .video_repair import GENERATION_FLAGS, inspect, plan_repairs, repair_spec, run_repairs
    selection = select(args)
    if command in ('video-repair-status', 'video-validate-outputs'):
        if command == 'video-repair-status':
            return plan_repairs(manifest, selection, details=selection['kind'] != 'all')[0]
        with manifest.writer():
            manifest.verify_source()
            result = {'verified_repaired': 0, 'verified_skipped': 0, 'invalid': []}
            for row in manifest.rows(selection):
                if row['repair_status'] not in ('completed', 'skipped', 'corrupt'):
                    continue
                state, message = inspect(manifest, row)
                if state in ('completed', 'skipped'):
                    key = 'verified_repaired' if state == 'completed' else 'verified_skipped'
                    result[key] += 1
                else:
                    result['invalid'].append({'frame_index': row['frame_index'], 'error': message})
                    if row['repair_status'] == 'completed':
                        manifest.update(row['frame_index'], repair_status='corrupt', repair_error=message)
            return result
    last = manifest.setting('last_repair')
    saved = (last or {}).get('settings', {})
    prior = saved.get('parameters', {})
    resume = command == 'video-repair-resume'
    if resume and not last:
        raise ValueError('There is no video repair operation to resume')
    use_saved = resume or (command == 'video-repair-retry' and last is not None
                           and model is None and profile is None)
    runtime = load_settings(profile or (saved['profile'] if use_saved else None),
                            model or (saved['model'] if use_saved else 'sdxl-photo-inpaint'),
                            config, inpainting=True)
    base = RepairOptions(**saved['options']) if use_saved else configured_options(config)
    option_names = ('strategy', 'context_padding', 'group_gap', 'regional_min_edge', 'feather_radius')
    options = replace(base, **{key: args[key] for key in option_names if args.get(key) is not None})
    params = {key: args[key] if args.get(key) is not None else prior[key] for key in GENERATION_FLAGS
              if args.get(key) is not None or (use_saved and key in prior)}
    prompt = args.get('prompt') or (prior.get('prompt') if use_saved else None)
    seed = args.get('seed') if args.get('seed') is not None else (prior['seed'] if use_saved else 0)
    timeout = args.get('timeout') if args.get('timeout') is not None else (saved['timeout'] if use_saved else 1800)
    spec = repair_spec(runtime, options, prompt, seed, timeout, params)
    if resume and (spec.key != last['key'] or profile or model):
        raise ValueError('Saved repair settings no longer match. Start a new repair plan with explicit settings.')
    limit = args.get('limit') if args.get('limit') is not None else (last['limit'] if resume else None)
    if limit is not None and limit <= 0:
        raise ValueError('Frame limit must be positive')
    selection = last['selection'] if resume and selection['kind'] == 'all' and not args.get('all') else selection
    # Uncertain jobs require consent on each retry invocation, including after an interruption.
    flags = {'retry': command == 'video-repair-retry',
             'replace_stale': bool(args.get('replace_stale')), 'retry_uncertain': bool(args.get('retry_uncertain'))}
    if command == 'video-repair-plan' or args.get('dry_run'):
        manifest.verify_source()
        return plan_repairs(manifest, selection, spec, limit=limit, **flags)[0]
    operation = {'selection': selection, 'limit': limit, 'settings': spec.settings, 'key': spec.key, **flags}
    with manifest.writer():
        if not resume:
            manifest.set_setting('last_repair', operation)
        result = run_repairs(manifest, args['project'], spec, operation)
        result['report'] = str(report(manifest, result_for_report(manifest, spec)))
        return result


def result_for_report(manifest, spec):
    dimensions = spec.parameters['width'], spec.parameters['height']
    return workload(manifest, spec.options, dimensions, DimensionLimits(**spec.runtime.model.get('inference_dimensions', {})))


def execute(command, args, config, *, profile=None, model=None):
    if command == 'probe-video':
        path = args['source'].expanduser().resolve(strict=True)
        metadata, stamp = probe_video(path)
        if args['timestamps']:
            metadata['frames'] = [{'frame_index': i, 'pts': pts, 'pts_origin': origin,
                                   'duration_ticks': duration, 'dimensions': size}
                                  for i, pts, origin, duration, size in frame_inventory(path, metadata['video'])]
            check_stamp(path, stamp)
        return json.dumps(metadata, indent=2)
    projects = projects_directory()
    directory = video_directory(projects, args['project'], args['name'])
    if command == 'video-init':
        source = args['source']
        if source is None:
            project = resolve_project(projects, args['project'])
            source = Path(yaml.safe_load((project / 'project.yaml').read_text())['source'])
        return create_manifest(directory, source)
    with Manifest.open(directory) as manifest:
        if command in video_temporal_cli.COMMANDS:
            return json.dumps(video_temporal_cli.execute(manifest, command, args), indent=2)
        if command in video_assembly_cli.COMMANDS:
            return json.dumps(video_assembly_cli.execute(manifest, command, args, config), indent=2)
        if command in REPAIR_COMMANDS:
            return json.dumps(execute_repair(manifest, command, args, config, profile, model), indent=2)
        selection = select(args)
        if command == 'video-resume':
            last = manifest.setting('last_operation')
            if last is None:
                raise ValueError('No extraction or analysis operation to resume')
            return json.dumps(perform(manifest, projects, config, last, resume=True), indent=2)
        if command in ('video-extract', 'video-analyze'):
            if args.get('estimate'):
                return json.dumps(storage(manifest, selection), indent=2)
            masks = args.get('masks')
            operation = {'id': uuid.uuid4().hex, 'action': command, 'selection': selection,
                         'provider': args.get('provider'),
                         'masks': str(masks.expanduser().resolve(strict=True)) if masks else None,
                         'cache_mode': args.get('cache_mode') or 'use'}
            return json.dumps(perform(manifest, projects, config, operation), indent=2)
        with manifest.db:
            manifest.db.execute('BEGIN')
            if command == 'video-plan':
                options = configured_options(config)
                overrides = {key: args[key] for key in ('strategy', 'context_padding', 'group_gap', 'regional_min_edge')
                             if args.get(key) is not None}
                benchmark = benchmark_rate(args['benchmark']) if args['benchmark'] else None
                dimensions = tuple(args[axis] if args[axis] is not None else 512 for axis in ('width', 'height'))
                summary = workload(manifest, replace(options, **overrides), dimensions, DimensionLimits(), benchmark)
                summary['report'] = str(report(manifest, summary))
                return json.dumps(summary, indent=2)
            summary = frame_status(manifest)
            if selection['kind'] != 'all':
                base = manifest.time_base
                summary['selected_frames'] = [
                    {**dict(row), 'time_base': [base.numerator, base.denominator],
                     **{key: json.loads(row[key]) if row[key] is not None else None
                        for key in ('mask_result', 'mask_cache', 'inference_jobs')}}
                    for row in manifest.rows(selection)]
        return json.dumps(summary, indent=2)
