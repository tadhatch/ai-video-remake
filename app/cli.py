"""CLI entry point. Run python -m app.cli --help."""
import argparse
import json
import os
import sys

from dataclasses import asdict
from functools import partial
from pathlib import Path

import yaml

from . import native_video_cli, postprocess_cli, temporal_repair_cli, video_cli

from .config import configuration_directory, load_settings, projects_directory
from .inpaint import analyze_source, completion_statistics, configured_cache, read_frame_provenance, repair_job
from .jobs import create_project, extract_frame, generate, resolve_project
from .mask_cache import MaskCache
from .masks import load_provider
from .regions import RepairOptions


def main(argv=None):
    parser = argparse.ArgumentParser(description='Private ComfyUI single-frame remake client')
    parser.add_argument('--profile', help='Profile (default: AI_PROFILE or mac-dev)')
    parser.add_argument('--model', help='Override the profile model')
    parser.add_argument('--config-dir')
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('create-project')
    create.add_argument('name')
    create.add_argument('--source', required=True, help='Original image or video path')
    extract = commands.add_parser('extract-frame')
    extract.add_argument('project')
    extract.add_argument('--at', type=float, default=0, help='Timestamp in seconds')
    run = commands.add_parser('generate')
    inpaint = commands.add_parser('inpaint', help='Repair an image inside an approved mask')
    analyze = commands.add_parser('analyze-mask', help='Record mask acquisition without inference')
    preview = commands.add_parser('preview-mask', help='Save an overlay without inference')
    validate = commands.add_parser('validate-mask', help='Report mask validity and coverage as JSON')
    stats = commands.add_parser('inpaint-stats', help='Report project inpainting completion counts')
    stats.add_argument('project')
    cache = commands.add_parser('mask-cache', help='Inspect or clear the local mask cache')
    cache.add_argument('action', choices=('inspect', 'clear'))
    for command in (run, inpaint, analyze, preview):
        command.add_argument('project')
    for command in (run, inpaint, analyze, preview, validate):
        command.add_argument('--frame', required=True, help='Source PNG')
    for command in (inpaint, analyze, preview, validate):
        command.add_argument('--mask', help='PNG mask path for the manual provider')
        command.add_argument('--provider', help='Configured mask provider name')
        cache_flags = command.add_mutually_exclusive_group()
        cache_flags.add_argument('--no-cache', action='store_const', const='bypass', dest='cache_mode',
                                 help='Acquire without reading or writing a cache entry')
        cache_flags.add_argument('--refresh-cache', action='store_const', const='refresh', dest='cache_mode',
                                 help='Reacquire the mask and replace its cache entry')
    for command in (inpaint, analyze, preview):
        command.add_argument('--strategy', choices=('full-frame', 'regional'))
        command.add_argument('--context-padding', type=int, help='Source pixels around a regional crop')
        command.add_argument('--group-gap', type=int, help='Maximum nearby bounding-box gap, 0 disables grouping')
        command.add_argument('--feather-radius', type=int, help='Blend radius in source pixels, 0 disables feathering')
        command.add_argument('--regional-min-edge', type=int,
                             help='Minimum regional content longest edge, 0 uses native crop resolution')
    for command in (analyze, preview):
        command.add_argument('--width', type=int)
        command.add_argument('--height', type=int)
    preview.add_argument('--plan', action='store_true', help='Save an annotated region plan preview')
    for command in (run, inpaint):
        command.add_argument('--prompt', required=True)
        command.add_argument('--negative-prompt')
        command.add_argument('--seed', type=int)
        for field in ('width', 'height', 'steps'):
            command.add_argument('--' + field, type=int)
        for field in ('strength', 'cfg'):
            command.add_argument('--' + field, type=float)
        command.add_argument('--sampler')
        command.add_argument('--scheduler')
        command.add_argument('--timeout', type=float, default=1800)
    native_video_cli.register(commands)
    postprocess_cli.register(commands)
    temporal_repair_cli.register(commands)
    video_cli.register(commands)
    args = vars(parser.parse_args(argv))
    try:
        command = args.pop('command')
        directory = configuration_directory(args.pop('config_dir'))
        profile, model = args.pop('profile'), args.pop('model')
        settings_loader = partial(load_settings, profile, model, directory)
        if command == 'video-native':
            from .native_video import run
            if model is not None:
                raise ValueError('Native video uses the pinned Wan VACE profile')
            profiles = yaml.safe_load((directory/'profiles.yaml').read_text())['profiles']
            profile_name = profile or os.getenv('AI_PROFILE', 'mac-dev')
            selected = profiles[profile_name]
            if selected.get('inference_provider', 'comfyui') != 'comfyui':
                raise ValueError('Unsupported native-video inference provider')
            from .comfy_video import ComfyVideo
            ComfyVideo.capabilities.require('video_to_video', 'asynchronous', 'cancellation', 'recovery')
            if args.get('reference_image'):
                ComfyVideo.capabilities.require('reference_conditioning')
            if args['mask_manifest'] is not None:
                ComfyVideo.capabilities.require('mask_conditioning')
            endpoint = os.getenv('COMFY_URL') or selected['comfy_url']
            result = run(argparse.Namespace(**args), directory, resolve_project(projects_directory(), args['project']),
                         endpoint, profiles[profile_name]['device'])
        elif command == 'video-temporal-repair':
            result = temporal_repair_cli.execute(args, directory, projects_directory())
        elif command in postprocess_cli.COMMANDS:
            result = postprocess_cli.execute(command, args, directory, projects_directory())
        elif command in video_cli.COMMANDS:
            result = video_cli.execute(command, args, directory, profile=profile, model=model)
        elif command in ('validate-mask', 'analyze-mask', 'preview-mask', 'inpaint'):
            provider = load_provider(args.pop('provider'), directory)
            mask_path = args.pop('mask')
            cache_mode = args.pop('cache_mode') or 'use'
            options_file = directory / 'inpainting.yaml'
            options_data = yaml.safe_load(options_file.read_text()) if options_file.is_file() else {}
            if not isinstance(options_data, dict):
                raise ValueError('inpainting.yaml must contain a settings mapping')
            for key in ('strategy', 'context_padding', 'group_gap', 'feather_radius', 'regional_min_edge'):
                value = args.pop(key, None)
                if value is not None:
                    options_data[key] = value
            options = RepairOptions(**options_data)
            if command == 'validate-mask':
                cache = configured_cache(projects_directory(), options, cache_mode)
                details = {}
                frame = Path(args['frame']).expanduser().resolve()
                _, _, report, _ = analyze_source(
                    frame, provider, mask_path, cache=cache, cache_mode=cache_mode,
                    cache_details=details, frame_provenance=read_frame_provenance(frame))
                print(json.dumps({**asdict(report), 'cache': details}, indent=2))
                return int(report.status in ('invalid', 'provider_failed'))
            show_plan = args.pop('plan', False) or command == 'analyze-mask'
            inference_loader = partial(settings_loader, inpainting=True)
            if command != 'inpaint' and not all((directory / f'{name}.yaml').is_file()
                                                for name in ('models', 'profiles')):
                inference_loader = None
            result = repair_job(projects_directory(), args.pop('project'), provider=provider,
                                mask_path=mask_path, analysis_only=command != 'inpaint',
                                preview=command == 'preview-mask',
                                load_inference=inference_loader, options=options,
                                cache_mode=cache_mode, show_plan=show_plan, **args)
        elif command == 'mask-cache':
            result = json.dumps(MaskCache(projects_directory()).manage(clear=args['action'] == 'clear'), indent=2)
        elif command == 'inpaint-stats':
            project = resolve_project(projects_directory(), args['project'])
            if not (project / 'project.yaml').is_file():
                raise ValueError(f'Project does not exist: {args["project"]}')
            result = json.dumps(completion_statistics(project), indent=2)
        elif command == 'create-project':
            result = create_project(settings_loader(), **args)
        elif command == 'extract-frame':
            result = extract_frame(settings_loader(), args.pop('project'), **args)
        else:
            result = generate(settings_loader(), args.pop('project'), **args)
        print(result)
        return 0
    except KeyboardInterrupt:
        if command not in ('video-temporal-repair', *postprocess_cli.COMMANDS, *video_cli.REPAIR_COMMANDS, *video_cli.video_assembly_cli.COMMANDS,
                           *video_cli.video_temporal_cli.COMMANDS):
            raise
        print('Interrupted. Saved work is available for resumption.', file=sys.stderr)
        return 130
    except Exception as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
