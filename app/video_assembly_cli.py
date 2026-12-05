"""Command-line entry points for local timeline-preserving assembly."""
import json
import sys

import yaml

from .video_assembly import (EXTENSIONS, H264_PRESETS, assemble, build_assembly, list_assemblies,
                             storage_estimate, summary, verify_published)
from .video_media import check_stamp
from .video_playback import playback_report

COMMANDS = ('video-assembly-plan', 'video-assemble', 'video-assembly-verify', 'video-assembly-status',
            'video-playback-report')


def register(commands):
    for action in COMMANDS:
        parser = commands.add_parser(action)
        parser.add_argument('project')
        parser.add_argument('name', help='Video manifest name within the project')
        if action == 'video-assembly-verify':
            parser.add_argument('--output-name', default='preview')
        if action not in ('video-assembly-plan', 'video-assemble'):
            continue
        parser.add_argument('--output-profile', choices=tuple(EXTENSIONS), default='preview')
        parser.add_argument('--output-name')
        parser.add_argument('--variant', metavar='SUITE/METHOD', help='Select a saved postprocessing variant')
        parser.add_argument('--audio', choices=('auto', 'copy', 'aac', 'omit'))
        parser.add_argument('--crf', type=int)
        parser.add_argument('--preset', choices=H264_PRESETS)
        parser.add_argument('--partial-preview', action='store_true')
        parser.add_argument('--magnify', action='store_true')
        parser.add_argument('--show-masks', action='store_true')
        parser.add_argument('--annotate', action='store_true', help='Show frame index and source PTS on comparison')
        if action == 'video-assemble':
            parser.add_argument('--dry-run', action='store_true')
            parser.add_argument('--replace', action='store_true')


def assembly_settings(config, args):
    profile = args['output_profile']
    defaults = config / 'assembly.yaml'
    settings = {'crf': 19, 'preset': 'medium', 'audio': 'auto'}
    if defaults.is_file():
        settings.update(yaml.safe_load(defaults.read_text()).get(profile, {}))
    settings.update({key: args[key] for key in ('crf', 'preset', 'audio') if args.get(key) is not None})
    if type(settings['crf']) is not int or not 0 <= settings['crf'] <= 51 or settings['preset'] not in H264_PRESETS:
        raise ValueError('Invalid H.264 CRF or preset')
    if settings['audio'] not in ('auto', 'copy', 'aac', 'omit'):
        raise ValueError('Invalid assembly audio policy')
    if profile == 'master' and (args['partial_preview'] or settings['audio'] == 'aac'):
        raise ValueError('Lossless master requires resolved frames and forbids audio transcoding')
    if profile == 'master' and (args['crf'] is not None or args['preset'] is not None):
        raise ValueError('H.264 settings apply only to previews')
    if profile != 'comparison' and any(args[key] for key in ('magnify', 'show_masks', 'annotate')):
        raise ValueError('Diagnostic overlays apply only to the comparison profile')
    settings.pop('variant', None)
    if args.get('variant'):
        from .postprocess import variant_parts

        variant_parts(args['variant'])
        settings['variant'] = args['variant']
    return {**settings, 'profile': profile, 'partial': args['partial_preview'],
            'magnify': args['magnify'], 'masks': args['show_masks'], 'annotate': args['annotate']}


def execute(manifest, command, args, config):
    if command == 'video-playback-report':
        return {'playback_report': str(playback_report(manifest))}
    if command == 'video-assembly-status':
        return list_assemblies(manifest)
    if command == 'video-assembly-verify':
        return verify_published(manifest, args['output_name'])
    settings = assembly_settings(config, args)
    with manifest.writer():
        source, stamp = manifest.verify_source()
        plan = build_assembly(manifest, source, settings)
        check_stamp(source, stamp)
        estimate = storage_estimate(plan, manifest.directory)
        if command == 'video-assembly-plan' or args.get('dry_run'):
            return {**summary(plan), 'storage': estimate}
        print(json.dumps({'assembly_plan': summary(plan), 'storage': estimate}), file=sys.stderr, flush=True)
        name = settings['profile']
        if settings.get('variant'):
            name += '-' + settings['variant'].replace('/', '-')
        record = assemble(manifest, plan, args['output_name'] or name, replace=args['replace'])
        return {**{key: value for key, value in record.items() if key != 'plan'},
                'playback_report': str(playback_report(manifest))}
