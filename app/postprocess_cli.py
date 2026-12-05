"""Explicit entry points for spatial repair variants."""
import json
from pathlib import Path

COMMANDS = ('postprocess-job', 'video-postprocess')


def register(commands):
    for name in COMMANDS:
        parser = commands.add_parser(name, help='Create variants from saved verified repairs')
        parser.add_argument('project')
        parser.add_argument('target', metavar='JOB_ID' if name == 'postprocess-job' else 'VIDEO')
        operation = parser.add_mutually_exclusive_group(required=True)
        operation.add_argument('--suite', help='Name for this immutable set of variants')
        operation.add_argument('--disable', action='store_true', help='Skip all postprocessing')
        parser.add_argument('--method', action='append', help='Repeat for multiple methods, or omit for all')
        parser.add_argument('--postprocess-config', type=Path)


def video_jobs(manifest):
    from .video_repair import inspect, project_file

    for row in manifest.rows():
        if row['repair_status'] not in ('completed', 'skipped'):
            continue
        state, reason = inspect(manifest, row)
        if state not in ('completed', 'skipped'):
            raise ValueError(f'{row["frame_id"]}: {state}: {reason}')
        if state == 'skipped':
            yield row['frame_index'], None, None
        else:
            job = project_file(manifest, str(Path(row['output_path']).parent), job=True)
            yield row['frame_index'], job, row['output_sha256']


def execute(command, args, config, projects):
    if args['disable']:
        return json.dumps({'state': 'disabled', 'variants': []})
    from .postprocess import load_methods, project_job, publish, read_job, variant_parts
    from .video_manifest import Manifest, video_directory

    explicit_config = args['postprocess_config']
    if explicit_config is not None:
        explicit_config = explicit_config.expanduser().resolve(strict=True)
    methods = load_methods(explicit_config or config/'postprocessing.yaml', args['method'])
    suite = args['suite']
    for method in methods:
        variant_parts(f'{suite}/{method}')

    def variants(job, baseline=None):
        inputs = read_job(job, baseline)
        return [publish(inputs, suite, method, settings) for method, settings in methods.items()]

    project, target = args['project'], args['target']
    if command == 'postprocess-job':
        return json.dumps({'variants': variants(project_job(projects, project, target))}, indent=2)
    with Manifest.open(video_directory(projects, project, target)) as manifest, manifest.writer():
        manifest.verify_source()
        jobs = list(video_jobs(manifest))
        frames = [{'frame_index': index, 'state': 'completed' if job else 'skipped',
                   'variants': variants(job, baseline) if job else []} for index, job, baseline in jobs]
    return json.dumps({'frames': frames}, indent=2)
