"""Optional local temporal diagnostics commands."""
import json
import re
from pathlib import Path

COMMANDS = ('video-temporal-analyze', 'video-temporal-status', 'video-temporal-report')


def register(commands):
    for action in COMMANDS:
        parser = commands.add_parser(action)
        parser.add_argument('project')
        parser.add_argument('name', help='Video manifest name within the project')
        parser.add_argument('--diagnostic-name', default='temporal')
        if action == 'video-temporal-analyze':
            parser.add_argument('--master', default='master', help='Published lossless assembly name')
            parser.add_argument('--ground-truth', type=Path, help='Optional reference directory of frame-id PNGs')
            parser.add_argument('--control', type=Path, help='Receipt for an explicitly simulated diagnostic fixture')
            parser.add_argument('--analysis-edge', type=int, default=480)
            parser.add_argument('--no-flow', action='store_true')
            parser.add_argument('--min-motion-confidence', type=float, default=0.4)
            parser.add_argument('--cut-histogram', type=float, default=0.48)
            parser.add_argument('--cut-rgb', type=float, default=32.0)
            parser.add_argument('--boundary', type=int, default=3)
            parser.add_argument('--top', type=int, default=12)


def execute(manifest, action, args):
    name = args['diagnostic_name']
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError('Diagnostic name must contain 1–80 letters, digits, underscores or hyphens')
    directory = manifest.artifact(f'temporal/{name}')
    from .temporal_report import render
    if action == 'video-temporal-analyze':
        try:
            from .temporal_metrics import MotionOptions
            from .video_temporal import run_diagnostics
        except ImportError as error:
            raise ValueError("Install the local temporal dependencies with pip install -e '.[temporal]'") from error
        if not 1 <= args['top'] <= 100:
            raise ValueError('Top transitions must be between 1 and 100')
        truth = args['ground_truth']
        if truth and not truth.expanduser().is_dir():
            raise ValueError('Ground truth must be a directory of frame-id PNGs')
        options = MotionOptions(args['analysis_edge'], not args['no_flow'], args['min_motion_confidence'],
                                args['cut_histogram'], args['cut_rgb'], args['boundary'])
        with manifest.writer():
            data = run_diagnostics(manifest, directory, options, master=args['master'],
                                   truth=truth.expanduser().resolve() if truth else None,
                                   control=args['control'].expanduser() if args['control'] else None,
                                   top=args['top'])
            path = render(manifest, directory, data)
    else:
        data = json.loads((directory / 'diagnostics.json').read_text())
        path = render(manifest, directory, data) if action == 'video-temporal-report' else directory / 'report.html'
    return {key: data[key] for key in ('frames', 'measured_seconds', 'total_seconds', 'transition_counts', 'cut_pts',
                                       'ranked_frames', 'analysis_dimensions', 'kind') if key in data} | {
        'report': str(path), 'diagnostics': str(directory / 'diagnostics.json')}
