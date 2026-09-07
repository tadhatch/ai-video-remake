"""CLI entry point. Run python -m app.cli --help."""
import argparse
import sys

from .config import load_settings
from .jobs import create_project, extract_frame, generate


def main(argv=None):
    parser = argparse.ArgumentParser(description='Private ComfyUI single-frame remake client')
    parser.add_argument('--profile', help='Profile (default: AI_PROFILE or mac-dev)')
    parser.add_argument('--model', help='Override the profile model')
    parser.add_argument('--config-dir')
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('create-project')
    create.add_argument('name')
    create.add_argument('--source', required=True)
    extract = commands.add_parser('extract-frame')
    extract.add_argument('project')
    extract.add_argument('--at', type=float, default=0, help='Timestamp in seconds')
    run = commands.add_parser('generate')
    run.add_argument('project')
    run.add_argument('--frame', required=True)
    run.add_argument('--prompt', required=True)
    run.add_argument('--negative-prompt')
    run.add_argument('--seed', type=int)
    for field in ('width', 'height', 'steps'):
        run.add_argument('--' + field, type=int)
    for field in ('strength', 'cfg'):
        run.add_argument('--' + field, type=float)
    run.add_argument('--sampler')
    run.add_argument('--scheduler')
    run.add_argument('--timeout', type=float, default=1800)
    args = vars(parser.parse_args(argv))
    try:
        settings = load_settings(args.pop('profile'), args.pop('model'), args.pop('config_dir'))
        command = args.pop('command')
        if command == 'create-project':
            result = create_project(settings, **args)
        elif command == 'extract-frame':
            result = extract_frame(settings, args.pop('project'), **args)
        else:
            result = generate(settings, args.pop('project'), **args)
        print(result)
        return 0
    except Exception as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
