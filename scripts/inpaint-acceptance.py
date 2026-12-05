"""Generate synthetic damage fixtures and compare inpainting strategies in a project."""
import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import yaml
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageStat

from app.inpaint import validate_output

SIZE = (640, 384)
SMALL = [(105, 95), (128, 91), (123, 109), (132, 115), (108, 119)]
NEAR = [(140, 100), (153, 105), (152, 117), (140, 115)]
FAR = [(472, 285), (496, 275), (491, 289), (503, 298), (477, 302)]
EDGE = [(0, 179), (14, 177), (21, 185), (11, 202), (0, 199)]
CASES = {'irregular': [SMALL], 'nearby': [SMALL, NEAR], 'distant': [SMALL, FAR],
         'edge': [EDGE], 'empty': []}


def fixture(directory, name, shapes):
    rng = random.Random(202)
    texture = Image.new('RGB', SIZE)
    texture.putdata([
        (value, value - 18, value - 32)
        for y in range(SIZE[1]) for x in range(SIZE[0])
        for value in [172 + (x // 9 + y // 3) % 19 + rng.randrange(-11, 12)]
    ])
    mask = Image.new('L', SIZE)
    draw = ImageDraw.Draw(mask)
    for polygon in shapes:
        draw.polygon(polygon, fill=255)
    texture.paste((44, 40, 34), mask=mask)
    source_path = directory / f'{name}-source.png'
    mask_path = directory / f'{name}-mask.png'
    texture.save(source_path)
    mask.save(mask_path)
    return source_path, mask_path


def run_case(args, case, frame, mask, strategy, radius):
    command = [sys.executable, '-m', 'app.cli', '--profile', args.profile, '--model', args.model,
               'inpaint' if args.live else 'preview-mask', args.project, '--frame', str(frame),
               '--mask', str(mask), '--strategy', strategy, '--context-padding', '32',
               '--group-gap', '16', '--feather-radius', str(radius), '--width', '512', '--height', '512']
    if args.live:
        command += ['--prompt', 'repair dark scratches in natural warm tan woven fabric, match the grain',
                    '--negative-prompt', 'dark stains, scratches, blotches', '--steps', str(args.steps),
                    '--strength', '0.75', '--cfg', '6', '--seed', '42']
    else:
        command += ['--plan']
    original = hashlib.sha256(frame.read_bytes()).hexdigest()
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        return {'case': case, 'strategy': strategy, 'feather_radius': radius, 'error': result.stderr.strip()}
    job = Path(result.stdout.strip())
    metadata = yaml.safe_load((job / 'job.yaml').read_text())
    plan = metadata['region_plan']
    output_size, verified, edge_change = None, None, None
    if args.live:
        with Image.open(frame) as source, Image.open(mask) as approved, Image.open(job / 'image-000.png') as output:
            output_size = output.size
            validate_output(source, approved, output)
            verified = True
            boundary = ImageChops.subtract(approved, approved.filter(ImageFilter.MinFilter(3)))
            if boundary.getbbox():
                channels = ImageStat.Stat(ImageChops.difference(source, output), boundary).mean
                edge_change = round(sum(channels) / len(channels), 3)
        if not CASES[case] and (job / 'image-000.png').read_bytes() != frame.read_bytes():
            raise AssertionError('Empty-mask output must be a byte-for-byte copy')
    assert hashlib.sha256(frame.read_bytes()).hexdigest() == original
    return {'case': case, 'strategy': strategy, 'feather_radius': radius,
            'repair_regions': plan['repair_regions'], 'planned_requests': plan['inference_requests'],
            'submitted_requests': sum('prompt_id' in req for req in metadata['requests']),
            'coverage_percentage': plan['coverage_percentage'],
            'inference_dimensions': [[r['width'], r['height']] for r in plan['regions']],
            'estimated_inference_pixels': plan['estimated_inference_pixels'],
            'elapsed_seconds': round(metadata['elapsed_seconds'], 3), 'cache': metadata['mask_cache']['status'],
            'request_elapsed_seconds': [round(req['elapsed_seconds'], 3) for req in metadata['requests']],
            'output_dimensions': output_size, 'outside_mask_verified': verified,
            'mean_inner_edge_rgb_change': edge_change,
            'status': metadata['status'], 'job': str(job)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='pvrs')
    parser.add_argument('--profile', default='mac-dev')
    parser.add_argument('--model', default='sdxl-photo-inpaint')
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--live', action='store_true', help='Submit real jobs to local ComfyUI')
    args = parser.parse_args()
    directory = Path(mkdtemp(prefix='inpaint-acceptance-'))
    rows = []
    for case, shapes in CASES.items():
        frame, mask = fixture(directory, case, shapes)
        variants = [('full-frame', 0), ('regional', 0)]
        if case == 'irregular':
            variants.append(('regional', 6))
        for strategy, radius in variants:
            row = run_case(args, case, frame, mask, strategy, radius)
            rows.append(row)
            print(json.dumps(row), flush=True)
    report = directory / 'report.json'
    report.write_text(json.dumps({'mode': 'live' if args.live else 'planning', 'runs': rows}, indent=2))
    print(f'Report: {report}')
    return int(any('error' in row for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
