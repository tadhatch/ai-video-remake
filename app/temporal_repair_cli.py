"""Publish temporal repair variants without invoking an inference provider."""
import json
from dataclasses import asdict
from fractions import Fraction
from io import BytesIO
from functools import lru_cache
from pathlib import Path
from time import monotonic

from .video_manifest import Manifest, video_directory


def register(commands):
    parser = commands.add_parser('video-temporal-repair', help='Create motion-aware variants from verified repairs')
    parser.add_argument('project')
    parser.add_argument('name')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--suite')
    group.add_argument('--disable', action='store_true')
    parser.add_argument('--method', choices=('temporal-blend', 'temporal-color'), action='append')
    parser.add_argument('--spatial-variant', metavar='SUITE/METHOD')
    parser.add_argument('--temporal-config', type=Path)


def generate(manifest, suite, methods, config, spatial=None):
    from PIL import Image

    from .masks import read_source, validate_mask
    from .postprocess import DEFAULTS, read_job, reuse, save_variant, variant_directory, variant_parts, verify_variant
    from .temporal_repair import process, source_sample
    from .video_repair import approval, inspect, project_file
    from .video_media import check_stamp

    for method in methods:
        variant_parts(f'{suite}/{method}')
    if spatial and variant_parts(spatial)[1] not in DEFAULTS:
        raise ValueError('The optional input must be a spatial variant')
    configuration = asdict(config)
    rows = list(manifest.rows())

    @lru_cache(maxsize=3)
    def frame(index):
        row = rows[index]
        if row['repair_status'] not in ('completed', 'skipped') or inspect(manifest, row)[0] != row['repair_status']:
            return None
        source_path = manifest.artifact(row['frame_path'])
        if row['repair_status'] == 'skipped':
            original = read_source(source_path.read_bytes())
            mask = validate_mask(BytesIO(manifest.artifact(row['mask_path']).read_bytes()), original.size)
        else:
            _, original, _, mask = approval(manifest, row).read(source_path)
        identity = {'frame_index': row['frame_index'], 'pts': str(row['pts']*manifest.time_base),
                    'frame_sha256': row['frame_sha256'], 'mask_sha256': row['mask_sha256'],
                    'analysis_identity': row['analysis_identity']}
        return source_sample(original, mask, Fraction(identity['pts']), identity)

    results = []
    with manifest.writer():
        source, stamp = manifest.verify_source()
        for index, row in enumerate(rows):
            if row['repair_status'] == 'skipped':
                if inspect(manifest, row)[0] != 'skipped':
                    raise ValueError(f'{row["frame_id"]} failed empty-mask verification')
                continue
            if row['repair_status'] != 'completed':
                continue
            target = frame(index)
            if target is None:
                raise ValueError(f'{row["frame_id"]} failed repair verification')
            job = project_file(manifest, str(Path(row['output_path']).parent), job=True)
            inputs = read_job(job, row['output_sha256'])
            if (inputs.hashes['source_sha256'] != row['frame_sha256']
                    or inputs.hashes['mask_sha256'] != row['mask_sha256']
                    or inputs.approved_snapshot_sha256 != row['mask_sha256']):
                raise ValueError('Repair job disagrees with verified frame or approval')
            base, base_hash = inputs.baseline, inputs.hashes['baseline_sha256']
            if spatial:
                receipt, path, _ = verify_variant(inputs, spatial)
                base, base_hash = read_source(path.read_bytes()), receipt['output_sha256']
            neighbors = [frame(neighbor) for neighbor in (index-1, index+1) if 0 <= neighbor < len(rows)]
            neighbors = [neighbor for neighbor in neighbors if neighbor is not None]
            context = {'video_sha256': manifest.metadata['sha256'], 'target': target.identity,
                       'neighbors': [neighbor.identity for neighbor in neighbors], 'spatial_variant': spatial,
                       'spatial_sha256': base_hash}
            for method in methods:
                selector = f'{suite}/{method}'
                if variant_directory(job, selector).exists():
                    record = reuse(inputs, selector, configuration)
                    if record.get('context') != context:
                        raise ValueError('Temporal inputs changed. Choose a new suite name.')
                else:
                    before = monotonic()
                    image, metrics, confidence = process(method, base, target, neighbors, config)
                    record = save_variant(inputs, suite, method, configuration, image, {
                        **metrics, 'context': context, 'configuration': configuration,
                        'state': 'completed' if metrics['accepted_pixels'] else 'fallback',
                    }, monotonic()-before, Image.fromarray(confidence))
                results.append(record)
        check_stamp(source, stamp)
    return results


def execute(args, config, projects):
    if args['disable']:
        return json.dumps({'state': 'disabled', 'variants': []})
    from .temporal_repair import METHODS, load_options

    path = args['temporal_config']
    path = path.expanduser().resolve(strict=True) if path else config/'temporal-repair.yaml'
    methods = tuple(dict.fromkeys(args['method'] or METHODS))
    with Manifest.open(video_directory(projects, args['project'], args['name'])) as manifest:
        records = generate(manifest, args['suite'], methods, load_options(path), args['spatial_variant'])
    return json.dumps({'variants': records}, indent=2)
