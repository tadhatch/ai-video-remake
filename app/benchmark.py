"""Plan, run, and resume local regional quality comparisons."""
import argparse
from dataclasses import asdict
from contextlib import nullcontext
import hashlib
from itertools import chain
import json
import math
from pathlib import Path
import re
import sys

import yaml
from PIL import Image

from .benchmark_fixtures import FIXTURE_VERSION, PROMPTS, make_fixture
from .config import configuration_directory, load_settings, projects_directory
from .inpaint import plan_settings, repair_job
from .jobs import generation_parameters, resolve_project, write_yaml
from .masks import load_provider
from .regions import RepairOptions, describe_plan, plan_regions

SWEEPS = ('regional_min_edge', 'context_padding', 'feather_radius', 'strength', 'steps', 'cfg')
SCHEMA = 1


def read_config(path, mode):
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get(mode), dict):
        raise ValueError(f'Benchmark configuration must define {mode} mode')
    selected = data[mode]
    fixtures = selected.get('fixtures')
    if (not isinstance(fixtures, list) or not fixtures
            or any(name not in PROMPTS for name in fixtures) or len(set(fixtures)) != len(fixtures)):
        raise ValueError('Choose distinct benchmark fixture names from brick, interior, landscape')
    sweep_fixtures = selected.get('sweep_fixtures', fixtures)
    if not isinstance(sweep_fixtures, list) or any(name not in fixtures for name in sweep_fixtures):
        raise ValueError('sweep_fixtures must be a list drawn from fixtures')
    for key in ('references', 'prompts'):
        mapping = data.get(key, {})
        if (not isinstance(mapping, dict) or set(mapping) - set(PROMPTS)
                or any(not isinstance(value, str) or not value for value in mapping.values())):
            raise ValueError(f'{key} must map fixture names to nonempty strings')
    baseline = data.get('baseline')
    sweeps = selected.get('sweeps', {})
    if not isinstance(baseline, dict) or set(baseline) != set(SWEEPS):
        raise ValueError('Benchmark baseline must define all six tuning parameters')
    if (not isinstance(sweeps, dict) or set(sweeps) - set(SWEEPS)
            or any(not isinstance(values, list) for values in sweeps.values())):
        raise ValueError('Benchmark sweeps must map tuning parameters to lists')
    for key in SWEEPS:
        for value in [baseline[key], *sweeps.get(key, [])]:
            if key in SWEEPS[:3] and (type(value) is not int or value < 0):
                raise ValueError(f'{key} must be a nonnegative integer')
            if key == 'steps' and (type(value) is not int or value <= 0):
                raise ValueError('steps must be a positive integer')
            if key == 'strength' and (type(value) not in (int, float) or not 0 < value <= 1):
                raise ValueError('strength must be greater than 0 and at most 1')
            if key == 'cfg' and (type(value) not in (int, float) or not 0 <= value < float('inf')):
                raise ValueError('cfg must be finite and nonnegative')
    return {**data, 'fixtures': fixtures, 'sweep_fixtures': sweep_fixtures, 'sweeps': sweeps}


def variants(config, fixture):
    baseline = config['baseline']
    yield 'baseline', baseline
    if fixture not in config['sweep_fixtures']:
        return
    for key in SWEEPS:
        seen = {baseline[key]}
        for value in config['sweeps'].get(key, []):
            if value not in seen:
                yield key, {**baseline, key: value}
                seen.add(value)


def repair_options(config, values):
    return RepairOptions(strategy='regional', group_gap=config.get('group_gap', 16),
                         **{key: values[key] for key in SWEEPS[:3]})


def generation_options(config, values):
    return {**{key: config[key] for key in ('width', 'height', 'sampler', 'scheduler', 'negative_prompt')
               if key in config},
            **{key: values[key] for key in SWEEPS[3:]}}


def build_plan(directory, config, runtime, reference_root=None):
    cases = []
    for fixture in config['fixtures']:
        supplied = config.get('references', {}).get(fixture)
        photograph = (reference_root or Path.cwd()) / Path(supplied).expanduser() if supplied else None
        files = make_fixture(directory / 'fixtures' / fixture, fixture, photograph)
        prompt = config.get('prompts', {}).get(fixture, PROMPTS[fixture])
        with Image.open(files['mask']) as source:
            mask = source.convert('L')
        coverage = 100 * mask.histogram()[255] / (mask.width * mask.height)
        for stage, values in variants(config, fixture):
            repair = repair_options(config, values)
            overrides = generation_options(config, values)
            size, limits = plan_settings(runtime, overrides)
            generation = generation_parameters(runtime, prompt, config['seed'], 1800, overrides,
                                               dimension_multiple=limits.multiple)
            components, regions = plan_regions(mask, *size, repair, limits)
            cases.append({'id': f'{fixture}-{len(cases) + 1:02d}', 'fixture': fixture, 'stage': stage,
                          'values': values, 'plan': describe_plan(components, regions, coverage, 'regional'),
                          'settings': {**asdict(repair), **generation},
                          'fixtures': {key: str(path.relative_to(directory)) for key, path in files.items()}})
    return cases


def manifest_for(directory, cases, runtime, provider, config, mode):
    path = directory / 'benchmark.yaml'
    file_hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                   for name in set(chain.from_iterable(case['fixtures'].values() for case in cases))}
    definition = {'schema': SCHEMA, 'fixture_version': FIXTURE_VERSION, 'mode': mode,
                  'profile': runtime.profile_name, 'model': runtime.model_name, 'model_config': runtime.model,
                  'workflow_hash': hashlib.sha256(runtime.workflow.read_bytes()).hexdigest(),
                  'provider': {'name': provider.name, 'version': provider.version,
                               'configuration': provider.configuration},
                  'config': config, 'fixture_hashes': file_hashes, 'cases': cases}
    fingerprint = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    if path.exists():
        manifest = yaml.safe_load(path.read_text())
        if manifest['fingerprint'] != fingerprint:
            raise ValueError('Benchmark inputs changed. Use a new --name to keep the earlier results.')
        return path, manifest
    manifest = {'fingerprint': fingerprint, **definition, 'results': {}}
    write_yaml(path, manifest)
    return path, manifest


def completed_result(project, record):
    if not record.get('job'):
        return False
    job = project / record['job']
    if not (job / 'job.yaml').is_file() or not (job / 'image-000.png').is_file():
        return False
    metadata = yaml.safe_load((job / 'job.yaml').read_text())
    return metadata['status'] in ('completed', 'skipped') and metadata.get('outside_mask_verified', False)


def run_cases(path, manifest, runtime, project, provider, *, cold_start=False, timeout=1800,
              monitor=None, selected_cases=None):
    results = manifest['results']
    first = True
    cases = manifest['cases'] if selected_cases is None else selected_cases
    for case in cases:
        attempts = results.setdefault(case['id'], [])
        if attempts and completed_result(project, attempts[-1]):
            attempts[-1]['status'] = 'completed'
            write_yaml(path, manifest)
            continue
        if attempts and attempts[-1]['status'] == 'running':
            attempts[-1]['status'] = 'interrupted'
        attempt = {'status': 'running', 'timing': ('cold-start' if cold_start else 'first request')
                   if first else 'warm sequence'}
        attempts.append(attempt)
        write_yaml(path, manifest)

        def save_job(job):
            attempt['job'] = str(job.relative_to(project))
            write_yaml(path, manifest)

        values = case['values']
        config = manifest['config']
        files = case['fixtures']
        try:
            with monitor(attempt) if monitor is not None else nullcontext():
                repair_job(runtime.projects, project.name, path.parent / files['damaged'], provider,
                           path.parent / files['mask'], options=repair_options(config, values),
                           load_inference=lambda: runtime, prompt=case['settings']['prompt'], seed=config['seed'],
                           preview=True, show_plan=True, timeout=timeout, on_job_created=save_job,
                           **generation_options(config, values))
        except KeyboardInterrupt:
            attempt['status'] = 'interrupted'
            raise
        except Exception as error:
            attempt.update(status='failed', error=str(error))
        else:
            attempt['status'] = 'completed'
        finally:
            write_yaml(path, manifest)
        if attempt.get('job'):
            metadata = yaml.safe_load((project / attempt['job'] / 'job.yaml').read_text())
            if any('prompt_id' in request for request in metadata.get('requests', [])):
                first = False
        print(f"{case['id']} {case['stage']}: {attempt['status']}", flush=True)
    return any(results[case['id']][-1]['status'] != 'completed' for case in cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='pvrs')
    parser.add_argument('--name', help='Persistent benchmark directory name (defaults to mode)')
    parser.add_argument('--mode', choices=('quick', 'extended'), default='quick')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--config-dir', type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--live', action='store_true')
    action.add_argument('--report-only', action='store_true')
    parser.add_argument('--cold-start', action='store_true', help='Label the first submitted job as a cold start')
    parser.add_argument('--timeout', type=float, default=1800)
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError('Timeout must be finite and positive')
        config_dir = configuration_directory(args.config_dir)
        project = resolve_project(projects_directory(), args.project)
        if not (project / 'project.yaml').is_file():
            raise ValueError(f'Project does not exist: {args.project}')
        name = args.name or args.mode
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
            raise ValueError('Benchmark name must be 1–80 letters, digits, underscores or hyphens')
        directory = project / 'benchmarks' / name
        if directory.resolve() != project.resolve() / 'benchmarks' / name:
            raise ValueError('Benchmark directory must remain inside the project')
        from .benchmark_report import generate_report
        if args.report_only:
            manifest = yaml.safe_load((directory / 'benchmark.yaml').read_text())
            print(generate_report(directory, project, manifest))
            return 0
        config_path = args.config or config_dir / 'regional-benchmark.yaml'
        config = read_config(config_path, args.mode)
        runtime = load_settings(config.get('profile'), config.get('model'), config_dir, inpainting=True)
        if runtime.model['type'] != 'inpainting' or not runtime.model.get('enabled', True):
            raise ValueError('Benchmark requires an enabled inpainting model')
        provider = load_provider('manual', config_dir)
        cases = build_plan(directory, config, runtime, config_path.resolve().parent)
        path, manifest = manifest_for(directory, cases, runtime, provider, config, args.mode)
        pending = [case for case in cases if not completed_result(
            project, (manifest['results'].get(case['id']) or [{}])[-1])]
        requests = sum(case['plan']['inference_requests'] for case in pending)
        pixels = sum(case['plan']['estimated_inference_pixels'] for case in pending)
        print(f'{len(pending)}/{len(cases)} jobs pending, {requests:,} requests, '
              f'{pixels:,} estimated inference pixels', flush=True)
        failed = False
        try:
            if args.live:
                failed = run_cases(path, manifest, runtime, project, provider,
                                   cold_start=args.cold_start, timeout=args.timeout)
        except KeyboardInterrupt:
            failed = True
            print('Interrupted. Rerun the same command to resume.', file=sys.stderr)
        print(generate_report(directory, project, manifest))
        return int(failed)
    except Exception as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
