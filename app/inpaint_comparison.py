"""Run a paired benchmark on the saved Phase 2A.1 brick and photographic fixtures."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Event, Thread

import yaml
from PIL import Image

from .benchmark import generation_options, repair_options, run_cases
from .benchmark_report import generate_report
from .config import configuration_directory, load_settings, projects_directory
from .inpaint import model_components, plan_settings
from .jobs import generation_parameters, resolve_project, write_yaml
from .masks import load_provider
from .regions import describe_plan, plan_regions

MODELS = {'latent': 'sdxl-photo-inpaint', 'dedicated': 'sdxl-dedicated-inpaint'}
LABELS = {'latent': 'Juggernaut XL latent mask', 'dedicated': 'SDXL dedicated inpainting'}
FIXTURES = {'brick': 'quality-mps', 'landscape': 'landscape-mps'}
GENERATION = {'seed': 42, 'width': 512, 'height': 512, 'sampler': 'euler', 'scheduler': 'normal',
              'negative_prompt': 'holes, scratches, solid patches, blur, text, watermarks'}
BASELINE = {'context_padding': 64, 'feather_radius': 0, 'strength': 0.85, 'steps': 12, 'cfg': 5.5}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fixture_inputs(project, directory, name, benchmark_name):
    source = project / 'benchmarks' / benchmark_name
    manifest = yaml.safe_load((source / 'benchmark.yaml').read_text())
    prior = next(case for case in manifest['cases'] if case['fixture'] == name)
    files = {}
    for kind, relative in prior['fixtures'].items():
        original = source / relative
        target = directory / 'fixtures' / name / f'{kind}.png'
        expected = manifest['fixture_hashes'][relative]
        if sha256(original) != expected:
            raise ValueError(f'Original fixture failed integrity check: {original}')
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(original, target)
        if sha256(target) != expected:
            raise ValueError(f'Copied fixture failed integrity check: {target}')
        files[kind] = str(target.relative_to(directory))
    return files, prior['settings']['prompt']


def build_cases(project, directory, runtimes, edge, cold_pair=False):
    cases = []
    values = {**BASELINE, 'regional_min_edge': edge}
    options = repair_options(GENERATION, values)
    overrides = generation_options(GENERATION, values)
    for name, source in FIXTURES.items():
        files, prompt = fixture_inputs(project, directory, name, source)
        with Image.open(directory / files['mask']) as handle:
            mask = handle.convert('L')
        coverage = 100 * mask.histogram()[255] / (mask.width * mask.height)
        prior_plan = None
        for arm, runtime in runtimes.items():
            dimensions, limits = plan_settings(runtime, overrides)
            components, regions = plan_regions(mask, *dimensions, options, limits)
            plan = describe_plan(components, regions, coverage, 'regional')
            if prior_plan is not None and plan != prior_plan:
                raise ValueError('The workflows require different crop plans')
            prior_plan = plan
            settings = generation_parameters(runtime, prompt, GENERATION['seed'], 1800, overrides,
                                             dimension_multiple=limits.multiple)
            common = {'fixture': name, 'values': values, 'fixtures': files, 'plan': plan,
                      'settings': {**asdict(options), **settings}, 'arm': arm, 'label': LABELS[arm],
                      'model_components': model_components(runtime.model)}
            cases.append({**common, 'id': f'{name}-{edge}-{arm}', 'stage': f'pair-{edge}'})
            if name == 'brick' and cold_pair:
                cases.append({**common, 'id': f'{name}-{edge}-{arm}-cold', 'stage': f'cold-{edge}'})
    return sorted(cases, key=lambda case: (not case['stage'].startswith('cold'), case['fixture']))


def command_output(*command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=3, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def memory_sample(pid):
    rss = command_output('ps', '-o', 'rss=', '-p', str(pid))
    pressure = command_output('memory_pressure', '-Q')
    swap = command_output('sysctl', '-n', 'vm.swapusage')
    free = re.search(r'free percentage: (\d+)%', pressure)
    used = re.search(r'used = ([\d.]+)([KMG])', swap)
    return {'rss_mib': int(rss) / 1024 if rss.isdigit() else None,
            'system_free_pct': int(free[1]) if free else None,
            'swap_mib': float(used[1]) * {'K': 1 / 1024, 'M': 1, 'G': 1024}[used[2]] if used else None}


def loading_times(log, offset, *, since=None, until=None):
    with log.open() as stream:
        stream.seek(offset)
        starts = []
        loads = []
        setup = []
        requested = None
        prompt = None
        for line in stream:
            stamp, _, message = line.partition(' ')
            try:
                stamp = float(stamp)
            except ValueError:
                continue
            if since is not None and stamp < since:
                continue
            if until is not None and stamp > until:
                break
            if 'got prompt' in message:
                prompt = stamp
            if 'Requested to load' in message:
                requested = stamp
                starts.append(stamp)
            if requested is not None and re.search(r'\bloaded (?:completely|partially)', message):
                loads.append(round(stamp - requested, 3))
                requested = None
            if prompt is not None and re.search(r'(?<!\d)0%\|', message):
                setup.append(round(stamp - prompt, 3))
                prompt = None
    return {'backend_prompt_setup_seconds': setup, 'logged_weight_load_seconds': loads,
            'load_events': len(starts)}


@contextmanager
def monitor_attempt(attempt, pid, log=None):
    samples = [memory_sample(pid)]
    done = Event()
    offset = log.stat().st_size if log else None

    def poll():
        while not done.wait(2):
            samples.append(memory_sample(pid))

    worker = Thread(target=poll, daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join()
        samples.append(memory_sample(pid))
        rss = [s['rss_mib'] for s in samples if s['rss_mib'] is not None]
        free = [s['system_free_pct'] for s in samples if s['system_free_pct'] is not None]
        swap = [s['swap_mib'] for s in samples if s['swap_mib'] is not None]
        attempt['memory'] = {'samples': len(samples), 'peak_backend_rss_mib': max(rss, default=None),
                             'minimum_system_free_pct': min(free, default=None),
                             'swap_start_mib': swap[0] if swap else None,
                             'swap_peak_mib': max(swap, default=None),
                             'swap_end_mib': swap[-1] if swap else None}
        if log:
            attempt['backend_timing'] = loading_times(log, offset)


def has_headroom(manifest, arm):
    cases = [case for case in manifest['cases']
             if case['arm'] == arm and case['values']['regional_min_edge'] == 384]
    if not cases:
        return False
    for case in cases:
        attempt = (manifest['results'].get(case['id']) or [{}])[-1]
        memory = attempt.get('memory', {})
        free, swap_start, swap_peak = (memory.get(key) for key in
                                      ('minimum_system_free_pct', 'swap_start_mib', 'swap_peak_mib'))
        if (attempt.get('status') != 'completed' or None in (free, swap_start, swap_peak)
                or free < 20 or swap_peak - swap_start > 256):
            return False
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='pvrs')
    parser.add_argument('--name', default='dedicated-inpainting')
    parser.add_argument('--profile', default='mac-dev')
    parser.add_argument('--edge', choices=(384, 512), type=int, default=384)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--live', choices=tuple(MODELS), help='Run one model sequentially')
    action.add_argument('--report-only', action='store_true')
    parser.add_argument('--cold-start', action='store_true', help='Confirm backend started fresh for this model')
    parser.add_argument('--backend-pid', type=int)
    parser.add_argument('--backend-log', type=Path)
    parser.add_argument('--checkpoint-file', type=Path, help='Local encoder and VAE checkpoint for hashing')
    args = parser.parse_args(argv)
    try:
        config = configuration_directory()
        project = resolve_project(projects_directory(), args.project)
        if not (project / 'project.yaml').is_file():
            raise ValueError(f'Project does not exist: {args.project}')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', args.name):
            raise ValueError('Invalid benchmark name')
        directory = project / 'benchmarks' / args.name
        if directory.resolve() != project.resolve() / 'benchmarks' / args.name:
            raise ValueError('Benchmark directory must remain inside the project')
        path = directory / 'benchmark.yaml'
        if args.report_only:
            print(generate_report(directory, project, yaml.safe_load(path.read_text())))
            return 0
        runtimes = {arm: load_settings(args.profile, model, config, inpainting=True)
                    for arm, model in MODELS.items()}
        if path.exists():
            manifest = yaml.safe_load(path.read_text())
            if manifest['profile'] != args.profile or manifest['config'] != GENERATION:
                raise ValueError('Benchmark configuration changed. Choose a new --name.')
        else:
            manifest = {'mode': 'paired', 'profile': args.profile, 'model': 'Latent mask vs dedicated SDXL',
                        'config': GENERATION, 'cases': [], 'results': {}}
        identity = manifest.get('checkpoint_identity', {})
        recording_identity = not identity and args.checkpoint_file is not None
        if args.checkpoint_file:
            if args.checkpoint_file.name != runtimes['latent'].model['checkpoint']:
                raise ValueError('Checkpoint filename must match the configured Juggernaut checkpoint')
            verified = {'sha256': sha256(args.checkpoint_file), 'size_bytes': args.checkpoint_file.stat().st_size}
            if identity and identity != verified:
                raise ValueError('Local checkpoint changed. Choose a new --name.')
            identity = verified
            manifest['checkpoint_identity'] = identity
        if identity:
            runtimes = {arm: replace(runtime, model={**runtime.model, 'checkpoint_identity': identity})
                        for arm, runtime in runtimes.items()}

        cases = build_cases(project, directory, runtimes, args.edge, cold_pair=args.edge == 384)
        existing = {case['id']: case for case in manifest['cases']}
        # Compare YAML-normalized coordinates because old cases were already serialized.
        for case in cases:
            case['workflow_sha256'] = sha256(runtimes[case['arm']].workflow)
            if case['id'] in existing:
                prior = existing[case['id']]
                normalized = yaml.safe_load(yaml.safe_dump(case))
                if recording_identity and not manifest['results'].get(case['id']):
                    prior_without_model = {key: value for key, value in prior.items() if key != 'model_components'}
                    current_without_model = {key: value for key, value in normalized.items()
                                             if key != 'model_components'}
                    if prior_without_model == current_without_model:
                        prior['model_components'] = normalized['model_components']
                if normalized != prior:
                    raise ValueError('Benchmark plan or model components changed. Choose a new --name.')
            else:
                manifest['cases'].append(case)
        write_yaml(path, manifest)
        pending = [case for case in cases if case['arm'] == args.live] if args.live else cases
        print(f'{len(pending)} planned jobs, {sum(c["plan"]["inference_requests"] for c in pending)} requests',
              flush=True)
        failed = False
        if args.live:
            if not args.backend_pid or args.backend_pid < 1:
                raise ValueError('Live comparison requires --backend-pid for memory sampling')
            if args.edge == 512 and not has_headroom(manifest, args.live):
                raise ValueError('512 px requires completed 384 px jobs with sufficient measured memory headroom')
            provider = load_provider('manual', config)
            runtime = runtimes[args.live]
            try:
                failed = run_cases(path, manifest, runtime, project, provider,
                                   cold_start=args.cold_start, selected_cases=pending,
                                   monitor=lambda attempt: monitor_attempt(attempt, args.backend_pid, args.backend_log))
            except KeyboardInterrupt:
                failed = True
        print(generate_report(directory, project, manifest))
        return int(failed)
    except (OSError, ValueError, RuntimeError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
