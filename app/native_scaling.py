"""Run and review one approved native video benchmark stage at a time."""
import argparse
from contextlib import contextmanager
import fcntl
from html import escape
import json
from pathlib import Path
import runpy
from statistics import mean
from tempfile import mkdtemp
import time
from types import SimpleNamespace

from app import native_video, reference_benchmark, regional_review, scaling_fixture
import httpx

from app.comfy import execution_seconds
from app.comfy_video import ComfyVideo, REFERENCE_REVISION, graph
from app.cuda_video import loopback, thermal_threshold
from app.config import ROOT, configuration_directory, load_settings
from app.video_media import digest


RESOLUTIONS = ((256, 144), (384, 224), (512, 288), (640, 368), (832, 480))
WINDOWS = (5, 9, 17, 33, 65, 81)
PROMPT = ('Repair the damaged area of the sailboat and lake scene. Preserve the original '
          'sailboat geometry, shoreline, horizon, colors and motion.')
REVISION = REFERENCE_REVISION
RES_STAGE = {f'r{width}': (width, height) for width, height in RESOLUTIONS}
STAGES = (*RES_STAGE, 'regional', *(f't{length}' for length in WINDOWS))
RECOVERABLE = {'queued', 'uncertain', 'submitting'}


def read(path):
    return json.loads(path.read_text())


def saved(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Existing benchmark identity changed: {path}')
    else:
        native_video.write(path, value)


@contextmanager
def lock(suite):
    suite.mkdir(parents=True, exist_ok=True)
    with (suite/'lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another command for this benchmark suite is active') from error
        yield


def stage_parameters(stage, resolution):
    if stage in RES_STAGE:
        if resolution:
            raise ValueError('Resolution stages already specify their canvas')
        return RES_STAGE[stage], 0, 5
    if resolution not in RES_STAGE:
        raise ValueError('Regional and temporal stages require --resolution r256 through r832')
    length = 5 if stage == 'regional' else int(stage[1:])
    return RES_STAGE[resolution], (scaling_fixture.COUNT-length)//2 if stage.startswith('t') else 0, length


def plan(stage, resolution, project, config, endpoint, models):
    reference_run = stage in reference_benchmark.STAGES
    if reference_run and resolution is not None:
        raise ValueError('Phase 6F fixes reference benchmark resolution at r512')
    base_stage = ('t81' if stage.startswith('confirm-') else 't33') if reference_run else stage
    dimensions, start, length = stage_parameters(base_stage, 'r512' if reference_run else resolution)
    temporal = base_stage.startswith('t')
    fixture = project/'fixtures'/('phase6e-temporal' if temporal else 'phase6c/stationary')
    manifest = fixture/'masks.json'
    reference = {'frames': {str(file.relative_to(fixture)): digest(file)
                            for file in sorted((fixture/'truth').glob('*.png'))}}
    if temporal:
        inventory = read(fixture/'inventory.json')
        for name, sha in inventory['assets'].items():
            if digest(fixture/name) != sha:
                raise ValueError(f'Temporal fixture asset changed: {name}')
        manifest = fixture/f'masks-{length}.json'
        saved(manifest, {'source_sha256': inventory['source_sha256'],
                         'frames': inventory['frames'][start:start+length]})
        reference = {'frames': inventory['assets']}
    model, components = native_video.components(config/'native-video.yaml')
    regional = stage == 'regional'
    args = SimpleNamespace(name=f'phase6e-{stage}', source=fixture/'source.mp4', mask_manifest=manifest,
                           models=models, start=start, length=length, width=dimensions[0],
                           height=dimensions[1], fps=12, seed=42, steps=20, timeout=7200, backend_pid=None,
                           prompt=PROMPT, strategy='regional' if regional else 'full-frame',
                           context_padding=32, conditioning_mask_expansion=8 if regional else 0,
                           comfy_revision=REVISION, cuda_telemetry='http://127.0.0.1:18189',
                           cuda_min_available_mib=4096, cuda_max_paging_mib=2048, dry_run=True)
    reference_origin = None
    if reference_run:
        args.name = f'phase6f-{stage}'
        if stage != 'a':
            arm = stage.rsplit('-', 1)[-1]
            reference_origin = read(fixture/'references'/'references.json')[arm]
            index, crop = reference_benchmark.ARMS[arm]
            truth = fixture/'truth'/f'frame-{index:09d}.png'
            args.reference_image = fixture/'references'/f'{arm}.png'
            if (reference_origin['source_frame'] != index or reference_origin['crop'] != (list(crop) if crop else None)
                    or digest(truth) != reference_origin['source_frame_sha256']
                    or digest(args.reference_image) != reference_origin['sha256']):
                raise ValueError('Reference fixture provenance does not match its source and crop')
    graph(components, ['pending']*length, *dimensions, 42, PROMPT, 20, ['pending']*length,
          reference='pending' if reference_origin else None)
    dry = json.loads(native_video.run(args, config, project, endpoint, 'cuda'))
    if dry['inference_skipped']:
        raise ValueError('Benchmark stage must contain repair masks')
    if not temporal and len(reference['frames']) != 5:
        raise ValueError('Stationary fixture requires five reference frames')
    mapping = dry['frame_mapping']
    expected = {'mode': 'masked-restoration', 'source_sha256': dry['source_sha256'],
                'dimensions': list(dimensions), 'seed': 42, 'steps': 20, 'fps': '12',
                'prompt': PROMPT, 'model': model, 'components': components,
                'comfy_revision': REVISION, 'frame_mapping': mapping,
                'authoritative_masks': dry['authoritative_masks']}
    if reference_origin:
        expected['reference_image'] = dry['reference_image']
        reference['conditioning_origin'] = reference_origin
    if regional:
        expected['regional_geometry'] = dry['geometry']
    return args, {'stage': stage, 'selected_resolution': resolution, 'spec': expected,
                  'geometry': dry['geometry'], 'evaluation_indices': list(range(38, 43)) if temporal else list(range(5)),
                  'reference': reference, 'fixture': str(fixture),
                  'sampling': {'sampler': 'euler', 'scheduler': 'simple', 'cfg': 5, 'denoise': 1}}


def verify_spec(job, spec, expected):
    for key in expected.keys() | {'regional_geometry', 'reference_image'}:
        actual, wanted = spec.get(key), expected.get(key)
        if key == 'authoritative_masks':
            actual = [row['sha256'] for row in actual or []]
            wanted = [row['sha256'] for row in wanted]
        if actual != wanted:
            raise ValueError(f'{job.name} differs from the benchmark in {key}')


def verify(job, planned):
    record = regional_review.verified_job(job)
    expected = planned['spec']
    verify_spec(job, record['spec'], expected)
    workflow_file = job/'workflow.json'
    if digest(workflow_file) != record.get('workflow_sha256'):
        raise ValueError('Workflow digest does not match native receipt')
    workflow = read(workflow_file)
    length = len(expected['frame_mapping'])
    def uploads(prefix):
        return [workflow[f'{prefix}{index}']['inputs']['image'] for index in range(length)]

    reference_upload = workflow['reference']['inputs']['image'] if expected.get('reference_image') else None
    if workflow != graph(expected['components'], uploads('frame-'), *expected['dimensions'],
                         42, PROMPT, 20, uploads('mask-frame-'), reference=reference_upload):
        raise ValueError('Native workflow differs from the expected benchmark graph')
    if record.get('inference', {}).get('accelerator') != 'cuda' or not record.get('prompt_id'):
        raise ValueError('Baseline must be a submitted CUDA inference job')
    for index in range(length):
        name, _, _, mask, _ = regional_review.pictures(job, index)
        if digest(job/'authoritative-masks'/name) != expected['authoritative_masks'][index]['sha256']:
            raise ValueError('Published authoritative mask differs from the benchmark input')
        if not mask.getbbox() and (job/'generated'/name).read_bytes() != (job/'source'/name).read_bytes():
            raise ValueError('Clean frame PNG differs from extracted source')
    return record


def previous_stages(stage, resolution):
    if stage in reference_benchmark.STAGES:
        return list(reference_benchmark.STAGES[:4]) if stage.startswith('confirm-') else list(
            reference_benchmark.STAGES[:reference_benchmark.STAGES.index(stage)])
    if stage in RES_STAGE:
        return list(RES_STAGE)[:list(RES_STAGE).index(stage)]
    return [resolution] + (list(STAGES)[STAGES.index('t5'):STAGES.index(stage)]
                           if stage.startswith('t') else [])


def blocked(stage, resolution, receipts):
    for other, receipt in receipts.items():
        if other != stage and receipt['status'] != 'completed':
            return f'{other} requires review ({receipt["status"]})'
    for other in previous_stages(stage, resolution):
        if other not in receipts:
            return f'{other} must complete first'
    if stage.startswith('t'):
        selected = {receipt['plan']['selected_resolution'] for other, receipt in receipts.items()
                    if other.startswith('t')}
        if selected and selected != {resolution}:
            return 'The temporal ladder already uses a different canvas'
    return None


def receipts(suite):
    return {path.stem[6:]: read(path) for path in suite.glob('stage-*.json')}


def original_attempt(receipt, state, native_job, endpoint):
    job = Path(receipt['job'])
    if job.parent != native_job.parent or job.resolve() != job or (job/'job.json').is_symlink():
        raise ValueError('Previous attempt must be inside the native-video directory')
    verify_spec(job, state['spec'], receipt['plan']['spec'])
    if state['spec'].get('backend') != loopback(endpoint):
        raise ValueError('Retry must verify the original ComfyUI endpoint')
    return job


def retry_attempt(receipt, state, native_job, endpoint, threshold):
    prompt_id = state.get('prompt_id')
    if (receipt['status'] != 'failed' or state.get('status') != 'failed'
            or not isinstance(prompt_id, str) or not prompt_id
            or (receipt.get('prompt_id') and receipt['prompt_id'] != prompt_id)):
        raise ValueError('Retry requires a recorded failed attempt with a known prompt ID')
    job = original_attempt(receipt, state, native_job, endpoint)
    try:
        with ComfyVideo(loopback(endpoint)) as client:
            history = client.terminal_failure(prompt_id)
    except (httpx.HTTPError, RuntimeError) as error:
        raise ValueError(f'Cannot verify terminal failure with ComfyUI: {error}') from error
    return next_attempt(receipt, job, native_job, threshold,
                        {'prompt_id': prompt_id, 'terminal_backend_history': history})


def retry_blocked_attempt(receipt, state, native_job, endpoint, threshold, args):
    if (receipt['status'] != 'blocked' or state.get('status') not in {'preparing', 'blocked'}
            or receipt.get('reused') or receipt.get('prompt_id') is not None or state.get('prompt_id') is not None
            or state.get('inference', {}).get('job_id') is not None or 'outputs' in state
            or receipt.get('submission_attempted') is True):
        raise ValueError('Blocked retry requires an attempt with no submission or completed outputs')
    job = original_attempt(receipt, state, native_job, endpoint)
    artifacts = {path.name for path in job.iterdir()}
    if artifacts & {'history.json', 'resources.json', 'resource-summary.json', 'generated', 'model-generated',
                    'generated.mp4', 'restored-lossless.mp4', 'comparison.mp4', 'report.html', 'regional-variants'}:
        raise ValueError('Previous native artifacts indicate execution or published outputs')
    if state.get('submission_attempted') is False:
        evidence = 'native job receipt recorded submission_attempted=false'
    elif ('submission_attempted' not in state and 'submission_attempted' not in receipt
          and state['status'] == 'preparing' and not state.get('workflow_sha256')
          and not artifacts - {'job.json', 'reference.png'}):
        # Older jobs atomically recorded submitting before POST. The initial telemetry check
        # ran after reference preparation and before workflow creation or any backend call.
        evidence = 'legacy preparing receipt and initial preflight artifacts only'
        reference = state['spec'].get('reference_image')
        expected_artifacts = {'job.json', 'reference.png'} if reference else {'job.json'}
        if (artifacts != expected_artifacts or (reference and (
                (job/'reference.png').is_symlink()
                or digest(job/'reference.png') != reference['processed_sha256']))):
            raise ValueError('Legacy attempt is missing initial preflight evidence')
    else:
        raise ValueError('No durable evidence that submission was never attempted')
    cuda = native_video.cuda_configuration(args, threshold)
    if state['spec'].get('cuda_telemetry') != cuda:
        raise ValueError('Blocked retry requires the original resource guard settings, including the thermal threshold')
    native_video.cuda_preflight(cuda)
    with ComfyVideo(loopback(endpoint)) as client:
        client.require_idle()
    return next_attempt(receipt, job, native_job, threshold, {'retry_evidence': evidence})


def next_attempt(receipt, job, native_job, threshold, evidence):
    number = receipt.get('attempt_number', 1) + 1
    new_job = native_job.with_name(f'{native_job.name}-attempt-{number}')
    if new_job.exists() or new_job.is_symlink():
        raise ValueError('Retry attempt directory already exists')
    previous = {key: value for key, value in receipt.items() if key not in ('plan', 'previous_attempts')}
    previous.update(attempt_number=number-1, job_sha256=digest(job/'job.json'), **evidence)
    return {'plan': receipt['plan'], 'job': str(new_job), 'reused': False,
            'attempt_number': number, 'max_temperature_c': threshold, 'started_epoch': time.time(),
            'previous_attempts': [*receipt.get('previous_attempts', []), previous]}


def execute(stage, suite, project, args, planned, config, endpoint, reuse=None, resume=False,
            retry_failed=False, retry_blocked=False):
    prior = receipts(suite)
    receipt = prior.get(stage)
    path = suite/f'stage-{stage}.json'
    native_job = project/'native-video'/args.name
    threshold = thermal_threshold(getattr(args, 'max_temperature_c', None))
    if receipt:
        if receipt['plan'] != planned or reuse is not None:
            raise ValueError('Existing benchmark receipt has a fixed plan and job')
        job = Path(receipt['job'])
        if receipt['status'] == 'completed':
            if retry_failed or retry_blocked:
                raise ValueError('A completed benchmark cannot be retried')
            completed_job(receipt)
            return job
        native_receipt = read(job/'job.json') if (job/'job.json').exists() else {}
        if retry_failed:
            receipt = retry_attempt(receipt, native_receipt, native_job, endpoint, threshold)
            job = Path(receipt['job'])
        elif retry_blocked:
            receipt = retry_blocked_attempt(receipt, native_receipt, native_job, endpoint, threshold, args)
            job = Path(receipt['job'])
        else:
            recoverable = native_receipt.get('prompt_id') and native_receipt.get('status') in RECOVERABLE
            if not resume or not (native_receipt.get('status') == 'completed' or recoverable):
                hint = {'blocked': ' Use --retry-blocked for a verified pre-submission block.',
                        'failed': ' Use --retry-failed for a verified terminal backend failure.'}.get(receipt['status'], '')
                if recoverable:
                    hint = ' Use --resume to reconcile the known prompt ID.'
                raise ValueError('Stage requires manual review. No new submission is permitted.' + hint)
            effective = native_receipt.get('spec', {}).get('cuda_telemetry', {}).get('limits', {})
            if threshold != thermal_threshold(effective.get('max_temperature_c')):
                raise ValueError('Resume requires the same thermal threshold as the existing attempt')
    else:
        if stage == 'a' and reuse is None:
            raise ValueError('Reference benchmark A requires verified reuse of the saved t33 baseline')
        if retry_failed or retry_blocked:
            raise ValueError('No failed or blocked benchmark attempt exists to retry')
        reason = blocked(stage, planned['selected_resolution'], prior)
        if reason:
            raise ValueError(reason)
        for other, earlier in prior.items():
            try:
                completed_job(earlier)
            except (OSError, ValueError, KeyError) as error:
                raise ValueError(f'{other} output requires review before scaling: {error}') from error
        if resume or (native_job.exists() and reuse is None):
            raise ValueError('Use explicit verified reuse for an existing job without a suite receipt')
        job = reuse.resolve(strict=True) if reuse is not None else native_job
        if job.parent != (project/'native-video'):
            raise ValueError('Reused job must be inside this project native-video directory')
        if reuse is not None:
            verify(job, planned)
        receipt = {'plan': planned, 'job': str(job), 'reused': reuse is not None,
                   'attempt_number': 1, 'started_epoch': time.time()}
        if not reuse:
            receipt['max_temperature_c'] = threshold
    receipt.update(status='attempting', reason=None)
    native_video.write(path, receipt)
    try:
        if not receipt['reused']:
            attempt_args = SimpleNamespace(**vars(args))
            attempt_args.name = job.name
            previous = receipt.get('previous_attempts', [])
            attempt_args.previous_prompt_ids = tuple(item['prompt_id'] for item in previous if item.get('prompt_id'))
            attempt_args.retry_failed_prompt_id = previous[-1]['prompt_id'] if retry_failed else None
            attempt_args.retry_blocked_attempt = retry_blocked
            attempt_args.dry_run = False
            native_video.run(attempt_args, config, project, endpoint, 'cuda')
        record = verify(job, planned)
    except (Exception, KeyboardInterrupt) as error:
        state = read(job/'job.json') if (job/'job.json').exists() else {}
        status = state.get('status')
        if status == 'submitting':
            status = 'uncertain'
        if 'submission_attempted' in state:
            receipt['submission_attempted'] = state['submission_attempted']
        receipt.update(status=status if status in {'failed', 'corrupt', 'uncertain'} else 'blocked',
                       reason=str(error) or type(error).__name__, prompt_id=state.get('prompt_id'),
                       finished_epoch=time.time())
        native_video.write(path, receipt)
        raise
    if 'submission_attempted' in record:
        receipt['submission_attempted'] = record['submission_attempted']
    receipt.update(status='completed', job_sha256=digest(job/'job.json'), prompt_id=record['prompt_id'],
                   finished_epoch=time.time())
    native_video.write(path, receipt)
    return job


def completed_job(receipt):
    job = Path(receipt['job'])
    if digest(job/'job.json') != receipt['job_sha256']:
        raise ValueError('Native receipt changed after benchmark completion')
    return job, verify(job, receipt['plan'])


def summarize_method(entry, indices):
    rows = [row for row in entry['frames'] if row['source_frame'] in indices]
    spatial_keys = entry['spatial_means']
    spatial = {}
    for key in spatial_keys:
        values = [row['against_ground_truth'][key] for row in rows
                  if row['against_ground_truth'].get(key) is not None]
        spatial[key] = mean(values) if values else None
    temporal = {}
    for kind in entry['temporal_means']:
        # The pair ending on the first selected frame crosses the evaluation boundary.
        values = [row['temporal']['score'] for row in rows[1:] if row['temporal']
                  and row['temporal']['transition'] == kind and row['temporal']['score'] is not None]
        temporal[kind] = mean(values) if values else None
    elapsed = entry['cpu_postprocessing_seconds']
    return {'spatial': spatial, 'temporal': temporal, 'cpu_postprocessing_seconds': elapsed,
            'cpu_postprocessing_seconds_per_frame': elapsed/len(entry['frames']) if elapsed is not None else None}


def resources(job):
    summary = job/'resource-summary.json'
    samples = job/'resources.json'
    if summary.exists():
        return read(summary)
    if samples.exists():
        from app.resource_summary import summarize
        receipt = read(samples)
        return summarize(receipt['samples'], receipt.get('thresholds'))
    return None


def attempt_report(attempt):
    job = Path(attempt['job'])
    native = read(job/'job.json') if (job/'job.json').exists() else {}
    history = attempt.get('terminal_backend_history')
    if history is None and (job/'history.json').exists():
        history = read(job/'history.json')
    threshold = native.get('spec', {}).get('cuda_telemetry', {}).get('limits', {}).get('max_temperature_c')
    elapsed = native.get('execution_seconds')
    if elapsed is None and history:
        elapsed = execution_seconds(history, include_failures=True)
    start, finish = attempt.get('started_epoch'), attempt.get('finished_epoch')
    return {'number': attempt.get('attempt_number', 1), 'identity': job.name, 'job': str(job),
            'status': attempt['status'], 'reason': attempt.get('reason') or native.get('error'),
            'prompt_id': attempt.get('prompt_id') or native.get('prompt_id'),
            'max_temperature_c': thermal_threshold(threshold if threshold is not None
                                                   else attempt.get('max_temperature_c')),
            'execution_seconds': elapsed,
            'elapsed_wall_seconds': finish-start if start is not None and finish is not None else None,
            'resources': resources(job)}


def attempt_table(results):
    def field(value, divisor=1):
        return number(value/divisor if value is not None else None)

    rows = []
    for stage, result in results.items():
        for attempt in result.get('attempts', []):
            resource = attempt['resources'] or {}
            peak = resource.get('sampled_peaks', {})
            available = resource.get('minimum_available', {})
            paging = resource.get('paging_growth_from_first_available_sample', {})
            columns = [stage, attempt['number'], attempt['identity'], attempt['status'],
                       attempt['reason'] or '—', attempt['prompt_id'] or '—',
                       field(attempt['max_temperature_c']), field(peak.get('temperature_c')),
                       field(peak.get('gpu_used_bytes'), 2**30), field(peak.get('container_memory_bytes'), 2**30),
                       field(available.get('wsl_available_bytes'), 2**30),
                       field(available.get('host.available_bytes'), 2**30),
                       field(paging.get('wsl_swap_bytes'), 2**30),
                       field(paging.get('host.pagefile_used_bytes'), 2**30),
                       field(attempt['execution_seconds']), field(attempt['elapsed_wall_seconds'])]
            rows.append('<tr>'+''.join(f'<td>{escape(str(value))}</td>' for value in columns)+'</tr>')
    return ('<h2>Attempt history</h2><table><tr><th>Stage</th><th>Attempt</th><th>Job</th>'
            '<th>Status</th><th>Reason</th><th>Prompt ID</th><th>Guard °C</th><th>Peak °C</th>'
            '<th>Peak VRAM GiB</th><th>Peak container GiB</th><th>Min WSL available GiB</th>'
            '<th>Min Windows available GiB</th><th>WSL swap growth GiB</th><th>Windows paging growth GiB</th>'
            '<th>Backend seconds</th><th>Client elapsed seconds</th></tr>'+''.join(rows)+'</table>')


def report_stage(stage, receipt, output):
    job = Path(receipt['job'])
    metrics = resources(job)
    result = {**receipt, 'resources': metrics}
    if receipt['status'] != 'completed':
        return result
    job, record = completed_job(receipt)
    plan = receipt['plan']
    fixture = Path(plan['fixture'])
    for name, sha in plan['reference']['frames'].items():
        if digest(fixture/name) != sha:
            raise ValueError(f'Reference asset changed: {name}')
    detail = output/stage
    regional_review.compare([job], detail, fixture/'truth',
                            fixture/'foreground' if (fixture/'foreground').is_dir() else None,
                            methods=('poisson',))
    entries = read(detail/'results.json')['methods']
    elapsed = record.get('execution_seconds')
    count = len(record['spec']['frame_mapping'])
    times = record.get('node_wall_seconds') or {}
    variant = job/'regional-variants'/'poisson'
    result.update(report=f'{stage}/report.html', frame_count=count,
                  poisson_status='verified' if variant.exists() else 'pending offline postprocessing',
                  backend_seconds=elapsed, backend_seconds_per_frame=elapsed/count if elapsed is not None else None,
                  node_seconds={'sampling': times.get('sample'), 'conditioning_including_vae_encode': times.get('condition'),
                                'isolated_vae_encode': None, 'vae_decode': times.get('decode')},
                  timing_status=record.get('node_timing'),
                  raw_output_bytes=sum((job/name).stat().st_size for name in record['outputs']),
                  poisson_output_bytes=sum((variant/name).stat().st_size for name in
                                           read(variant/'variant.json')['output_hashes']) if variant.exists() else None,
                  methods={entry['label'].rsplit(' / ', 1)[1]: summarize_method(entry, plan['evaluation_indices'])
                           for entry in entries})
    return result


def number(value):
    return '—' if value is None else f'{value:.3f}'


def chart(rows, title, horizontal):
    points = []
    for row in rows:
        x = row.get('backend_seconds')
        if horizontal == 'VRAM GiB':
            gpu = (row.get('resources') or {}).get('sampled_peaks', {}).get('gpu_used_bytes')
            x = gpu/2**30 if gpu is not None else None
        y = row.get('methods', {}).get('poisson', {}).get('spatial', {}).get('mae')
        if x is not None and y is not None:
            points.append((x, y, row['plan']['stage']))
    if not points:
        return f'<h2>{title}</h2><p>No measured Poisson results available.</p>'
    xmax = max(x for x, _, _ in points) or 1
    ymax = max(y for _, y, _ in points) or 1
    marks = []
    for x, y, label in points:
        i, j = 55+350*x/xmax, 220-170*y/ymax
        marks.append(f'<circle cx="{i:.1f}" cy="{j:.1f}" r="5"><title>{label}: {x:.3f}, {y:.3f}</title></circle>'
                     f'<text x="{i+7:.1f}" y="{j:.1f}">{label}</text>')
    return (f'<h2>{title}</h2><svg viewBox="0 0 510 270" width="510" role="img" aria-label="{title}">'
            '<path d="M55 35V220H443" fill="none" stroke="currentColor"/>'
            f'<text x="10" y="25">Masked RGB MAE (0–{ymax:.2f})</text>'
            f'<text x="55" y="250">{horizontal} (0–{xmax:.2f})</text>{"".join(marks)}</svg>')


def report(suite, reference_run=False):
    stages = reference_benchmark.STAGES if reference_run else STAGES
    prior = receipts(suite)
    resolution = next((prior[s]['plan']['selected_resolution'] for s in STAGES
                       if s in prior and s.startswith('t')), None)
    output = Path(mkdtemp(prefix='snapshot-', dir=suite))
    results = {}
    for stage in stages:
        if stage in prior:
            try:
                results[stage] = report_stage(stage, prior[stage], output)
            except (OSError, ValueError, KeyError) as error:
                results[stage] = {**prior[stage], 'status': 'blocked', 'reason': str(error)}
            results[stage]['attempts'] = [attempt_report(attempt) for attempt in
                                          [*prior[stage].get('previous_attempts', []), prior[stage]]]
        else:
            selected = resolution or (prior.get('regional') or {}).get('plan', {}).get('selected_resolution')
            reason = blocked(stage, selected, prior) if stage in RES_STAGE or selected or reference_run else 'Choose a practical resolution'
            results[stage] = {'status': 'blocked' if reason else 'ready', 'reason': reason}
    comparison = None
    if reference_run:
        matched = [Path(results[arm]['job']) for arm in ('a', *reference_benchmark.ARMS)
                   if results[arm]['status'] == 'completed']
        if matched:
            fixture = Path(prior['a']['plan']['fixture'])
            regional_review.compare(matched, output/'matched', fixture/'truth', fixture/'foreground',
                                    methods=('poisson',), evaluation_indices=list(range(38, 43)))
            comparison = 'matched/report.html'
    native_video.write(output/'results.json', {'schema': 1, 'stages': results,
                                              **({'matched_report': comparison} if reference_run else {})})
    table = []
    for stage, row in results.items():
        label = f'<a href="{row["report"]}">{stage}</a>' if 'report' in row else stage
        canvas = row.get('plan', {}).get('spec', {}).get('dimensions')
        size = '×'.join(map(str, canvas)) if canvas else '—'
        scores = [number(row.get('methods', {}).get(method, {}).get('spatial', {}).get('mae'))
                  for method in ('raw', 'poisson')]
        gpu = (row.get('resources') or {}).get('sampled_peaks', {}).get('gpu_used_bytes')
        columns = [size, row.get('frame_count', '—'), row['status'], *scores,
                   number(row.get('backend_seconds')), number(gpu/2**30 if gpu is not None else None),
                   row.get('reason') or '']
        table.append('<tr><th>'+label+'</th>'+''.join(f'<td>{escape(str(value))}</td>' for value in columns)+'</tr>')
    charts = []
    for title, stages in ([] if reference_run else [('Resolution', (*RES_STAGE, 'regional')),
                          ('Temporal window', tuple(s for s in STAGES if s.startswith('t')))]):
        charts.extend(chart([results[s] for s in stages], f'{title} quality versus {axis}', axis)
                      for axis in ('backend seconds', 'VRAM GiB'))
    title = 'Phase 6F reference conditioning' if reference_run else 'Phase 6E native video scaling'
    review_link = '<p><a href="matched/report.html">Synchronized 33-frame comparison</a></p>' if comparison else ''
    if reference_run:
        review_link += ('<p>B uses the full scene at source frame 21. C crops the sailboat in frame 21. '
                        'D uses the full scene at frame 60. These clean images come from the same synthetic scene '
                        'and reveal its appearance, but are outside both the t33 window and evaluation frames '
                        '38–42. Both source reference frames fall inside the optional t81 window.</p>')
    (output/'report.html').write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>'
        '<style>body{font:16px system-ui;margin:2rem}td,th{padding:.45rem;text-align:left}'
        'svg{max-width:100%}text{font-size:12px}circle{fill:#175da0}</style>'
        f'<h1>{title}</h1><a href="results.json">Machine-readable results</a>{review_link}'
        '<p>Temporal scores use the same central five frames. Review repair geometry and differences '
        'alongside temporal scores because blur can suppress variation.</p>'
        '<table><tr><th>Stage</th><th>Canvas</th><th>Frames</th><th>Status</th><th>Raw MAE</th>'
        '<th>Poisson MAE</th><th>Backend seconds</th><th>Sampled VRAM GiB</th><th>Reason</th></tr>'
        + ''.join(table) + '</table>' + attempt_table(results) + ''.join(charts) + '</html>', encoding='utf-8')
    return output/'report.html'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-benchmark', action='store_true', help='Use the separate Phase 6F benchmark receipts')
    parser.add_argument('--models', type=Path, default=Path.home()/'ai-video-data/models')
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('prepare')
    commands.add_parser('report')
    for action in ('plan', 'run', 'postprocess'):
        command = commands.add_parser(action)
        command.add_argument('stage', choices=(*STAGES, *reference_benchmark.STAGES))
        if action in ('plan', 'run'):
            command.add_argument('--resolution', choices=RES_STAGE)
        if action == 'run':
            command.add_argument('--approve', action='store_true', required=True)
            mode = command.add_mutually_exclusive_group()
            mode.add_argument('--reuse', type=Path)
            mode.add_argument('--resume', action='store_true')
            mode.add_argument('--retry-failed', action='store_true')
            mode.add_argument('--retry-blocked', action='store_true')
            command.add_argument('--max-temperature-c', type=thermal_threshold,
                                 help='CUDA stop threshold, 83–85°C (default 83°C)')
    options = parser.parse_args()
    phase = 'Phase 6F' if options.reference_benchmark else 'Phase 6E'
    if hasattr(options, 'stage') and ((options.stage in reference_benchmark.STAGES) != options.reference_benchmark):
        parser.error('Choose a stage belonging to the selected benchmark suite')
    config = configuration_directory()
    settings = load_settings('pc-video', config_dir=config)
    profile = settings.profile
    if profile['device'] != 'cuda' or profile['inference_provider'] != 'comfyui':
        parser.error(f'{phase} requires the pc-video CUDA ComfyUI profile')
    project = settings.projects/'pvrs'
    suite = project/'benchmarks'/('phase6f' if options.reference_benchmark else 'phase6e')
    try:
        with lock(suite):
            if options.action == 'prepare':
                fixture = project/'fixtures'/'phase6e-temporal'
                if options.reference_benchmark:
                    scaling_fixture.prepare(fixture)
                    reference_benchmark.prepare(fixture)
                else:
                    prepare = runpy.run_path(str(ROOT/'scripts/native-restoration-acceptance.py'))['prepare']
                    prepare(project/'fixtures')
                    scaling_fixture.prepare(fixture)
                print(suite)
            elif options.action == 'report':
                print(report(suite, options.reference_benchmark))
            elif options.action == 'postprocess':
                receipt = receipts(suite).get(options.stage)
                if not receipt or receipt['status'] != 'completed':
                    raise ValueError('Postprocessing requires a completed benchmark stage')
                job, _ = completed_job(receipt)
                print(regional_review.derive(job, 'poisson'))
            else:
                args, planned = plan(options.stage, options.resolution, project, config,
                                     settings.comfy_url, options.models)
                if options.action == 'plan':
                    print(json.dumps(planned, indent=2))
                else:
                    args.max_temperature_c = options.max_temperature_c
                    job = execute(options.stage, suite, project, args, planned, config,
                                  settings.comfy_url, options.reuse, options.resume, options.retry_failed,
                                  options.retry_blocked)
                    print(job)
    except (OSError, ValueError, KeyError, RuntimeError, httpx.HTTPError) as error:
        parser.exit(1, f'{phase}: {error}\n')


if __name__ == '__main__':
    main()
