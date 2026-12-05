"""Connect approved video frames to the still-image engine and reconcile job receipts."""
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from time import monotonic

import yaml

from . import inpaint
from .jobs import generation_parameters
from .mask_cache import normalized_json
from .masks import MaskResult, read_source, validate_mask
from .regions import DimensionLimits, RepairOptions, plan_regions
from .video_media import check_stamp, digest

TERMINAL_RETRY = {'failed', 'corrupt'}
GENERATION_FLAGS = ('width', 'height', 'steps', 'strength', 'cfg', 'sampler', 'scheduler', 'negative_prompt')


@dataclass(frozen=True)
class RepairSpec:
    runtime: object
    options: RepairOptions
    settings: dict
    key: str

    @property
    def parameters(self):
        return self.settings['parameters']


def repair_spec(runtime, options, prompt, seed, timeout, overrides):
    if runtime.model['type'] != 'inpainting' or not runtime.model.get('enabled', True):
        raise ValueError('Video repair requires an enabled inpainting model')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('A repair prompt is required')
    limits = DimensionLimits(**runtime.model.get('inference_dimensions', {}))
    parameters = generation_parameters(runtime, prompt, seed, timeout, overrides, dimension_multiple=limits.multiple)
    limits.check(parameters['width'], parameters['height'])
    settings = {'profile': runtime.profile_name, 'model': runtime.model_name, 'runtime': runtime.profile,
                'backend': runtime.comfy_url, 'model_config': runtime.model, 'components': inpaint.model_components(runtime.model),
                'workflow_sha256': digest(runtime.workflow), 'options': asdict(options), 'parameters': parameters}
    key = hashlib.sha256(normalized_json(settings).encode()).hexdigest()
    return RepairSpec(runtime, options, {**settings, 'timeout': timeout}, key)


def project_file(manifest, relative, *, job=False):
    root = manifest.directory.parent.parent.resolve()
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Video repair artifact is outside the project')
    if job and (len(path.parts) != 2 or path.parts[0] != 'inpainting'):
        raise ValueError('Invalid still-image job reference')
    full = root / path
    if full.resolve() != full:
        raise ValueError('Video repair artifact must not follow a symlink')
    return full


def row_at(manifest, index):
    return next(manifest.rows({'kind': 'frame', 'start': index}))


def approval(manifest, row):
    if (row['analysis_status'] != 'valid' or row['extraction_status'] != 'extracted'
            or not row['frame_path'] or not row['mask_path'] or not row['analysis_identity']):
        raise ValueError('Frame has no valid approved mask and extracted image')
    result = json.loads(row['mask_result'])
    result['source_dimensions'] = tuple(result['source_dimensions'])
    if result['source_identifier'] != row['frame_sha256']:
        raise ValueError('Mask approval refers to another source image')
    base = manifest.time_base
    return inpaint.ApprovedAnalysis(
        manifest.artifact(row['mask_path']), row['mask_sha256'], MaskResult(**result),
        json.loads(row['mask_cache'] or '{}'),
        {'frame_id': row['frame_id'], 'frame_index': row['frame_index'], 'pts': row['pts'],
         'time_base': [base.numerator, base.denominator], 'video_sha256': manifest.metadata['sha256']},
        row['analysis_identity'])


def validate_repaired(manifest, row, output, expected_sha=None):
    approved = approval(manifest, row)
    _, source, _, mask = approved.read(manifest.artifact(row['frame_path']))
    data = output.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if expected_sha is not None and actual != expected_sha:
        raise ValueError('Repaired output SHA-256 changed')
    inpaint.validate_output(source, mask, read_source(data))
    return actual


def validate_skipped(manifest, row):
    if row['analysis_status'] != 'empty' or not row['frame_path'] or not row['mask_path']:
        raise ValueError('Frame has no validated empty mask')
    frame = manifest.artifact(row['frame_path'])
    mask = manifest.artifact(row['mask_path'])
    expected_path = str(frame.relative_to(manifest.directory.parent.parent))
    if row['output_path'] != expected_path or row['output_sha256'] != row['frame_sha256']:
        raise ValueError('Skipped output must reference the original extracted PNG')
    if digest(frame) != row['frame_sha256']:
        raise ValueError('Skipped source PNG SHA-256 changed')
    payload = mask.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row['mask_sha256'] or validate_mask(
            BytesIO(payload), (row['width'], row['height'])).getbbox():
        raise ValueError('Skipped mask identity changed')


def start_attempt(manifest, row, spec, *, retry=False):
    with manifest.db:
        index = row['frame_index']
        if retry:
            manifest.db.execute('UPDATE frames SET repair_status=? WHERE frame_index=? AND repair_status=?',
                                ('ready', index, row['repair_status']))
        cursor = manifest.db.execute(
            """INSERT INTO repair_attempts (frame_index,state,repair_key,settings,
               frame_sha256,mask_sha256,analysis_identity) VALUES (?,?,?,?,?,?,?)""",
            (index, 'running', spec.key, normalized_json(spec.settings), row['frame_sha256'],
             row['mask_sha256'], row['analysis_identity']))
        attempt_id = cursor.lastrowid
        manifest.db.execute("""UPDATE frames SET repair_status='running', repair_attempt_id=?, repair_error=NULL
                               WHERE frame_index=? AND repair_status='ready'""", (attempt_id, index))
        if manifest.db.execute('SELECT changes()').fetchone()[0] != 1:
            raise ValueError('Only ready frames can start an attempt')
    return attempt_id


def attach_job(manifest, row, attempt_id, job):
    relative = str(job.relative_to(manifest.directory.parent.parent))
    with manifest.db:
        manifest.db.execute('UPDATE repair_attempts SET job_path=? WHERE id=?', (relative, attempt_id))
        history = json.loads(row['inference_jobs'])
        manifest.db.execute('UPDATE frames SET inference_jobs=? WHERE frame_index=?',
                            (json.dumps([*history, relative]), row['frame_index']))


def finish_attempt(manifest, row, attempt, state, *, output=None, sha=None, requests=0, elapsed=None, error=None):
    with manifest.db:
        manifest.db.execute("""UPDATE repair_attempts SET state=?, output_path=?, output_sha256=?,
                               requests=?, elapsed_seconds=?, error=? WHERE id=?""",
                            (state, output, sha, requests, elapsed, error, attempt['id']))
        if row['repair_attempt_id'] == attempt['id']:
            manifest.db.execute(
                """UPDATE frames SET repair_status=?, output_path=coalesce(?, output_path),
                   output_sha256=coalesce(?, output_sha256), repair_key=coalesce(?, repair_key),
                   repair_error=? WHERE frame_index=?""",
                ('ready' if state == 'interrupted' else state, output, sha,
                 attempt['repair_key'] if state == 'completed' else None, error, row['frame_index']))
    return state


def reconcile(manifest, index, *, interrupted=False, fallback_error=None):
    row = row_at(manifest, index)
    attempt = manifest.db.execute('SELECT * FROM repair_attempts WHERE id=?',
                                  (row['repair_attempt_id'],)).fetchone()
    if attempt is None:
        raise ValueError('Missing repair attempt receipt')
    metadata = {}
    job = None
    if attempt['job_path']:
        try:
            job = project_file(manifest, attempt['job_path'], job=True)
            metadata = yaml.safe_load(project_file(manifest, f"{attempt['job_path']}/job.yaml").read_text())
            if not isinstance(metadata, dict):
                raise ValueError('Still-image job receipt is invalid')
        except (OSError, ValueError, yaml.YAMLError) as error:
            return finish_attempt(manifest, row, attempt, 'uncertain', requests=attempt['requests'],
                                  error=f'Backend execution cannot be determined: {error}')
    requests = metadata.get('requests', [])
    submitted = sum(bool(r.get('prompt_id')) for r in requests)
    elapsed = metadata.get('elapsed_seconds')
    status = metadata.get('status')
    if job and (job / 'image-000.png').is_file():
        try:
            if (metadata.get('input_sha256') != attempt['frame_sha256']
                    or metadata.get('approved_snapshot_sha256') != attempt['mask_sha256']
                    or metadata.get('approval_identity') != attempt['analysis_identity']
                    or row['analysis_identity'] != attempt['analysis_identity']
                    or row['mask_sha256'] != attempt['mask_sha256']
                    or not requests or any(request['status'] != 'completed' for request in requests)
                    or len(requests) != metadata.get('region_plan', {}).get('inference_requests')):
                raise ValueError('Still-image job receipt does not match the approved inputs')
            relative = f"{attempt['job_path']}/image-000.png"
            sha = validate_repaired(manifest, row, project_file(manifest, relative))
        except (OSError, ValueError) as error:
            return finish_attempt(manifest, row, attempt, 'corrupt', error=str(error),
                                  elapsed=elapsed, requests=submitted)
        return finish_attempt(manifest, row, attempt, 'completed', output=relative, sha=sha, requests=submitted,
                              elapsed=elapsed)
    if status == 'completed':
        state = 'corrupt'
    elif status == 'unknown' or any(r.get('status') in ('submitting', 'queued', 'processing', 'downloading', 'unknown')
                                    for r in requests):
        state = 'uncertain'
    elif status == 'failed' and not (interrupted and not submitted):
        state = 'failed'
    elif submitted:
        state = 'uncertain'
    elif fallback_error and not interrupted:
        state = 'failed'
    else:
        state = 'interrupted'
    description = {'corrupt': 'Published output is missing', 'uncertain': 'Backend execution may have occurred',
                   'interrupted': 'Interrupted before backend submission'}.get(state)
    return finish_attempt(manifest, row, attempt, state, requests=submitted, elapsed=elapsed,
                          error=fallback_error or metadata.get('error') or description)


def inspect(manifest, row, spec=None):
    state = row['repair_status']
    try:
        if state == 'skipped':
            validate_skipped(manifest, row)
        elif state == 'completed':
            approved = approval(manifest, row)
            approved.read(manifest.artifact(row['frame_path']))
            if not row['output_path'] or not row['output_sha256']:
                return 'corrupt', 'Completed row has no verified output reference'
            try:
                validate_repaired(manifest, row, project_file(manifest, row['output_path']), row['output_sha256'])
            except (OSError, ValueError) as error:
                return 'corrupt', str(error)
            if spec is not None and row['repair_key'] != spec.key:
                return 'stale', 'Effective inference settings differ from the completed job'
        elif state in {'ready', 'failed', 'corrupt', 'uncertain'}:
            approved = approval(manifest, row)
            frame = manifest.artifact(row['frame_path'])
            with frame.open('rb') as stream:
                header = stream.read(26)
            if header[24:25] == b'\x10':
                return 'unsupported', '16-bit frame requires an explicit future conversion workflow'
            approved.read(frame)
    except (OSError, ValueError, TypeError, KeyError) as error:
        return 'invalid_input', str(error)
    return state, row['repair_error']


def plan_repairs(manifest, selection, spec=None, *, retry=False, replace_stale=False, retry_uncertain=False,
                 limit=None, details=False):
    counts, eligible, errors, frames = {}, [], [], []
    requests, pixels = 0, 0
    for row in manifest.rows(selection):
        state, message = inspect(manifest, row, spec)
        counts[state] = counts.get(state, 0) + 1
        index = row['frame_index']
        if details:
            frames.append({'frame_index': index, 'pts': row['pts'], 'state': state, 'error': message,
                           'output_path': row['output_path'], 'output_sha256': row['output_sha256'],
                           'inference_jobs': json.loads(row['inference_jobs'])})
        if message and len(errors) < 100:
            errors.append({'frame_index': index, 'state': state, 'error': message})
        allowed = ((state == 'ready' and not retry) or (retry and state in TERMINAL_RETRY)
                   or (replace_stale and state == 'stale') or (retry_uncertain and state == 'uncertain'))
        if not allowed:
            continue
        eligible.append(index)
        if spec is not None and (limit is None or len(eligible) <= limit):
            _, _, _, mask = approval(manifest, row).read(manifest.artifact(row['frame_path']))
            dimensions, limits = inpaint.plan_settings(spec.runtime, spec.parameters)
            _, regions = plan_regions(mask, *dimensions, spec.options, limits)
            requests += len(regions)
            pixels += sum(region.canvas.width * region.canvas.height for region in regions)
    elapsed = manifest.db.execute(
        "SELECT avg(elapsed_seconds) FROM repair_attempts WHERE state='completed' AND repair_key=?",
        (spec.key,)).fetchone()[0] if spec else None
    clause, values = manifest.select(selection)
    acknowledged = manifest.db.execute(
        f'''SELECT coalesce(sum(requests),0) FROM repair_attempts
            WHERE frame_index IN (SELECT frame_index FROM frames WHERE ({clause}))''', values).fetchone()[0]
    result = {'total_frames': sum(counts.values()), 'states': counts, 'eligible_frames': len(eligible),
              'acknowledged_inference_requests_to_date': acknowledged,
              'scheduled_frames': len(eligible[:limit]), 'estimated_requests_for_selection': requests,
              'estimated_pixels_for_selection': pixels,
              'estimated_remaining_seconds': round(elapsed * len(eligible), 3) if elapsed is not None else None,
              'remaining_time_basis': 'Mean job time for previous completed jobs with matching settings'
              if elapsed is not None else None, 'diagnostics': errors}
    if details:
        result['frames'] = frames
    return result, eligible[:limit]


def run_repairs(manifest, project_name, spec, operation):
    selection = operation['selection']
    retries = {key: operation.get(key, False) for key in ('retry', 'replace_stale', 'retry_uncertain')}
    _, stamp = manifest.verify_source()
    source = Path(manifest.metadata['source'])
    start = monotonic()
    if next(manifest.rows(selection), None) is None:
        raise ValueError('No frames match the selected range')
    recovered = recover_pending(manifest, selection, spec)
    initial, indices = plan_repairs(manifest, selection, spec, limit=operation['limit'], **retries)
    print(json.dumps({'repair_plan': initial}), file=sys.stderr, flush=True)
    actual_requests = completed = failed = uncertain = attempted = 0
    for index in indices:
        check_stamp(source, stamp)
        row = row_at(manifest, index)
        approved = approval(manifest, row)
        attempt_id = start_attempt(manifest, row, spec, retry=row['repair_status'] != 'ready')
        failure = None
        interrupted = False
        try:
            inpaint.repair_job(
                spec.runtime.projects, project_name, manifest.artifact(row['frame_path']), None,
                approved_analysis=approved, load_inference=lambda: spec.runtime, options=spec.options,
                prompt=spec.parameters['prompt'], seed=spec.parameters['seed'], timeout=spec.settings['timeout'],
                on_job_created=lambda job: attach_job(manifest, row, attempt_id, job),
                **{flag: spec.parameters[flag] for flag in GENERATION_FLAGS})
        except (Exception, KeyboardInterrupt) as error:
            interrupted = isinstance(error, KeyboardInterrupt)
            failure = str(error) or type(error).__name__
        state = reconcile(manifest, index, interrupted=interrupted, fallback_error=failure)
        receipt = manifest.db.execute('SELECT requests FROM repair_attempts WHERE id=?', (attempt_id,)).fetchone()
        actual_requests += receipt['requests']
        completed += state == 'completed'
        failed += state in ('failed', 'corrupt')
        uncertain += state == 'uncertain'
        attempted += 1
        elapsed = monotonic() - start
        remaining = initial['eligible_frames'] - attempted
        print(json.dumps({'frame_index': index, 'state': state, 'actual_inference_requests': actual_requests,
                          'completed_repairs': completed, 'skipped_frames': initial['states'].get('skipped', 0),
                          'failed_repairs': failed, 'uncertain_repairs': uncertain, 'elapsed_seconds': round(elapsed, 3),
                          'remaining_frames': remaining, 'estimated_remaining_seconds':
                              round(elapsed / attempted * remaining, 3)}), file=sys.stderr, flush=True)
        if interrupted:
            raise KeyboardInterrupt
    check_stamp(source, stamp)
    final, _ = plan_repairs(manifest, selection, spec)
    return {**final, 'attempted': attempted, 'completed_repairs': completed, 'failed_repairs': failed,
            'recovered_repairs': recovered, 'uncertain_repairs': uncertain,
            'actual_inference_requests': actual_requests, 'elapsed_seconds': round(monotonic() - start, 3)}


def recover_pending(manifest, selection, spec):
    recovered = 0
    clause, params = manifest.select(selection)
    candidates = manifest.db.execute(
        f"SELECT frame_index FROM frames WHERE ({clause}) AND repair_status IN ('running', 'uncertain')",
        params).fetchall()
    for (index,) in candidates:
        state = reconcile(manifest, index)
        if state == 'uncertain':
            row = row_at(manifest, index)
            attempt = manifest.db.execute('SELECT * FROM repair_attempts WHERE id=?',
                                          (row['repair_attempt_id'],)).fetchone()
            if attempt['repair_key'] != spec.key or not attempt['job_path']:
                continue
            job = project_file(manifest, attempt['job_path'], job=True)
            try:
                inpaint.recover_submitted_job(spec.runtime, job, manifest.artifact(row['frame_path']),
                                              approval(manifest, row), spec.options, spec.parameters)
            except Exception as error:
                manifest.update(index, repair_error=f'Backend recovery could not confirm an output: {error}')
                continue
            state = reconcile(manifest, index)
        if state == 'completed':
            recovered += 1
    return recovered
