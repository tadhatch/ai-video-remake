from fractions import Fraction
from pathlib import Path
import runpy
import shutil

import pytest

from app import native_scaling as scaling, native_video, scaling_fixture


CONFIG = Path(__file__).resolve().parents[1]/'config'
ENDPOINT = 'http://127.0.0.1:1'


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='FFmpeg tools required')
def test_dry_plan_retains_common_frames_and_independent_axes(tmp_path, monkeypatch):
    def no_backend(*_):
        pytest.fail('Dry planning must not contact ComfyUI')

    monkeypatch.setattr(native_video, 'ComfyVideo', no_backend)
    project = tmp_path/'pvrs'
    runpy.run_path(str(CONFIG.parent/'scripts/native-restoration-acceptance.py'))['prepare'](project/'fixtures')
    fixture = project/'fixtures'/'phase6e-temporal'
    scaling_fixture.prepare(fixture)
    for stage, dimensions in scaling.RES_STAGE.items():
        _, plan = scaling.plan(stage, None, project, CONFIG, ENDPOINT, tmp_path/'no-models')
        assert plan['spec']['dimensions'] == list(dimensions)
        assert plan['geometry']['expansion_radius'] == 0
        assert len(plan['spec']['frame_mapping']) == 5
    _, regional = scaling.plan('regional', 'r384', project, CONFIG, ENDPOINT, tmp_path/'no-models')
    assert regional['geometry']['expansion_radius'] == 8
    assert regional['spec']['regional_geometry']['effective_strategy'] == 'regional'
    baseline = None
    for count in scaling.WINDOWS:
        _, plan = scaling.plan(f't{count}', 'r384', project, CONFIG, ENDPOINT, tmp_path/'no-models')
        frames = plan['spec']['frame_mapping']
        assert len(frames) == count
        assert all(Fraction(row['source_duration']) == Fraction(1, 12) for row in frames)
        assert plan['spec']['dimensions'] == [384, 224]
        shared = [row for row in frames if row['index'] in plan['evaluation_indices']]
        if baseline is None:
            baseline = shared
        assert [row['index'] for row in shared] == list(range(38, 43))
        keys = ('index', 'source_pts', 'source_duration', 'source_dimensions', 'canvas_box')
        assert [{k: r[k] for k in keys} for r in shared] == [{k: r[k] for k in keys} for r in baseline]
    assert not (project/'native-video').exists()
    reference, foreground, mask, damaged = scaling_fixture.frame(40)
    assert reference.tobytes() != damaged.tobytes()
    assert foreground.getbbox() and mask.getbbox()
    assert scaling_fixture.frame(39)[2].getbbox() is None


def test_stage_gates_and_shared_scoring():
    assert scaling.blocked('r384', None, {}) == 'r256 must complete first'
    assert scaling.blocked('t17', 'r384', {'r384': {'status': 'completed'}}) == 't5 must complete first'
    assert 'uncertain' in scaling.blocked('t5', 'r256', {'r384': {'status': 'uncertain'}})
    assert scaling.blocked('t9', 'r256', {'r256': {'status': 'completed'},
                                         't5': {'status': 'completed',
                                                'plan': {'selected_resolution': 'r384'}}})
    label = 'repaired to original'
    entry = {'frames': [{'source_frame': i, 'against_ground_truth': {'mae': i},
                         'temporal': {'transition': label, 'score': i}} for i in range(10)],
             'spatial_means': {'mae': 0}, 'temporal_means': {label: 0}, 'cpu_postprocessing_seconds': 0}
    assert scaling.summarize_method(entry, [4, 5, 6]) == {
        'spatial': {'mae': 5}, 'temporal': {label: 5.5}, 'cpu_postprocessing_seconds': 0,
        'cpu_postprocessing_seconds_per_frame': 0}


def test_lost_submission_blocks_progression_and_never_resubmits(tmp_path, monkeypatch):
    from types import SimpleNamespace

    suite = tmp_path/'suite'
    suite.mkdir()
    planned = {'selected_resolution': None}
    args = SimpleNamespace(name='phase6e-r256')
    submissions = []

    def lost(*_):
        submissions.append(True)
        job = tmp_path/'native-video'/args.name
        job.mkdir(parents=True)
        native_video.write(job/'job.json', {'status': 'uncertain'})
        raise RuntimeError('lost acknowledgement')

    monkeypatch.setattr(native_video, 'run', lost)
    with pytest.raises(RuntimeError, match='lost acknowledgement'):
        scaling.execute('r256', suite, tmp_path, args, planned, CONFIG, ENDPOINT)
    with pytest.raises(ValueError, match='No new submission'):
        scaling.execute('r256', suite, tmp_path, args, planned, CONFIG, ENDPOINT, resume=True)
    with pytest.raises(ValueError, match='requires review'):
        scaling.execute('r384', suite, tmp_path, args, planned, CONFIG, ENDPOINT)
    assert len(submissions) == 1
    assert 'lost acknowledgement' in scaling.report(suite).read_text()


OLD_PROMPT = 'f519cf46-e726-4cb6-adec-5d40dc8d186d'


def failed_history():
    return {'status': {'status_str': 'error', 'completed': False, 'messages': [
        ['execution_start', {'prompt_id': OLD_PROMPT, 'timestamp': 1000}],
        ['execution_interrupted', {'prompt_id': OLD_PROMPT, 'node_type': 'KSampler', 'timestamp': 4000}]]},
        'outputs': {}}


@pytest.mark.parametrize('case', ['terminal', 'running', 'pending', 'ambiguous', 'wrong-prompt',
                                  'completed', 'missing', 'unreachable', 'queue-changed'])
def test_retry_terminal_history_check(case, monkeypatch):
    import httpx
    from app.comfy_video import ComfyVideo

    queues = 0

    def backend(request):
        nonlocal queues
        assert request.method == 'GET'
        if request.url.path == '/queue':
            queues += 1
            if case == 'unreachable':
                raise httpx.ConnectError('offline')
            queue = {'queue_running': [], 'queue_pending': []}
            if case == 'running' or case == 'queue-changed' and queues > 1:
                queue['queue_running'] = [[0, OLD_PROMPT]]
            if case == 'pending':
                queue['queue_pending'] = [[0, OLD_PROMPT]]
            if case == 'ambiguous':
                queue.pop('queue_pending')
            return httpx.Response(200, json=queue)
        assert request.url.path == f'/history/{OLD_PROMPT}'
        history = failed_history()
        if case == 'wrong-prompt':
            history['status']['messages'][-1][1]['prompt_id'] = 'other'
        if case == 'completed':
            history['status']['completed'] = True
        return httpx.Response(200, json={} if case == 'missing' else {OLD_PROMPT: history})

    with ComfyVideo(ENDPOINT, transport=httpx.MockTransport(backend)) as client:
        if case == 'terminal':
            assert client.terminal_failure(OLD_PROMPT) == failed_history()
            assert queues == 2
        else:
            with pytest.raises((ValueError, httpx.ConnectError)):
                client.terminal_failure(OLD_PROMPT)


@pytest.mark.parametrize('interrupted', [False, True])
def test_explicit_retry_preserves_failed_attempt_and_recovers(tmp_path, monkeypatch, interrupted):
    from types import SimpleNamespace
    import httpx

    suite = tmp_path/'suite'
    suite.mkdir()
    old = tmp_path/'native-video'/'phase6e-t65'
    old.mkdir(parents=True)
    planned = {'stage': 't65', 'selected_resolution': 'r512', 'spec': {'seed': 42}}
    spec = {'seed': 42, 'backend': ENDPOINT, 'cuda_telemetry': {'limits': {'max_temperature_c': 83}}}
    native_video.write(old/'job.json', {'spec': spec, 'status': 'failed', 'prompt_id': OLD_PROMPT})
    native_video.write(old/'workflow.json', {'sample': {}})
    native_video.write(old/'resources.json', {'thresholds': {'max_temperature_c': 83},
                                             'samples': [{'temperature_c': 83, 'gpu_used_bytes': 100}]})
    snapshot = {path.name: path.read_bytes() for path in old.iterdir()}
    native_video.write(suite/'stage-t65.json', {'plan': planned, 'status': 'failed', 'job': str(old),
                                                'reused': False, 'reason': 'GPU temperature threshold exceeded',
                                                'prompt_id': OLD_PROMPT})
    args = SimpleNamespace(name=old.name, max_temperature_c=85)
    attempts = []
    submissions = []

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def terminal_failure(self, prompt):
            assert prompt == OLD_PROMPT
            return failed_history()

        def submit(self, _):
            submissions.append(True)
            return 'new-prompt'

    monkeypatch.setattr(scaling, 'ComfyVideo', lambda endpoint: Client())

    def run(options, *_):
        assert options.name == 'phase6e-t65-attempt-2'
        assert options.max_temperature_c == 85
        assert options.previous_prompt_ids == (OLD_PROMPT,)
        job = old.parent/options.name
        state_path = job/'job.json'
        attempts.append(job)
        if not job.exists():
            job.mkdir()
            state = {'spec': {**spec, 'cuda_telemetry': {'limits': {'max_temperature_c': 85}}}}
            native_video.submit_once(Client(), {}, state, lambda: native_video.write(state_path, state),
                                     previous_prompt_ids=options.previous_prompt_ids)
            if interrupted:
                state['status'] = 'uncertain'
                native_video.write(state_path, state)
                raise httpx.ReadTimeout('lost polling connection')
        else:
            state = scaling.read(state_path)
        assert state['prompt_id'] == 'new-prompt'
        native_video.write(state_path, {**state, 'status': 'completed'})

    def verify(job, plan):
        assert plan == planned
        state = scaling.read(job/'job.json')
        assert state['status'] == 'completed'
        return state

    monkeypatch.setattr(native_video, 'run', run)
    monkeypatch.setattr(scaling, 'verify', verify)
    run_stage = lambda **kwargs: scaling.execute('t65', suite, tmp_path, args, planned, CONFIG, ENDPOINT, **kwargs)
    with pytest.raises(ValueError, match='No new submission'):
        run_stage(resume=True)
    if interrupted:
        with pytest.raises(httpx.ReadTimeout):
            run_stage(retry_failed=True)
        with pytest.raises(ValueError, match='recorded failed'):
            run_stage(retry_failed=True)
        assert 't65 requires review' in scaling.blocked('t81', 'r512', scaling.receipts(suite))
        args.max_temperature_c = None
        with pytest.raises(ValueError, match='same thermal threshold'):
            run_stage(resume=True)
        args.max_temperature_c = 85
        job = run_stage(resume=True)
    else:
        job = run_stage(retry_failed=True)
    assert job != old and attempts[0] == job and len(submissions) == 1
    assert {path.name: path.read_bytes() for path in old.iterdir()} == snapshot
    assert run_stage() == job
    with pytest.raises(ValueError, match='completed benchmark'):
        run_stage(retry_failed=True)
    receipt = scaling.receipts(suite)['t65']
    assert not scaling.blocked('t81', 'r512', {
        **{stage: {'status': 'completed', 'plan': planned} for stage in ('r512', 't5', 't9', 't17', 't33')},
        't65': receipt})
    prior = scaling.attempt_report(receipt['previous_attempts'][0])
    assert prior['status'] == 'failed' and prior['max_temperature_c'] == 83
    assert prior['execution_seconds'] == 3 and prior['prompt_id'] == OLD_PROMPT
    assert prior['resources']['sampled_peaks']['temperature_c'] == 83
    assert scaling.attempt_report(receipt)['max_temperature_c'] == 85
    monkeypatch.setattr(scaling, 'report_stage', lambda stage, receipt, output: {'status': 'completed'})
    report = scaling.report(suite)
    attempts = scaling.read(report.parent/'results.json')['stages']['t65']['attempts']
    assert [attempt['status'] for attempt in attempts] == ['failed', 'completed']
    assert OLD_PROMPT in report.read_text() and 'GPU temperature threshold exceeded' in report.read_text()


def test_duplicate_prompt_acknowledgement_is_uncertain():
    from types import SimpleNamespace

    client = SimpleNamespace(submit=lambda _: OLD_PROMPT)
    state = {}
    with pytest.raises(RuntimeError, match='previous attempt prompt ID'):
        native_video.submit_once(client, {}, state, lambda: None, previous_prompt_ids=(OLD_PROMPT,))
    assert state['status'] == 'uncertain' and 'prompt_id' not in state


@pytest.mark.parametrize('other', ['--resume', '--reuse'])
def test_retry_cli_excludes_other_modes(other):
    import subprocess
    import sys

    extra = ['existing-job'] if other == '--reuse' else []
    result = subprocess.run([sys.executable, '-m', 'app.native_scaling', 'run', 't65', '--resolution',
                             'r512', '--approve', '--retry-failed', other, *extra],
                            capture_output=True, text=True)
    assert result.returncode == 2 and 'not allowed with argument' in result.stderr
