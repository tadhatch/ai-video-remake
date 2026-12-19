import json
from pathlib import Path
import runpy
import shutil

import httpx
import pytest

from app.cli import main as app_cli
from app.jobs import write_yaml
from app.long_video_cli import main as plan_cli
from app.long_video_execution import Execution
from app.long_video_run import execution_report
from app.video_media import digest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
pytestmark = pytest.mark.skipif(not (shutil.which('ffmpeg') and shutil.which('ffprobe')), reason='FFmpeg required')


@pytest.fixture
def execution(tmp_path, monkeypatch, capsys):
    projects = tmp_path / 'projects'
    monkeypatch.setenv('AI_PROJECTS_DIR', str(projects))
    project = projects / 'pvrs'
    project.mkdir(parents=True)

    def forbidden(*args, **kwargs):
        pytest.fail('Simulation constructed a backend request')

    monkeypatch.setattr(httpx.Client, 'send', forbidden)

    def setup(*, options=(), vfr=False, audio=False):
        directory = project / 'fixture'
        if vfr or audio:
            source, masks = runpy.run_path(str(SCRIPTS / 'video-acceptance.py'))['fixture'](directory, vfr=vfr)
        else:
            runpy.run_path(str(SCRIPTS / 'long-video-fixture.py'))['prepare'](directory, 11)
            source, masks = directory / 'source.mp4', directory / 'masks'
        write_yaml(project / 'project.yaml', {'source': str(source)})
        assert app_cli(['video-init', 'pvrs', 'sim', '--source', str(source)]) == 0
        assert app_cli(['video-analyze', 'pvrs', 'sim', '--all', '--masks', str(masks)]) == 0
        capsys.readouterr()
        plan_cli(['plan', 'pvrs', 'sim', '--length', '9', '--overlap', '4', '--prompt', 'repair',
                  '--width', '160', '--height', '96', '--explicit-scenes-only', *options])
        return Execution(Path(json.loads(capsys.readouterr().out)['path']))

    return setup


def test_padded_execution_recovers_ack_without_duplicates_and_assembles(execution):
    e = execution()
    immutable = e.path.read_bytes()
    source = Path(e.plan['source']['source'])
    identity = digest(source)
    with pytest.raises(ValueError, match='init --approve'):
        e.advance()
    e.initialize()
    assert e.advance(fault='interrupt')[0]['status'] == 'queued'
    with pytest.raises(ValueError, match='unresolved'):
        e.advance('w000002')
    resumed = e.advance(resume=True)[0]
    assert resumed['status'] == 'completed'
    assert list((e.root / 'backend').glob('*.json')) == [e.root / 'backend' / f'{resumed["prompt_id"]}.json']
    assert e.advance(resume=True) == []
    with pytest.raises(ValueError, match='must complete'):
        e.final_frames()
    result = e.advance(limit=2)[0]
    assert result['status'] == 'completed'
    assert result['validation']['padding_excluded'] == 3
    assert len(result['validation']['outputs']) == 6
    final = e.final_frames()
    assert len(final) == 11
    assert all(digest(Path(item['path'])) == item['sha256'] for item in final)
    assert final[0]['owner'] == 'source-png'
    candidates = e.candidates()
    assert len(candidates) == 2
    assert candidates['w000001']['6']['sha256'] != candidates['w000002']['6']['sha256']
    assert final[6]['sha256'] == candidates[final[6]['owner']]['6']['sha256']
    master = e.assemble()
    assert master['verification']['lossless_frames_verified'] == 11
    assert master['verification']['max_timestamp_error_seconds'] < .001
    assert [item['pts'] for item in master['plan']['frames']] == [item['source_pts'] for item in final]
    assert e.assemble()['reused']
    assert 'CPU-authored' in execution_report(e).read_text()
    assert e.path.read_bytes() == immutable
    assert digest(source) == identity


@pytest.mark.parametrize('fault,status', [
    ('preflight', 'blocked'), ('busy', 'blocked'), ('failed', 'failed'), ('uncertain', 'uncertain'),
    ('missing-history', 'uncertain'), ('corrupt', 'corrupt'), ('count', 'corrupt'), ('order', 'corrupt'),
])
def test_failure_scenarios_and_retry_guards(execution, fault, status):
    e = execution()
    e.initialize()
    first = e.advance(limit=2, fault=fault)[0]
    assert first['status'] == status
    assert not e.attempts('w000002')
    folder, _ = e.attempts('w000001')[0]
    assert not (folder / 'outputs').exists()
    original = (folder / 'job.json').read_bytes()
    if status in ('blocked', 'failed'):
        next_result = e.advance('w000001', retry=True)[0]
        assert next_result['attempt_number'] == 2 and next_result['status'] == 'completed'
        assert next_result['attempt_id'] != first['attempt_id']
        assert next_result['prompt_id'] != first['prompt_id']
        assert (folder / 'job.json').read_bytes() == original
    else:
        with pytest.raises(ValueError):
            e.advance('w000001', retry=True)
        if status == 'uncertain':
            assert e.advance(resume=True)[0]['status'] == 'uncertain'
            assert len(list((e.root / 'backend' / 'submissions').glob('*.json'))) == 1
        assert len(e.attempts('w000001')) == 1


def test_scene_skip_source_mask_mutation_and_explicit_reference(execution):
    e = execution(options=('--cut', '3', '--cut', '4', '--reference', '0'))
    assert e.windows['w000001']['source_range'] == [0, 3]
    with pytest.raises(ValueError, match='explicit source reference'):
        e.initialize({'w000002': 0})
    e.initialize({'w000001': 0})
    item = e.advance()[0]
    assert item['reference_source_index'] == 0
    assert 'reference.png' in item['staged_input_hashes']
    assert e.advance('w000002')[0]['status'] == 'skipped'
    assert len(list((e.root / 'backend').glob('*.json'))) == 1
    mask = e.video / e.plan['frames'][1]['mask_path']
    mask.write_bytes(b'mutated')
    with pytest.raises(ValueError, match='changed'):
        e.advance()


@pytest.mark.parametrize('vfr,options', [(True, ()), (False, ('--fps', '24'))])
def test_unsupported_cadence_blocks_initialization(execution, vfr, options):
    e = execution(vfr=vfr, options=options)
    with pytest.raises(ValueError, match='exact CFR'):
        e.initialize()
    assert not e.root.exists()


def test_corrupt_candidate_blocks_reuse_and_final_publication(execution):
    e = execution()
    e.initialize()
    e.advance(limit=2)
    chosen = e.final_frames()[6]
    assert len(chosen['repair_candidates']) == 2
    Path(chosen['path']).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='hash changed'):
        e.final_frames()
    with pytest.raises(ValueError, match='hash changed'):
        e.advance('w000001')


def test_exact_mux_clock_and_audio_subtitle_streams(execution):
    e = execution(audio=True, options=('--fps', '25'))
    e.initialize()
    assert e.advance()[0]['status'] == 'completed'
    verified = e.assemble()['verification']
    assert verified['max_timestamp_error_seconds'] == 0
    assert verified['lossless_frames_verified'] == 6
    assert {track['type'] for track in verified['tracks']} == {'audio', 'subtitle'}


def test_configuration_drift_blocks_execution(execution, tmp_path):
    from app.config import ROOT

    e = execution()
    e.initialize()
    config = tmp_path / 'changed-config'
    shutil.copytree(ROOT / 'config', config)
    profiles = config / 'profiles.yaml'
    profiles.write_text(profiles.read_text().replace('docker-wsl2', 'different-runtime'))
    with pytest.raises(ValueError, match='profile has changed'):
        Execution(e.path, config).advance()
    assert not list((e.root / 'backend').glob('*.json'))


# Import-time capture lets the live harness forbid non-mocked HTTP even though
# the shared fixture replaces Client.send for simulator tests.
_HTTP_SEND = httpx.Client.send


@pytest.fixture
def live_execution(execution, tmp_path, monkeypatch):
    from io import BytesIO
    import time
    import uuid

    from PIL import Image
    from app import native_video
    from app.comfy_video import ComfyVideo
    from app.long_video_live import LiveExecution

    class Harness:
        fault = None
        posts = 0
        cancelled = 0
        telemetry_samples = 0
        jobs = {}

        def telemetry(self, url):
            self.telemetry_samples += 1
            if self.fault == 'preflight':
                raise ValueError('Mock telemetry unavailable')
            epoch = time.time()
            gib = 2**30
            return {'epoch': epoch, 'gpu_used_bytes': gib, 'gpu_total_bytes': gib * 8,
                    'gpu_utilization_percent': 30, 'temperature_c': 83 if self.fault == 'thermal' and self.posts else 55,
                    'allocated_bytes': 0, 'reserved_bytes': 0, 'peak_allocated_bytes': 0,
                    'peak_reserved_bytes': 0, 'container_memory_bytes': gib, 'container_limit_bytes': gib * 32,
                    'wsl_available_bytes': gib * 16, 'wsl_swap_bytes': 0, 'disk_free_bytes': gib * 50,
                    'host': {'epoch': epoch, 'available_bytes': gib * 24,
                             'pagefile_used_bytes': 0, 'disk_free_bytes': gib * 50}}

        def handle(self, request):
            path = request.url.path
            if path == '/queue':
                running = [[0, prompt] for prompt, data in self.jobs.items() if data['running']]
                return httpx.Response(200, json={'queue_running': running, 'queue_pending': []})
            if path == '/system_stats':
                return httpx.Response(200, json={'devices': [{'type': 'cuda'}]})
            if path == '/upload/image':
                return httpx.Response(200, json={'name': 'mock.png'})
            if path == '/prompt':
                self.posts += 1
                graph = json.loads(request.content)['prompt']
                prompt = str(uuid.uuid4())
                self.jobs[prompt] = {'condition': graph['condition']['inputs'], 'fault': self.fault,
                                     'running': self.fault == 'thermal'}
                if self.fault == 'ambiguous':
                    raise httpx.ReadError('Mock disconnect after prompt acceptance')
                return httpx.Response(200, json={'prompt_id': prompt})
            if path == '/interrupt':
                self.cancelled += 1
                prompt = json.loads(request.content)['prompt_id']
                self.jobs[prompt].update(fault='failed', running=False)
                return httpx.Response(200, json={})
            if path.startswith('/history/'):
                prompt = path.rsplit('/', 1)[-1]
                job = self.jobs[prompt]
                if job['fault'] == 'missing' or job['running']:
                    return httpx.Response(200, json={})
                condition = job['condition']
                size = [condition['width'], condition['height']]
                count = condition['length'] - int(job['fault'] == 'count')
                indices = list(range(count))
                if job['fault'] == 'order':
                    indices[:2] = reversed(indices[:2])
                failed = job['fault'] == 'failed'
                return httpx.Response(200, json={prompt: {
                    'status': {'status_str': 'error' if failed else 'success', 'completed': not failed,
                               'messages': [['execution_start', {'timestamp': 1000, 'prompt_id': prompt}],
                                            ['execution_interrupted' if failed else 'execution_success',
                                             {'timestamp': 1300, 'prompt_id': prompt}]]},
                    'outputs': {'save': {'images': [
                        {'type': 'output', 'filename': f'wan_{index + 1:05d}_.png',
                         'subfolder': f'{size[0]}x{size[1]}-{list(self.jobs).index(prompt)}-{job["fault"]}'}
                        for index in indices]}}}})
            if path == '/view':
                resolution, ordinal, fault = request.url.params['subfolder'].split('-')
                if fault == 'corrupt':
                    return httpx.Response(200, content=b'mock corrupt')
                output = BytesIO()
                Image.new('RGB', tuple(map(int, resolution.split('x'))), (66 + 40 * int(ordinal), 13, 240)).save(
                    output, format='PNG')
                return httpx.Response(200, content=output.getvalue())
            raise AssertionError(f'Unexpected mock HTTP path {path}')

    harness = Harness()

    def dispatch(client, *args, **kwargs):
        assert isinstance(client._transport, httpx.MockTransport), 'Live network is forbidden in this test'
        return _HTTP_SEND(client, *args, **kwargs)

    class MockComfy(ComfyVideo):
        def __init__(self, url):
            super().__init__(url, transport=httpx.MockTransport(harness.handle))

        def validate(self, workflow):
            return {'mock_schema_validation': True}

    monkeypatch.setattr(httpx.Client, 'send', dispatch)
    monkeypatch.setattr(native_video, 'ComfyVideo', MockComfy)
    monkeypatch.setattr(native_video, 'collect', harness.telemetry)
    monkeypatch.setattr(native_video, 'observe', lambda *a, **kw: None)
    components = native_video.components
    monkeypatch.setattr(native_video, 'components', lambda config, models=None: components(config))
    monkeypatch.setenv('COMFY_URL', 'http://127.0.0.1:18188')

    def make(**kwargs):
        original = execution(**kwargs)
        return LiveExecution(original.path, models=tmp_path), harness

    return make


def test_live_transport_two_overlaps_padding_and_final_assembly(live_execution):
    e, harness = live_execution()
    original = e.path.read_bytes()
    e.initialize()
    with pytest.raises(ValueError, match='approve-live'):
        e.advance('w000001')
    with pytest.raises(ValueError, match='no completed'):
        e.advance('w000002', approve_live=True)
    assert harness.posts == 0
    a = e.advance('w000001', approve_live=True)[0]
    assert a['status'] == 'completed', a
    b = e.advance('w000002', approve_live=True)[0]
    assert b['status'] == 'completed', b
    assert b['validation']['padding_excluded'] == 3
    assert harness.posts == 2
    choices = e.candidates()
    assert choices['w000001']['6']['sha256'] != choices['w000002']['6']['sha256']
    assert e.final_frames()[6]['native_job'] in (a['native_job'], b['native_job'])
    assert len(e.final_frames()) == 11
    publication = e.publish_selection()
    assert publication == e.publish_selection()
    assert json.loads(Path(publication['path']).read_text())['frames'][6]['native_prompt_id']
    assert e.assemble()['verification']['lossless_frames_verified'] == 11
    assert e.advance(resume=True, approve_live=True) == []
    e.assemble(preview=True)
    report = execution_report(e).read_text()
    assert 'Temporal residuals' in report and '<video controls' in report
    assert e.path.read_bytes() == original


@pytest.mark.parametrize('fault,status', [('preflight', 'blocked'), ('failed', 'failed'),
                         ('thermal', 'failed'), ('ambiguous', 'uncertain'), ('count', 'corrupt'),
                         ('order', 'corrupt'), ('corrupt', 'corrupt')])
def test_live_transport_failure_and_retry(live_execution, fault, status):
    e, harness = live_execution()
    e.initialize()
    harness.fault = fault
    first = e.advance('w000001', approve_live=True)[0]
    assert first['status'] == status, first
    assert harness.posts == (0 if fault == 'preflight' else 1)
    if fault == 'thermal':
        assert harness.cancelled == 1
    if status in ('blocked', 'failed'):
        harness.fault = None
        second = e.advance('w000001', retry=True, approve_live=True)[0]
        assert second['status'] == 'completed', second
        assert second['attempt_id'] != first['attempt_id']
        assert second['prompt_id'] != first['prompt_id']
    else:
        with pytest.raises(ValueError):
            e.advance('w000001', retry=True, approve_live=True)
        assert harness.posts == 1


def test_live_ack_and_missing_history_recovery(live_execution, monkeypatch):
    from app import native_video

    e, harness = live_execution()
    e.initialize()
    watch = native_video.watch

    def stop(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(native_video, 'watch', stop)
    with pytest.raises(KeyboardInterrupt):
        e.advance('w000001', approve_live=True)
    assert harness.posts == 1
    prompt, = harness.jobs
    harness.jobs[prompt]['fault'] = 'missing'
    assert e.advance(resume=True, approve_live=True)[0]['status'] == 'uncertain'
    harness.jobs[prompt]['fault'] = None
    monkeypatch.setattr(native_video, 'watch', watch)
    result = e.advance(resume=True, approve_live=True)[0]
    assert result['status'] == 'completed', result
    assert result['prompt_id'] == prompt
    assert harness.posts == 1
    assert e.advance(resume=True, approve_live=True) == []


@pytest.mark.parametrize('boundary,expected,posts', [
    ('before-native', 'blocked', 0), ('native-created', 'blocked', 0),
    ('intent', 'uncertain', 0), ('after-generation', 'completed', 1),
    ('after-validation', 'completed', 1),
])
def test_live_interruption_boundaries(live_execution, monkeypatch, boundary, expected, posts):
    from app import native_video
    from app.comfy_video import ComfyVideo

    e, harness = live_execution()
    e.initialize()

    def stop(*a, **kw):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if boundary == 'before-native':
            patch.setattr(e, 'prepare_carrier', stop)
        elif boundary == 'native-created':
            patch.setattr(native_video.native_restore, 'prepare', stop)
        elif boundary == 'intent':
            patch.setattr(ComfyVideo, 'submit', stop)
        elif boundary == 'after-generation':
            patch.setattr(ComfyVideo, 'download', stop)
        else:
            patch.setattr(e, 'import_native', stop)
        with pytest.raises(KeyboardInterrupt):
            e.advance('w000001', approve_live=True)
    assert harness.posts == posts
    result = e.advance(resume=True, approve_live=True)[0]
    assert result['status'] == expected, result
    assert harness.posts == posts
    if expected == 'uncertain':
        with pytest.raises(ValueError, match='unresolved'):
            e.advance('w000001', retry=True, approve_live=True)


def test_live_clean_window_and_native_output_tampering(live_execution):
    e, harness = live_execution(options=('--cut', '3', '--cut', '4'))
    e.initialize()
    assert e.advance('w000002', approve_live=True)[0]['status'] == 'skipped'
    assert harness.posts == 0
    completed = e.advance('w000001', approve_live=True)[0]
    assert completed['status'] == 'completed'
    (Path(completed['native_job']) / 'generated/001.png').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='Native source-resolution output hash'):
        e.advance('w000003', approve_live=True)
    assert harness.posts == 1


def test_live_staged_mismatch_blocks_before_submit(live_execution, monkeypatch):
    from app import native_video

    e, harness = live_execution()
    e.initialize()
    prepare = native_video.native_restore.prepare

    def mismatch(job, *args, **kwargs):
        result = prepare(job, *args, **kwargs)
        (job / 'conditioning-masks/000.png').write_bytes(b'corrupt')
        return result

    monkeypatch.setattr(native_video.native_restore, 'prepare', mismatch)
    status = e.advance('w000001', approve_live=True)[0]
    assert status['status'] == 'blocked'
    assert 'differ from the reviewed' in status['error']
    assert harness.posts == 0


def test_overlap_diagnostics_preserves_inputs_and_uses_portable_media(execution, tmp_path):
    import re
    from app.overlap_diagnostics import diagnose

    e = execution()
    e.initialize()
    e.advance(limit=2)
    selection = e.publish_selection()
    master = e.assemble()
    comparison = e.assemble(preview=True)
    original = {path: digest(path) for path in e.video.rglob('*')
                if path.is_file() and not path.name.endswith(('-wal', '-shm'))}
    truth = e.video.parent.parent / 'fixture' / 'truth'
    report = diagnose(e, tmp_path / 'diagnostics', selection['sha256'], truth)
    for link in re.findall(r'(?:href|src)="([^"]+)"', report.read_text()):
        assert not Path(link).is_absolute() and (report.parent / link).is_file()
    data = json.loads(report.with_name('diagnostics.json').read_text())
    assert len(data['frames']) == 11 and len(data['transitions']) == 10
    assert len(data['frames'][6]['candidates']) == 2
    assert data['frames'][6]['direct_overlap'][0]['mask']['rgb_mae'] > 0
    assert {path: digest(path) for path in original} == original
    assert digest(Path(master['output'])) == master['output_sha256']
    assert digest(Path(comparison['output'])) == comparison['output_sha256']
    with pytest.raises(ValueError, match='SHA-256'):
        diagnose(e, tmp_path / 'bad-diagnostics', '0'*64, truth)
    no_truth = diagnose(e, tmp_path / 'no-truth', selection['sha256'])
    assert not json.loads(no_truth.with_name('diagnostics.json').read_text())['truth_available']


def test_photometric_truth_has_no_effect_on_fitting(execution, tmp_path, monkeypatch):
    import numpy as np
    from app import photometric_benchmark
    from app.masks import validate_mask
    from PIL import Image

    e = execution()
    e.initialize()
    e.advance(limit=2)
    selection = e.publish_selection()
    immutable = {path: digest(path) for path in e.video.rglob('*.png')}
    truth = e.video.parent.parent / 'fixture' / 'truth'
    modified = tmp_path / 'other-truth'
    shutil.copytree(truth, modified)
    row = e.plan['frames'][6]
    path = modified / f'{row["frame_id"]}.png'
    pixels = np.array(Image.open(path))
    mask = np.asarray(validate_mask(e.video / row['mask_path'], (row['width'], row['height']))) > 0
    pixels[mask] = (10, 20, 30)
    Image.fromarray(pixels).save(path)
    reports = []
    for name, references in [('a', truth), ('b', modified)]:
        report = photometric_benchmark.benchmark(e, tmp_path / name, selection['sha256'], references)
        reports.append(json.loads(report.with_name('benchmark.json').read_text()))
        monkeypatch.setattr(photometric_benchmark, 'render_videos', lambda *args: {})
    a, b = reports
    assert a['summary']['V5']['decoded_frames_changed_vs_v0'] > 0
    assert a['variants']['V5']['frames']['6']['vs_raw']['mask']['rgb_mae'] > 0
    assert a['fits'] == b['fits']
    assert len(a['alternate_ownership_experiment']) == 2
    assert a['variants']['V0']['frames']['6']['vs_truth'] != b['variants']['V0']['frames']['6']['vs_truth']
    for key in photometric_benchmark.VARIANTS:
        assert [entry['png_sha256'] for entry in a['variants'][key]['frames'].values()] == [
            entry['png_sha256'] for entry in b['variants'][key]['frames'].values()]
    assert digest(Path(selection['path'])) == selection['sha256']
    assert {path: digest(path) for path in immutable} == immutable


def test_corrected_publication_replay_and_streams(execution, tmp_path, monkeypatch):
    from app import photometric_benchmark
    from app.long_video_correction import correct

    e = execution(audio=True, options=('--fps', '25'))
    e.initialize()
    e.advance(limit=2)
    selection = e.publish_selection()
    root = tmp_path / 'corrected'
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise KeyboardInterrupt
        patch.setattr(photometric_benchmark, 'render_videos', interrupt)
        with pytest.raises(KeyboardInterrupt):
            correct(e, root, selection['sha256'], 'adaptive')
    assert not list(root.rglob('correction.json'))
    baseline = correct(e, root, selection['sha256'])
    adaptive = correct(e, root, selection['sha256'], 'adaptive')
    assert baseline['correction_id'] != adaptive['correction_id']
    assert correct(e, root, selection['sha256'], 'adaptive') == adaptive
    data = json.loads(Path(adaptive['metrics']).read_text())
    master = data['videos']['V4']['master']
    assert master['lossless_frames_verified'] == 6
    assert master['max_timestamp_error_seconds'] == 0
    assert {track['type'] for track in master['tracks']} == {'audio', 'subtitle'}
    assert data['summary']['V4']['decoded_frames_changed_vs_v0'] > 0
    ledger = json.loads(Path(selection['path']).read_text())
    for index, row in enumerate(ledger['frames']):
        raw_frame = Path(baseline['receipt']).parent / 'V0' / f'{index:06d}.png'
        assert digest(raw_frame) == row['sha256']
        if row['owner'] == 'source-png':
            frame = Path(adaptive['receipt']).parent / 'V4' / f'{index:06d}.png'
            assert digest(frame) == row['sha256']
    assert digest(Path(selection['path'])) == selection['sha256']
    (Path(adaptive['receipt']).parent / 'V4' / '000001.png').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='artifact changed'):
        correct(e, root, selection['sha256'], 'adaptive')


@pytest.mark.parametrize('fault,expected', [
    ('preflight', 'blocked'), ('failed', 'failed'), ('uncertain', 'uncertain'), ('corrupt', 'corrupt'),
])
def test_batch_stops_at_first_failed_window(execution, fault, expected):
    from app.long_video_batch import execute_batch, propose, progress

    e = execution()
    e.initialize()
    proposal = propose(e, limit=2)
    with pytest.raises(ValueError, match=f'state {expected}'):
        execute_batch(e, None, 2, proposal['approval_token'], faults={'w000001': fault})
    receipt, = (e.root / 'batches').glob('*.json')
    state = progress(e, json.loads(receipt.read_text()))
    assert state['state'] == 'stopped'
    assert state['windows']['w000001']['state'] == expected
    assert e.attempts('w000002') == []
    with pytest.raises(ValueError, match='explicit recovery'):
        propose(e, limit=2)


def test_batch_approval_recovery_and_corrupt_completed_artifacts(execution):
    from app.long_video_batch import execute_batch, propose

    e = execution()
    e.initialize()
    offer = propose(e, limit=2)
    with pytest.raises(ValueError, match='approve'):
        execute_batch(e, None, 2, 'wrong')
    with pytest.raises(ValueError, match='queued'):
        execute_batch(e, None, 2, offer['approval_token'], faults={'w000001': 'interrupt'})
    queued = e.attempts('w000001')[0][1]['prompt_id']
    assert e.advance(resume=True)[0]['prompt_id'] == queued
    assert not e.advance(resume=True)
    assert len(e.attempts('w000001')) == 1
    with pytest.raises(ValueError, match='approve'):
        execute_batch(e, None, 2, offer['approval_token'])
    fresh = propose(e, limit=2)
    assert [win['id'] for win in fresh['windows']] == ['w000002']
    folder, state = e.attempts('w000001')[0]
    file = next((folder / 'outputs' / 'candidates').glob('*.png'))
    file.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='hash changed'):
        execute_batch(e, None, 2, fresh['approval_token'])
    assert e.attempts('w000002') == []


def test_batch_approval_binds_limit_and_detects_external_edits(execution):
    from app.long_video_batch import execute_batch, propose
    from app.native_video import write

    e = execution()
    e.initialize()
    offer = propose(e, limit=2)
    with pytest.raises(ValueError, match='approve'):
        execute_batch(e, None, 3, offer['approval_token'])
    approval = e.root / 'approval.json'
    data = json.loads(approval.read_text())
    write(approval, {**data, 'review': 'changed'})
    with pytest.raises(ValueError, match='approve'):
        execute_batch(e, None, 2, offer['approval_token'])

    def external_edit(progress):
        write(approval, {**data, 'review': 'changed during checkpoint'})

    current = propose(e, limit=2)
    with pytest.raises(ValueError, match='ledger changed before window submission'):
        execute_batch(e, None, 2, current['approval_token'], emit=external_edit)
    assert all(not e.attempts(name) for name in e.windows)


def test_live_batch_holds_transport_and_execution_locks(live_execution):
    from app.long_video_batch import execute_batch, propose

    e, harness = live_execution()
    e.initialize()
    offer = propose(e, limit=2)

    def against_active_batch(progress):
        with pytest.raises(ValueError, match='owns the CUDA transport'):
            e.advance('w000002', approve_live=True)
        with pytest.raises(ValueError, match='owns the execution lock'):
            with e.lock():
                pytest.fail('The execution lock was released between windows')

    receipt = execute_batch(e, None, 2, offer['approval_token'], approve_live=True, emit=against_active_batch)
    assert json.loads(receipt.read_text())['state'] == 'completed'
    assert harness.posts == 2


@pytest.mark.parametrize('after_completion', [False, True])
def test_batch_checkpoint_interruption_never_submits_next_window(execution, monkeypatch, after_completion):
    from app import long_video_batch as batch

    e = execution()
    e.initialize()
    proposal = batch.propose(e, limit=2)
    replace = Path.replace

    def interrupt(path, destination):
        if destination.parent.name == 'batches':
            record = json.loads(path.read_text())
            if record['state'] == 'running' and bool(record['completed_attempts']) == after_completion:
                if after_completion:
                    assert json.loads(destination.read_text())['completed_attempts'] == {}
                else:
                    assert not destination.exists()
                raise KeyboardInterrupt
        return replace(path, destination)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, 'replace', interrupt)
        with pytest.raises(KeyboardInterrupt):
            batch.execute_batch(e, None, 2, proposal['approval_token'])
    receipt, = (e.root / 'batches').glob('*.json')
    assert json.loads(receipt.read_text())['state'] == 'interrupted'
    assert len(e.attempts('w000001')) == int(after_completion)
    assert e.attempts('w000002') == []
    with pytest.raises(ValueError, match='approve'):
        batch.execute_batch(e, None, 2, proposal['approval_token'])
