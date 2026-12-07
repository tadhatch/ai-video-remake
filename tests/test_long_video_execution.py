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
