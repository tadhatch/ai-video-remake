import json
import runpy
import shutil
import sqlite3
import subprocess
from io import BytesIO
from pathlib import Path

import httpx
import pytest
import yaml
from PIL import Image

from app import inpaint
from app.cli import main
from app.comfy import ComfyClient
from app.jobs import write_yaml
from app.video_manifest import DDL, Manifest, SCHEMA
from app.video_media import digest

FIXTURES = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/video-acceptance.py'))
pytestmark = pytest.mark.skipif(not (shutil.which('ffmpeg') and shutil.which('ffprobe')), reason='FFmpeg required')


@pytest.fixture
def scene(tmp_path, monkeypatch, capsys):
    projects = tmp_path / 'projects'
    project = projects / 'pvrs'
    project.mkdir(parents=True)
    monkeypatch.setenv('AI_PROJECTS_DIR', str(projects))
    monkeypatch.setenv('COMFY_URL', 'http://127.0.0.1:8188')
    source, masks = FIXTURES['fixture'](tmp_path / 'fixture')
    write_yaml(project / 'project.yaml', {'source': str(source)})

    def cli(*args, status=0, raw=False):
        assert main([str(arg) for arg in args]) == status
        captured = capsys.readouterr()
        return captured.out.strip() if raw else (json.loads(captured.out) if captured.out else captured.err)

    db = Path(cli('video-init', 'pvrs', 'fixture', raw=True)).parent
    return cli, project, source, masks, db


def mock_success(settings, parameters, inputs, job, metadata, request, timeout):
    request.update(prompt_id=f'{job.name}-{request["region"]}',
                   history={'status': {'messages': [['execution_start', {'timestamp': 1000}],
                                                   ['execution_success', {'timestamp': 1400}]]}})
    stream = BytesIO()
    Image.new('RGB', (parameters['width'], parameters['height']), 'navy').save(stream, format='PNG')
    return stream.getvalue()


def analyze(scene, *selection):
    cli, _, _, masks, _ = scene
    return cli('video-analyze', 'pvrs', 'fixture', '--masks', masks, *selection)


def launch(cli, *args):
    return cli('video-repair', 'pvrs', 'fixture', '--prompt', 'repair scratch', '--width', 128,
               '--height', 128, '--regional-min-edge', 64, '--strategy', 'regional', *args)


def test_eligibility_integrity_resume_and_stale_settings(scene, monkeypatch):
    cli, project, source, masks, db = scene
    original = digest(source)
    Image.new('L', (160, 96), 33).save(masks / 'frame-000000004.png')
    analyze(scene, '--frames', 0, 5)
    calls = []

    def infer(*args):
        calls.append(args[0].model_name)
        return mock_success(*args)

    monkeypatch.setattr(inpaint, 'infer_image', infer)
    # The existing still-image provider interface cannot be consulted again for an approved video snapshot.
    monkeypatch.setattr(inpaint, 'analyze_source', lambda *a, **kw: pytest.fail('Mask provider rerun'))
    plan = launch(cli, '--dry-run')
    assert plan['states'] == {'skipped': 3, 'ready': 1, 'blocked': 1, 'pending': 1}
    assert plan['eligible_frames'] == 1 and not calls
    done = launch(cli, '--times', '0.04', '0.12', '--limit', 1)
    assert done['actual_inference_requests'] == 1 and done['completed_repairs'] == 1
    assert calls == ['sdxl-photo-inpaint']
    result = cli('video-validate-outputs', 'pvrs', 'fixture')
    assert result == {'verified_repaired': 1, 'verified_skipped': 3, 'invalid': []}
    assert cli('video-repair-resume', 'pvrs', 'fixture')['actual_inference_requests'] == 0
    assert launch(cli, '--steps', 5, '--dry-run')['states']['stale'] == 1
    assert launch(cli, '--steps', 5)['actual_inference_requests'] == 0
    with Manifest.open(db) as manifest:
        rows = list(manifest.rows())
        assert rows[0]['output_path'] == 'videos/fixture/frames/frame-000000000.png'
        assert rows[0]['inference_jobs'] == '[]'
        assert rows[1]['output_sha256'] == digest(project / rows[1]['output_path'])
        receipt = json.loads(manifest.db.execute('SELECT settings FROM repair_attempts').fetchone()[0])
        assert receipt['parameters']['seed'] == 0 and receipt['parameters']['prompt'] == 'repair scratch'
        assert [row['pts'] for row in rows] == FIXTURES['VFR_TIMESTAMPS']
    assert digest(source) == original
    html = (db / 'report.html').read_text()
    assert 'Consecutive frames' in html and 'After · 2× crop' in html and 'zero inference requests' in html
    replacement = cli('video-repair-retry', 'pvrs', 'fixture', '--frame', 1, '--replace-stale', '--steps', 5)
    assert replacement['actual_inference_requests'] == 1
    with Manifest.open(db) as manifest:
        assert manifest.db.execute('SELECT count(DISTINCT repair_key) FROM repair_attempts').fetchone()[0] == 2


def test_failed_retry_missing_output_changed_mask_and_unexpected_termination(scene, monkeypatch):
    cli, project, source, masks, db = scene
    analyze(scene)
    attempts = []

    def fail(*args):
        attempts.append('failure')
        raise RuntimeError('confirmed backend failure')

    with monkeypatch.context() as patch:
        patch.setattr(inpaint, 'infer_image', fail)
        failed = launch(cli, '--frame', 1)
        assert failed['failed_repairs'] == 1 and failed['uncertain_repairs'] == 0
        assert cli('video-repair-resume', 'pvrs', 'fixture')['attempted'] == 0
    monkeypatch.setattr(inpaint, 'infer_image', mock_success)
    retry = cli('video-repair-retry', 'pvrs', 'fixture', '--all')
    assert retry['completed_repairs'] == 1 and retry['states']['ready'] == 1
    with Manifest.open(db) as manifest:
        row = next(manifest.rows({'kind': 'frame', 'start': 1}))
        output = project / row['output_path']
        # Simulate a process death after the still job published, before the frame transaction.
        manifest.update(1, repair_status='running', output_path=None, output_sha256=None, repair_key=None)
    adopted = cli('video-repair-resume', 'pvrs', 'fixture', '--frame', 1)
    assert adopted['recovered_repairs'] == 1 and adopted['actual_inference_requests'] == 0
    with Image.open(output) as image:
        tampered = image.copy()
        tampered.putpixel((0, 0), (255, 0, 0))
    tampered.save(output)
    assert cli('video-validate-outputs', 'pvrs', 'fixture')['invalid'][0]['frame_index'] == 1
    assert cli('video-repair-retry', 'pvrs', 'fixture', '--frame', 1)['actual_inference_requests'] == 1
    assert output.exists()  # Attempt history remains on disk.
    changed = Image.new('L', (160, 96))
    changed.putpixel((20, 22), 255)
    changed.save(masks / 'frame-000000001.png')
    analyze(scene, '--frame', 1)
    with Manifest.open(db) as manifest:
        changed_row = next(manifest.rows({'kind': 'frame', 'start': 1}))
        assert changed_row['repair_status'] == 'ready' and changed_row['output_path'] is None
        assert len(json.loads(changed_row['inference_jobs'])) == 3
        assert manifest.db.execute('SELECT count(DISTINCT mask_sha256) FROM repair_attempts').fetchone()[0] == 1
    assert launch(cli, '--frame', 1)['completed_repairs'] == 1
    with Manifest.open(db) as manifest:
        assert manifest.db.execute('SELECT count(DISTINCT mask_sha256) FROM repair_attempts').fetchone()[0] == 2
        latest = next(manifest.rows({'kind': 'frame', 'start': 1}))
    (project / latest['output_path']).unlink()
    assert cli('video-validate-outputs', 'pvrs', 'fixture')['invalid'][0]['frame_index'] == 1
    assert cli('video-repair-retry', 'pvrs', 'fixture', '--frame', 1)['completed_repairs'] == 1


def test_interruption_recovers_same_prompt_without_new_submission(scene, monkeypatch):
    cli, _, _, _, db = scene
    analyze(scene)

    def interrupted(settings, params, inputs, job, metadata, request, timeout):
        request.update(status='processing', prompt_id='known-prompt')
        inpaint.track_job(job, metadata, 'processing')
        raise KeyboardInterrupt

    monkeypatch.setattr(inpaint, 'infer_image', interrupted)
    error = cli('video-repair', 'pvrs', 'fixture', '--frame', 1, '--prompt', 'repair', '--width', 128,
                '--height', 128, status=130)
    assert 'Interrupted' in error
    with Manifest.open(db) as manifest:
        assert next(manifest.rows({'kind': 'frame', 'start': 1}))['repair_status'] == 'uncertain'

    class RecoveryClient:
        history_ready = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def completed(self, prompt_id):
            assert prompt_id == 'known-prompt'
            if self.history_ready:
                return {'outputs': {'9': {'images': [{'type': 'output'}]}},
                        'status': {'messages': [['execution_start', {'timestamp': 1000}],
                                                ['execution_success', {'timestamp': 2000}]]}}
            return None

        def download(self, descriptor):
            stream = BytesIO()
            Image.new('RGB', (128, 128), 'navy').save(stream, format='PNG')
            return stream.getvalue()

    client = RecoveryClient()
    monkeypatch.setattr(inpaint, 'local_client', lambda settings: client)
    monkeypatch.setattr(inpaint, 'infer_image', lambda *a: pytest.fail('Prompt must not be repeated'))
    assert cli('video-repair-resume', 'pvrs', 'fixture')['states']['uncertain'] == 1
    client.history_ready = True
    recovered = cli('video-repair-resume', 'pvrs', 'fixture')
    assert recovered['recovered_repairs'] == 1 and recovered['actual_inference_requests'] == 0
    with Manifest.open(db) as manifest:
        attempts = manifest.db.execute('SELECT state, requests, job_path FROM repair_attempts').fetchall()
        assert len(attempts) == 1 and tuple(attempts[0])[:2] == ('completed', 1)
        receipt = yaml.safe_load((db.parent.parent / attempts[0]['job_path'] / 'job.yaml').read_text())
        assert receipt['recovered_from_backend_history'] and receipt['backend_execution_seconds'] == 1


def test_missing_submission_acknowledgement_is_not_automatically_retried(scene, monkeypatch):
    cli, _, _, _, _ = scene
    analyze(scene)
    submissions = []

    def backend(request):
        if request.url.path == '/upload/image':
            return httpx.Response(200, json={'name': 'uploaded.png'})
        if request.url.path == '/prompt':
            submissions.append(request.content)
            return httpx.Response(200, json={})
        raise AssertionError(request.url)

    monkeypatch.setattr(inpaint, 'local_client', lambda _: ComfyClient(
        'http://127.0.0.1:8188', transport=httpx.MockTransport(backend)))
    first = launch(cli, '--frame', 1)
    assert first['uncertain_repairs'] == 1 and first['actual_inference_requests'] == 0
    assert cli('video-repair-resume', 'pvrs', 'fixture')['states']['uncertain'] == 1
    assert len(submissions) == 1


def test_16_bit_repair_rejected_without_inference(scene, tmp_path, monkeypatch):
    cli, _, _, _, _ = scene
    still = tmp_path / 'pixel.png'
    Image.new('RGB', (64, 48), 'brown').save(still)
    source = tmp_path / 'depth.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(still), '-c:v', 'ffv1', '-threads:v', '1',
                    '-pix_fmt', 'gbrp10le', str(source)], check=True)
    cli('video-init', 'pvrs', 'depth', '--source', source, raw=True)
    masks = tmp_path / 'deep-masks'
    masks.mkdir()
    Image.new('L', (64, 48), 255).save(masks / 'frame-000000000.png')
    cli('video-analyze', 'pvrs', 'depth', '--masks', masks)
    monkeypatch.setattr(inpaint, 'infer_image', lambda *a: pytest.fail('16-bit repair must not be submitted'))
    result = cli('video-repair', 'pvrs', 'depth', '--prompt', 'repair')
    assert result['states'] == {'unsupported': 1}
    assert result['actual_inference_requests'] == 0


def test_manifest_migration_preserves_skip_path(tmp_path):
    directory = tmp_path / 'legacy'
    directory.mkdir()
    with sqlite3.connect(directory / 'manifest.sqlite3') as db:
        db.executescript(DDL)
        db.execute('PRAGMA user_version=1')
        db.execute("""INSERT INTO frames(frame_index,frame_id,pts,pts_origin,width,height,frame_path,
                   frame_sha256,repair_status) VALUES (0,'frame-000000000',10,'pts',8,8,?,?,?)""",
                   ('frames/frame-000000000.png', 'original-hash', 'skipped'))
    with Manifest.open(directory) as manifest:
        assert manifest.db.execute('PRAGMA user_version').fetchone()[0] == SCHEMA
        row = next(manifest.rows())
        assert row['pts'] == 10 and row['output_sha256'] == 'original-hash'
        assert row['output_path'] == 'videos/legacy/frames/frame-000000000.png'
