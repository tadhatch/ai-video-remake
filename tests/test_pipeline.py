import json
import shutil
import subprocess
from dataclasses import replace

import httpx
import pytest
import yaml

from app import jobs
from app.comfy import ComfyClient
from app.config import load_settings, render_workflow


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv('AI_PROFILE', 'mac-dev')
    monkeypatch.setenv('AI_PROJECTS_DIR', str(tmp_path / 'projects'))
    return load_settings()


def make_project(settings, tmp_path):
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'original')
    jobs.create_project(settings, 'demo', source)
    frame = tmp_path / 'frame.png'
    frame.write_bytes(b'input')
    return source, frame


def test_defaults_and_bindings(settings):
    assert settings.profile_name == 'mac-dev'
    graph = render_workflow(settings, {'strength': 0.4, 'seed': 42, 'prompt': 'paint'})
    assert graph['7']['inputs']['denoise'] == 0.4
    assert graph['7']['inputs']['seed'] == 42
    assert graph['4']['inputs']['text'] == 'paint'
    with pytest.raises(ValueError, match='binding'):
        render_workflow(settings, {'unsupported': 1})


def test_project_safety(settings, tmp_path):
    source, _ = make_project(settings, tmp_path)
    assert source.read_bytes() == b'original'
    with pytest.raises(ValueError):
        jobs.create_project(settings, '../escape', source)
    with pytest.raises(FileExistsError):
        jobs.create_project(settings, 'demo', source)


def test_generation_http_and_sidecar(settings, tmp_path, monkeypatch):
    source, frame = make_project(settings, tmp_path)
    submitted = []

    def handler(request):
        if request.url.path == '/upload/image':
            assert b'input' in request.content
            return httpx.Response(200, json={'name': 'uploaded.png', 'subfolder': 'private'})
        if request.url.path == '/prompt':
            submitted.append(json.loads(request.content)['prompt'])
            return httpx.Response(200, json={'prompt_id': 'abc'})
        if request.url.path == '/history/abc':
            return httpx.Response(200, json={'abc': {'status': {'completed': True}, 'outputs': {
                '9': {'images': [{'filename': '../../result.png', 'subfolder': '', 'type': 'output'}]}}}})
        if request.url.path == '/view':
            assert request.url.params['filename'] == '../../result.png'
            return httpx.Response(200, content=b'generated-image')
        raise AssertionError(request.url)

    monkeypatch.setattr(jobs, 'ComfyClient', lambda url: ComfyClient(url, transport=httpx.MockTransport(handler)))
    path = jobs.generate(settings, 'demo', frame, 'a watercolor', seed=42, strength=0.3)
    assert (path / 'image-000.png').read_bytes() == b'generated-image'
    metadata = yaml.safe_load((path / 'image-000.yaml').read_text())
    assert metadata['status'] == 'completed'
    assert metadata['parameters']['seed'] == 42
    assert metadata['parameters']['strength'] == 0.3
    assert metadata['prompt_id'] == 'abc'
    assert submitted[0]['2']['inputs']['image'] == 'private/uploaded.png'
    assert source.read_bytes() == b'original'


@pytest.mark.parametrize('status', [
    {'status_str': 'error', 'completed': False},
    {'completed': False, 'messages': [['execution_interrupted', {}]]},
])
def test_backend_failure(status):
    with ComfyClient('http://test', transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={'abc': {'status': status}})
    )) as client:
        with pytest.raises(RuntimeError, match='execution failed'):
            client.wait('abc')


def test_timeout():
    with ComfyClient('http://test', transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={})
    )) as client:
        with pytest.raises(TimeoutError, match='still be queued/running'):
            client.wait('abc', timeout=0.002, interval=0.001)


def test_failure_record(settings, tmp_path, monkeypatch):
    _, frame = make_project(settings, tmp_path)
    monkeypatch.setattr(jobs, 'ComfyClient', lambda url: ComfyClient(url, transport=httpx.MockTransport(
        lambda request: httpx.Response(400, json={'error': 'invalid input'})
    )))
    with pytest.raises(RuntimeError, match='HTTP 400'):
        jobs.generate(settings, 'demo', frame, 'test', seed=0)
    record = next((settings.projects / 'demo/generations').glob('*/job.yaml'))
    metadata = yaml.safe_load(record.read_text())
    assert metadata['status'] == 'failed'
    assert metadata['parameters']['seed'] == 0


@pytest.mark.parametrize('overrides', [{'strength': 1.1}, {'strength': float('nan')},
                                     {'steps': 0}, {'width': 513}, {'seed': -1}])
def test_invalid_parameters(settings, tmp_path, overrides):
    _, frame = make_project(settings, tmp_path)
    with pytest.raises(ValueError):
        jobs.generate(settings, 'demo', frame, 'test', **overrides)
    assert not list((settings.projects / 'demo/generations').iterdir())


def test_wan_deferred(settings):
    with pytest.raises(ValueError, match='deferred'):
        jobs.generate(replace(settings, model={'enabled': False}, model_name='wan-video'),
                      'unused', 'unused', 'test')


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg is not installed')
def test_real_ffmpeg(settings, tmp_path):
    source = tmp_path / 'source with spaces.mp4'
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i',
                    'color=c=red:s=64x64:d=1', '-c:v', 'mpeg4', str(source)], check=True)
    original = source.read_bytes()
    jobs.create_project(settings, 'demo', source)
    frame = jobs.extract_frame(settings, 'demo', 0.2)
    assert frame.read_bytes().startswith(b'\x89PNG')
    assert yaml.safe_load(frame.with_suffix('.yaml').read_text())['time_seconds'] == 0.2
    assert source.read_bytes() == original
    with pytest.raises(RuntimeError, match='extraction failed'):
        jobs.extract_frame(settings, 'demo', 100)
