import httpx
import pytest
import yaml

from app.comfy import ComfyClient
from app.cuda_video import limit_reason, loopback

LIMITS = dict(min_available_bytes=100, max_paging_growth_bytes=100,
              min_free_bytes=100, max_temperature_c=83)


def telemetry():
    return {'epoch': 100, 'gpu_used_bytes': 640, 'gpu_total_bytes': 800,
            'gpu_utilization_percent': 94, 'temperature_c': 70, 'allocated_bytes': 640,
            'reserved_bytes': 700, 'peak_allocated_bytes': 650, 'peak_reserved_bytes': 700,
            'container_memory_bytes': 400, 'container_limit_bytes': 600,
            'wsl_available_bytes': 400, 'wsl_swap_bytes': 210, 'disk_free_bytes': 500,
            'host': {'epoch': 100, 'available_bytes': 550, 'pagefile_used_bytes': 30, 'disk_free_bytes': 800}}


def test_profile_and_private_endpoint():
    with open('config/profiles.yaml') as config:
        profiles = yaml.safe_load(config)['profiles']
    assert profiles['pc-video']['device'] == 'cuda'
    assert loopback(profiles['pc-video']['comfy_url']) == 'http://127.0.0.1:18188'
    assert profiles['mac-dev']['device'] == 'mps'
    assert profiles['mac-dev']['model_profile'] == 'sdxl-dev'
    for url in ('https://example.com', 'http://192.168.1.9:8188', 'http://user@localhost',
                'http://localhost/path'):
        with pytest.raises(ValueError):
            loopback(url)


def test_remote_resource_gates():
    initial = telemetry()
    assert limit_reason(initial, initial, LIMITS, now=100) is None
    for key, value, reason in [('wsl_swap_bytes', 310, 'paging'), ('temperature_c', 83, 'temperature'),
                               ('disk_free_bytes', 99, 'disk'), ('container_memory_bytes', 570, 'container'),
                               ('wsl_available_bytes', 99, 'headroom')]:
        assert reason in limit_reason({**initial, key: value}, initial, LIMITS, now=100)
    host = {**initial['host'], 'pagefile_used_bytes': 130}
    assert 'paging' in limit_reason({**initial, 'host': host}, initial, LIMITS, now=100)
    assert 'stale' in limit_reason(initial, initial, LIMITS, now=116)
    assert 'missing' in limit_reason({}, initial, LIMITS, now=100)


def test_tunnel_staging_and_retrieval(tmp_path):
    data = b'fixture bytes'
    sample = tmp_path/'fixture.png'
    sample.write_bytes(data)

    def backend(request):
        assert request.url.port == 18188
        if request.url.path == '/upload/image':
            assert data in request.read()
            return httpx.Response(200, json={'name': 'saved.png', 'subfolder': 'staging'})
        assert dict(request.url.params) == {'filename': 'saved.png', 'subfolder': 'staging', 'type': 'input'}
        return httpx.Response(200, content=data)

    with ComfyClient('http://127.0.0.1:18188', transport=httpx.MockTransport(backend)) as client:
        assert client.upload(sample) == 'staging/saved.png'
        assert client.download({'filename': 'saved.png', 'subfolder': 'staging', 'type': 'input'}) == data


@pytest.mark.parametrize('profile,device,port', [('pc-video', 'cuda', 18188), ('mac-dev', 'mps', 8188)])
def test_cli_selects_only_the_chosen_local_profile(monkeypatch, tmp_path, profile, device, port):
    from app.cli import main

    monkeypatch.delenv('COMFY_URL', raising=False)
    monkeypatch.setenv('AI_PROJECTS_DIR', str(tmp_path))
    monkeypatch.setattr('app.cli.configuration_directory', lambda _: __import__('pathlib').Path('config'))
    used = []

    def invoke(args, config, project, endpoint, accelerator):
        used.append((project, endpoint, accelerator))
        return project

    monkeypatch.setattr('app.native_video.run', invoke)
    assert main(['--profile', profile, 'video-native', 'pvrs', 'smoke',
                 '--models', 'models', '--source', 'source.mp4',
                 '--comfy-revision', 'fixture', '--prompt', 'watercolor']) == 0
    assert used == [(tmp_path/'pvrs', f'http://127.0.0.1:{port}', device)]


def test_capability_gate_rejects_unsupported_operations():
    from app.inference import Capabilities

    Capabilities(video_to_video=True).require('video_to_video')
    with pytest.raises(ValueError, match='mask_conditioning'):
        Capabilities(video_to_video=True).require('video_to_video', 'mask_conditioning')


def test_fractional_gpu_values_preserve_temperature_guard():
    initial = telemetry()
    reading = {**initial, 'gpu_utilization_percent': 4.5, 'temperature_c': 82.99}
    assert limit_reason(reading, initial, LIMITS, now=100) is None
    assert 'temperature' in limit_reason({**reading, 'temperature_c': 83.01}, initial, LIMITS, now=100)
    assert limit_reason({**reading, 'temperature_c': float('nan')}, initial, LIMITS, now=100)


@pytest.mark.parametrize('value', ['nan', 'inf', '-inf', 'off', '82.9', '85.01', True])
def test_invalid_thermal_overrides(value):
    from app.cuda_video import thermal_threshold

    with pytest.raises(ValueError, match='between 83 and 85'):
        thermal_threshold(value)


def test_thermal_override_only_changes_temperature_guard():
    from app.cuda_video import thermal_threshold

    initial = telemetry()
    warm = {**initial, 'temperature_c': 84.5}
    assert thermal_threshold() == 83
    assert 'temperature' in limit_reason(warm, initial, LIMITS, now=100)
    raised = {**LIMITS, 'max_temperature_c': thermal_threshold('85')}
    assert limit_reason(warm, initial, raised, now=100) is None
    assert 'temperature' in limit_reason({**warm, 'temperature_c': 85}, initial, raised, now=100)
    for key, value, reason in [('disk_free_bytes', 99, 'disk'), ('wsl_swap_bytes', 310, 'paging'),
                               ('container_memory_bytes', 570, 'container'), ('wsl_available_bytes', 99, 'headroom')]:
        assert reason in limit_reason({**warm, key: value}, initial, raised, now=100)
    assert 'stale' in limit_reason(warm, initial, raised, now=116)
    assert 'missing' in limit_reason({}, initial, raised, now=100)
