from pathlib import Path
import runpy
import sys
from types import ModuleType

import pytest


@pytest.fixture
def launcher(monkeypatch):
    for name in ('psutil', 'torch'):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    path = Path(__file__).resolve().parents[1] / 'docker/comfyui-wan-cuda/launch.py'
    return runpy.run_path(str(path))


@pytest.mark.parametrize('output, expected', [
    ('917, 8192, 4, 55.90\n', (917 * 2**20, 8192 * 2**20, 4, 55.9)),
    ('917,8192,4,56', (917 * 2**20, 8192 * 2**20, 4, 56)),
    ('917.25,8192.5,4.75,56.50', (961806336, 8590458880, 4.75, 56.5)),
])
def test_parse_nvidia_csv(launcher, output, expected):
    data = launcher['parse_gpu_sample'](output)
    keys = ('gpu_used_bytes', 'gpu_total_bytes', 'gpu_utilization_percent', 'temperature_c')
    assert tuple(data[key] for key in keys) == expected
    assert all(type(data[key]) is int for key in keys[:2])


@pytest.mark.parametrize('output', [
    '', '917,8192,4', '917,8192,,56', '917,8192,4,56,7', '917,8192,4,56\n917,8192,4,56',
    '917 MiB,8192,4,56', '917,8192,4,[Not Supported]', '917,8192,4,N/A',
    '917,8192,4,NaN', '917,8192,4,inf', '-1,8192,4,56', '1,0,4,56',
    '8193,8192,4,56', '1,8192,100.1,56', '1,8192,4,150.1',
])
def test_invalid_gpu_sample_fails_closed(launcher, output):
    with pytest.raises(ValueError):
        launcher['parse_gpu_sample'](output)


def test_invalid_nvidia_row_returns_unavailable(launcher, monkeypatch):
    import subprocess

    monkeypatch.setattr(subprocess, 'check_output', lambda *args, **kwargs: '')
    handler = launcher['Telemetry'].__new__(launcher['Telemetry'])
    handler.path = '/resources'
    failures = []
    handler.send_error = lambda *args: failures.append(args)
    handler.do_GET()
    assert failures[0][0] == 503
