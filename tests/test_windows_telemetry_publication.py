import json
from pathlib import Path
import re
import subprocess
import sys


HELPER = Path(__file__).resolve().parents[1] / 'docker/comfyui-wan-cuda/windows-memory.ps1'


def publisher():
    text = HELPER.read_text()
    return re.search(r"^\$publish = '([^']+)'$", text, re.MULTILINE)[1]


def test_consecutive_publications_replace_complete_samples(tmp_path):
    final = tmp_path / 'windows-memory.json'
    partial = tmp_path / 'windows-memory.unique.tmp'
    for tick in range(3):
        sample = dict(epoch=tick, available_bytes=4096, pagefile_used_bytes=0, disk_free_bytes=8192)
        partial.write_text(json.dumps(sample))
        inode = partial.stat().st_ino
        if tick:
            assert json.loads(final.read_text())['epoch'] == tick - 1
        subprocess.run([sys.executable, '-c', publisher(), partial, final], check=True)
        assert not partial.exists()
        assert final.stat().st_ino == inode
        assert final.stat().st_nlink == 1
        assert json.loads(final.read_text()) == sample

    failed = subprocess.run([sys.executable, '-c', publisher(), partial, final], capture_output=True)
    assert failed.returncode != 0
    assert json.loads(final.read_text())['epoch'] == 2


def test_unc_parser_selects_distribution_and_preserves_path_spaces():
    match = re.search(r"\$Output -notmatch '([^']+)'", HELPER.read_text())
    pattern = match[1].replace('(?<', '(?P<')
    for host in ('wsl.localhost', 'wsl$'):
        path = rf'\\{host}\Ubuntu-24.04\home\test user\windows-memory.json'
        parsed = re.fullmatch(pattern, path)
        assert parsed['Distro'] == 'Ubuntu-24.04'
        assert parsed['Path'] == r'home\test user\windows-memory.json'
    assert re.fullmatch(pattern, r'C:\windows-memory.json') is None
