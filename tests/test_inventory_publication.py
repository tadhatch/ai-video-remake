from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from app import video_manifest
from app.video_media import source_identity


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    def probe(path):
        identity, stamp = source_identity(path)
        return {**identity, 'source': str(path), 'video': {'time_base': '1/12'}}, stamp

    def frames(*_):
        yield 0, 0, 'pts', 1, (32, 16)
        yield 1, 1, 'pts', 1, (32, 16)

    def forbidden(*_):
        pytest.fail('Inventory publication attempted a hardlink')

    monkeypatch.setattr(video_manifest, 'probe_video', probe)
    monkeypatch.setattr(video_manifest, 'frame_inventory', frames)
    monkeypatch.setattr('os.link', forbidden)
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'fixture source')
    return tmp_path / 'inventory', source


def test_atomic_inventory_publication_and_interrupted_recovery(inventory, monkeypatch):
    directory, source = inventory
    final = directory / 'manifest.sqlite3'
    rename = Path.rename

    def interrupted(path, destination):
        assert destination == final and not final.exists()
        with pytest.raises(ValueError, match='does not exist'):
            with video_manifest.Manifest.open(directory, readonly=True):
                pytest.fail('Incomplete inventory was visible')
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'rename', interrupted)
        with pytest.raises(KeyboardInterrupt):
            video_manifest.create_manifest(directory, source)
    assert not final.exists()
    assert not list(directory.glob('.inventory-*'))

    def observe(path, destination):
        assert not final.exists()
        result = rename(path, destination)
        with video_manifest.Manifest.open(directory, readonly=True) as manifest:
            assert len(list(manifest.rows())) == 2
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'rename', observe)
        assert video_manifest.create_manifest(directory, source) == final
    assert final.stat().st_nlink == 1
    assert video_manifest.create_manifest(directory, source) == final


def test_concurrent_inventory_publishers_preserve_the_winner(inventory, monkeypatch):
    directory, first = inventory
    second = first.with_name('other.mp4')
    second.write_bytes(b'other source')
    barrier = Barrier(2, timeout=5)
    original = video_manifest.frame_inventory

    def concurrent(*args):
        yield from original(*args)
        barrier.wait()

    monkeypatch.setattr(video_manifest, 'frame_inventory', concurrent)

    def publish(source):
        try:
            return video_manifest.create_manifest(directory, source)
        except (RuntimeError, ValueError) as error:
            return error

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(publish, (first, second)))
    assert sum(isinstance(item, Path) for item in results) == 1
    final = directory / 'manifest.sqlite3'
    snapshot = final.read_bytes()
    with video_manifest.Manifest.open(directory, readonly=True) as manifest:
        winner = Path(manifest.metadata['source'])
        assert len(list(manifest.rows())) == 2
    loser = second if winner == first else first
    with pytest.raises(ValueError, match='different source path'):
        video_manifest.create_manifest(directory, loser)
    assert video_manifest.create_manifest(directory, winner) == final
    assert final.read_bytes() == snapshot
