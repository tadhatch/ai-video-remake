from dataclasses import replace

from PIL import Image

from app.mask_cache import MaskCache
from app.masks import ConfiguredProvider, ManualMaskProvider, MaskSource


class CountingProvider(ManualMaskProvider):
    calls = 0

    def acquire(self, source, mask_path):
        self.calls += 1
        return super().acquire(source, mask_path)


def test_mask_cache_lifecycle(tmp_path):
    cache = MaskCache(tmp_path)
    mask_path = tmp_path / 'mask.png'
    Image.new('L', (8, 8)).save(mask_path)
    frame = MaskSource(tmp_path / 'frame.png', 'hash-one', (8, 8))
    provider = CountingProvider()
    configured = ConfiguredProvider(provider, {'type': 'manual', 'options': {'b': 1, 'a': 1}})

    def acquire(mode='use'):
        return cache.acquire(configured, frame, mask_path, mode)

    result, mask, details = acquire()
    assert result.status == 'empty' and not mask.getbbox()
    assert details['status'] == 'miss'
    cache = MaskCache(tmp_path)  # Fresh instance reads persisted state.
    assert acquire()[2]['status'] == 'hit'
    configured = replace(configured, configuration={'options': {'a': 1, 'b': 1}, 'type': 'manual'})
    assert acquire()[2]['status'] == 'hit'
    assert provider.calls == 1
    assert acquire('bypass')[2]['status'] == 'bypass'
    assert acquire('refresh')[2]['status'] == 'refresh'
    assert provider.calls == 3

    file = cache.path / f'{details["key"]}.png'
    file.write_bytes(b'broken')
    assert acquire()[2]['status'] == 'miss'
    file.unlink()
    assert acquire()[2]['status'] == 'miss'

    frame = replace(frame, identifier='hash-two')
    assert acquire()[2]['status'] == 'miss'
    Image.new('L', (8, 8), 255).save(mask_path)
    assert acquire()[0].status == 'valid'
    configured = replace(configured, configuration={'type': 'manual', 'options': {'a': 2}})
    assert acquire()[2]['status'] == 'miss'
    provider.version = '2'
    assert acquire()[2]['status'] == 'miss'
    assert cache.manage()['entries'] == 5
    assert cache.manage(clear=True)['removed'] == 5
    assert cache.manage()['entries'] == 0


def test_provider_failure_is_retried(tmp_path):
    class FailingProvider(CountingProvider):
        def acquire(self, source, mask_path):
            self.calls += 1
            raise RuntimeError('transient')

    provider = FailingProvider()
    path = tmp_path / 'mask.png'
    Image.new('L', (8, 8)).save(path)
    source = MaskSource(tmp_path / 'source.png', 'source', (8, 8))
    cache = MaskCache(tmp_path)
    for _ in range(2):
        assert cache.acquire(provider, source, path)[0].status == 'provider_failed'
    assert provider.calls == 2
    assert cache.manage()['entries'] == 0


def test_cache_detects_valid_png_with_changed_pixels(tmp_path):
    from PIL import PngImagePlugin

    cache = MaskCache(tmp_path)
    source = MaskSource(tmp_path / 'source.png', 'rgb-hash', (8, 8))
    path = tmp_path / 'mask.png'
    Image.new('L', (8, 8), 255).save(path)
    provider = CountingProvider()
    _, _, details = cache.acquire(provider, source, path)
    stored = cache.path / f'{details["key"]}.png'
    metadata = PngImagePlugin.PngInfo()
    with Image.open(stored) as original:
        metadata.add_itxt('mask_cache', original.info['mask_cache'])
    altered = Image.new('L', (8, 8), 255)
    altered.putpixel((0, 0), 0)
    altered.save(stored, pnginfo=metadata)
    result, mask, details = cache.acquire(provider, source, path)
    assert details['status'] == 'miss'
    assert result.coverage_percentage == 100
    assert mask.getpixel((0, 0)) == 255
