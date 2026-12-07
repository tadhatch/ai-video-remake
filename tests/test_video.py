import json
from dataclasses import replace
from pathlib import Path
import runpy
import shutil
import subprocess

from PIL import Image
import pytest
import yaml

from app import inpaint, video_work
from app.cli import main
from app.jobs import write_yaml
from app.masks import ManualMaskProvider
from app.video_manifest import Manifest, SCHEMA
from app.video_media import digest, selection_expression

TOOLS = shutil.which('ffmpeg') and shutil.which('ffprobe')
pytestmark = pytest.mark.skipif(not TOOLS, reason='FFmpeg and FFprobe are required')
FIXTURES = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/video-acceptance.py'))


@pytest.fixture
def project(tmp_path, monkeypatch, capsys):
    projects = tmp_path / 'projects'
    root = projects / 'pvrs'
    root.mkdir(parents=True)
    monkeypatch.setenv('AI_PROJECTS_DIR', str(projects))

    def forbidden(*args, **kwargs):
        pytest.fail('Video analysis and planning must not construct a ComfyUI client')

    monkeypatch.setattr(inpaint, 'ComfyClient', forbidden)

    def cli(*args, code=0, raw=False):
        assert main([str(arg) for arg in args]) == code
        captured = capsys.readouterr()
        if code:
            return captured.err
        return captured.out.strip() if raw else json.loads(captured.out)

    def init(*, vfr=True, audio=True, size=(160, 96), name='fixture'):
        source, masks = FIXTURES['fixture'](tmp_path / name, vfr=vfr, audio=audio, size=size)
        write_yaml(root / 'project.yaml', {'source': str(source)})
        location = Path(cli('video-init', 'pvrs', name, raw=True)).parent
        return source, masks, location

    return cli, init


@pytest.mark.parametrize('vfr,audio,size,expected', [
    (True, True, (160, 96), FIXTURES['VFR_TIMESTAMPS']),
    (False, False, (224, 112), [0, 40, 80, 120, 160, 200]),
])
def test_video_probe_exact_timestamps_and_lossless_extraction(project, vfr, audio, size, expected):
    cli, init = project
    source, _, location = init(vfr=vfr, audio=audio, size=size)
    original = digest(source)
    probe = cli('probe-video', source, '--timestamps')
    assert probe['sha256'] == original
    assert [f['pts'] for f in probe['frames']] == expected
    assert probe['video']['codec_name'] == 'ffv1'
    assert len(probe['audio']) == len(probe['subtitles']) == int(audio)
    if audio:
        assert probe['audio'][0]['sample_rate'] == '44100'
    assert probe['video']['time_base'] == '1/1000'
    assert probe['video']['pix_fmt'] == 'bgr0'
    with Manifest.open(location) as inventory:
        assert all(row['frame_path'] is None for row in inventory.rows())
        assert inventory.db.execute('PRAGMA user_version').fetchone()[0] == SCHEMA

    estimate = cli('video-extract', 'pvrs', 'fixture', '--all', '--estimate')
    assert estimate['raw_rgb_reference_bytes'] == 6 * size[0] * size[1] * 3
    assert estimate['recorded_png_bytes'] == 0
    assert cli('video-extract', 'pvrs', 'fixture', '--frame', 5)['extraction']['written'] == 1
    start, end = str(expected[1] / 1000), str(expected[3] / 1000)
    assert cli('video-extract', 'pvrs', 'fixture', '--times', start, end)['extraction']['written'] == 2
    assert cli('video-extract', 'pvrs', 'fixture', '--frames', 2, 4)['extraction']['reused'] == 1
    assert cli('video-extract', 'pvrs', 'fixture', '--all')['extraction']['written'] == 2
    assert cli('video-resume', 'pvrs', 'fixture')['extraction']['reused'] == 6
    with Manifest.open(location) as inventory:
        rows = list(inventory.rows())
        for row, pts in zip(rows, expected):
            assert row['pts'] == pts
            with Image.open(location / row['frame_path']) as actual, Image.open(
                    source.parent / f'{row["frame_id"]}.png') as reference:
                assert actual.size == size
                assert actual.tobytes() == reference.tobytes()
            sidecar = yaml.safe_load((location / row['frame_path']).with_suffix('.yaml').read_text())
            assert sidecar['pts'] == pts and sidecar['time_base'] == [1, 1000]
    assert digest(source) == original


def test_extraction_interruption_corrupt_frame_and_source_change(project, monkeypatch):
    cli, init = project
    source, _, location = init()
    original = digest(source)
    decoder = video_work.decode_frames

    def interrupted(*args):
        frames = decoder(*args)
        try:
            yield next(frames)
            raise KeyboardInterrupt
        finally:
            frames.close()

    with monkeypatch.context() as patch:
        patch.setattr(video_work, 'decode_frames', interrupted)
        with pytest.raises(KeyboardInterrupt):
            cli('video-extract', 'pvrs', 'fixture', '--all')
    with Manifest.open(location) as inventory:
        statuses = [row['extraction_status'] for row in inventory.rows()]
        assert statuses == ['extracted'] + ['pending'] * 5
    assert cli('video-resume', 'pvrs', 'fixture')['extraction']['written'] == 5
    image = location / 'frames/frame-000000003.png'
    good = image.read_bytes()
    image.write_bytes(b'corrupt')
    result = cli('video-resume', 'pvrs', 'fixture')['extraction']
    assert result['written'] == 1 and result['reused'] == 5
    assert image.read_bytes() == good
    image.unlink()
    assert cli('video-resume', 'pvrs', 'fixture')['extraction']['written'] == 1
    assert image.read_bytes() == good
    assert digest(source) == original
    with source.open('ab') as stream:
        stream.write(b'changed source')
    assert 'source content changed' in cli('video-resume', 'pvrs', 'fixture', code=1)
    assert image.read_bytes() == good


def test_analysis_distinguishes_provider_results_and_retries_only_needed(project, monkeypatch):
    cli, init = project
    source, masks, location = init()
    original = digest(source)

    class TestProvider(ManualMaskProvider):
        def acquire(self, identity, mask_path):
            assert identity.time_base == (1, 1000)
            assert identity.pts == FIXTURES['VFR_TIMESTAMPS'][identity.frame_index]
            if identity.frame_index == 3 and not self.recovered:
                raise RuntimeError('synthetic provider failure')
            result = super().acquire(identity, mask_path)
            return replace(result, status='review_required') if identity.frame_index == 4 else result

    provider = TestProvider()
    provider.recovered = False
    monkeypatch.setattr('app.video_cli.load_provider', lambda *args: provider)
    invalid = masks / 'frame-000000002.png'
    Image.new('L', (160, 96), 90).save(invalid)
    result = cli('video-analyze', 'pvrs', 'fixture', '--frames', 0, 5, '--masks', masks)
    assert result['analysis'] == {'written': 5, 'reused': 0}
    before = cli('video-status', 'pvrs', 'fixture', '--frames', 0, 6)
    assert before['pending_analysis_frames'] == 1
    assert before['requires_repair'] == before['eligible_for_skipping'] == before['requires_review'] == 1
    assert before['failed_frames'] == 2
    assert [row['analysis_status'] for row in before['selected_frames']] == [
        'empty', 'valid', 'invalid', 'provider_failed', 'review_required', 'pending']
    empty = before['selected_frames'][0]
    assert empty['skip_reason'] == 'empty_mask' and empty['repair_status'] == 'skipped'
    assert empty['inference_jobs'] == [] and empty['mask_cache']['key']
    assert before['selected_frames'][4]['repair_status'] == 'blocked'
    provider.recovered = True
    Image.new('L', (160, 96)).save(invalid)
    after = cli('video-resume', 'pvrs', 'fixture')
    assert after['analysis'] == {'written': 2, 'reused': 3}
    plan = cli('video-plan', 'pvrs', 'fixture', '--strategy', 'regional', '--regional-min-edge', 384)
    assert plan['estimated_inference_requests'] == 1
    assert plan['estimated_inference_pixels'] > 0 and plan['estimated_execution_seconds'] is None
    report = Path(plan['report']).read_text()
    assert 'data:image/png;base64,' in report and 'review_required' in report and 'Timeline' in report
    assert 'http://' not in report and 'https://' not in report
    assert digest(source) == original

    # A planning change never invalidates masks or frame extraction.
    assert cli('video-plan', 'pvrs', 'fixture', '--width', 256, '--height', 256)['estimated_inference_pixels'] == 65536
    assert cli('video-resume', 'pvrs', 'fixture')['analysis'] == {'written': 0, 'reused': 5}
    with Manifest.open(location) as inventory:
        damaged = next(inventory.rows({'kind': 'frame', 'start': 1}))
        (location / damaged['mask_path']).unlink()
    assert cli('video-resume', 'pvrs', 'fixture')['analysis'] == {'written': 1, 'reused': 4}
    restored = cli('video-status', 'pvrs', 'fixture', '--frame', 1)['selected_frames'][0]
    assert restored['mask_cache']['status'] == 'hit'


def test_refresh_resume_keeps_completed_refresh_work(project, monkeypatch):
    cli, init = project
    _, masks, location = init()
    cli('video-analyze', 'pvrs', 'fixture', '--masks', masks)
    normal = video_work.MaskCache.acquire

    def interrupted(cache, provider, source, mask, mode):
        if source.frame_index == 1:
            raise KeyboardInterrupt
        return normal(cache, provider, source, mask, mode)

    with monkeypatch.context() as patch:
        patch.setattr(video_work.MaskCache, 'acquire', interrupted)
        with pytest.raises(KeyboardInterrupt):
            cli('video-analyze', 'pvrs', 'fixture', '--masks', masks, '--refresh-cache')
    with Manifest.open(location) as inventory:
        operation = inventory.setting('last_operation')
        assert next(inventory.rows())['analysis_run'] == operation['id']
    assert cli('video-resume', 'pvrs', 'fixture')['analysis'] == {'written': 5, 'reused': 1}
    assert selection_expression([0, 1, 2, 4, 7, 8]) == 'between(n,0,2)+eq(n,4)+between(n,7,8)'


@pytest.mark.parametrize('deep', [False, True])
def test_extraction_preserves_alpha_and_uses_16_bit_png_for_deep_source(project, tmp_path, deep):
    cli, init = project
    init()
    still = tmp_path / 'alpha.png'
    Image.new('RGBA', (64, 48), (130, 101, 52, 75)).save(still)
    source = tmp_path / 'precision.mkv'
    command = ['ffmpeg', '-v', 'error', '-i', str(still), '-c:v', 'ffv1', '-threads:v', '1',
               '-pix_fmt', 'gbrap10le' if deep else 'bgra', str(source)]
    subprocess.run(command, check=True)
    directory = Path(cli('video-init', 'pvrs', 'precision', '--source', source, raw=True)).parent
    assert cli('video-extract', 'pvrs', 'precision', '--all')['extraction']['written'] == 1
    frame = directory / 'frames/frame-000000000.png'
    data = frame.read_bytes()
    assert data[24:26] == (b'\x10\x06' if deep else b'\x08\x06')
    if not deep:
        with Image.open(frame) as decoded:
            assert decoded.getpixel((0, 0)) == (130, 101, 52, 75)


def test_long_video_cli_validates_source_masks_and_publication(project, monkeypatch, capsys):
    import httpx
    from app.long_video_cli import main as long_video

    cli, init = project
    source, masks, location = init()
    original = digest(source)
    monkeypatch.setattr(httpx.Client, 'send', lambda *a, **kw: pytest.fail('Planning attempted a backend request'))

    def plan_cmd(*args):
        long_video([str(arg) for arg in args])
        return json.loads(capsys.readouterr().out)

    args = ('plan', 'pvrs', 'fixture', '--prompt', 'Restore the damaged foreground')
    pending = plan_cmd(*args, '--dry-run')['plan']
    assert pending['status'] == 'blocked'
    assert not (location / 'long-video-plans').exists()
    cli('video-analyze', 'pvrs', 'fixture', '--all', '--masks', masks)
    published = plan_cmd(*args)
    path = Path(published['path'])
    original_plan = path.read_bytes()
    assert plan_cmd(*args)['path'] == str(path)
    assert path.read_bytes() == original_plan
    assert plan_cmd(*args, '--strategy', 'damage-aware')['plan_hash'] != published['plan_hash']
    assert plan_cmd('validate', path)['valid']
    assert plan_cmd('windows', path)[0]['padding_frames'] == 3
    assert plan_cmd('estimate', path)['source_frames'] == 6
    owner = plan_cmd('owner', path, 0)
    assert owner['owner'] == 'source-png'
    assert digest(location / owner['expected_artifact']) == json.loads(original_plan)['plan']['frames'][0]['frame_sha256']
    report = Path(plan_cmd('report', path)['report'])
    assert 'Source timeline and ownership' in report.read_text()
    assert digest(source) == original
    stored = json.loads(original_plan)['plan']['frames'][1]
    approved_mask = location / stored['mask_path']
    Image.new('L', (160, 96), 42).save(approved_mask)
    with pytest.raises(SystemExit, match='2'):
        long_video(['validate', str(path)])
    assert 'masks or planning rules have changed' in capsys.readouterr().err
    assert plan_cmd(*args, '--dry-run')['plan']['frames'][1]['mask_state'] == 'unknown'
