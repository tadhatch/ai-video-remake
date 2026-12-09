import json
import runpy
import shutil
import subprocess
from fractions import Fraction
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from app import assembly_media, inpaint, video_assembly
from app.cli import main
from app.jobs import write_yaml
from app.video_manifest import Manifest
from app.video_media import digest

TOOLS = shutil.which('ffmpeg') and shutil.which('ffprobe')
pytestmark = pytest.mark.skipif(not TOOLS, reason='FFmpeg and FFprobe are required')
FIXTURES = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/video-acceptance.py'))


@pytest.fixture
def scene(tmp_path, monkeypatch, capsys):
    projects = tmp_path / 'projects'
    project = projects / 'pvrs'
    project.mkdir(parents=True)
    monkeypatch.setenv('AI_PROJECTS_DIR', str(projects))

    def cli(*args, code=0, raw=False):
        assert main([str(arg) for arg in args]) == code
        captured = capsys.readouterr()
        if code:
            return captured.err
        return captured.out.strip() if raw else json.loads(captured.out)

    def prepare(*, vfr=True, audio=True, offset=False, repair=True):
        source, masks = FIXTURES['fixture'](tmp_path / 'fixture', vfr=vfr, audio=audio)
        if offset:
            shifted = tmp_path / 'shifted.mkv'
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-copyts', '-itsoffset', '0.27', '-i', str(source),
                            '-itsoffset', '0.10', '-i', str(source), '-map', '0:v', '-map', '1:a', '-map', '1:s',
                            '-c', 'copy', '-bsf:v', 'setts=duration=if(eq(N\\,5)\\,75\\,40)',
                            '-metadata:s:a:0', 'language=eng', '-metadata:s:s:0', 'language=eng',
                            '-disposition:a:0', 'default', '-disposition:s:0', 'forced',
                            '-avoid_negative_ts', 'disabled', str(shifted)], check=True)
            source = shifted
        write_yaml(project / 'project.yaml', {'source': str(source)})
        directory = Path(cli('video-init', 'pvrs', 'test', raw=True)).parent
        cli('video-analyze', 'pvrs', 'test', '--masks', masks)
        if repair:
            def infer(settings, params, inputs, job, metadata, request, timeout):
                request['prompt_id'] = job.name + request['region']
                response = BytesIO()
                Image.new('RGB', (params['width'], params['height']), 'navy').save(response, format='PNG')
                return response.getvalue()
            with monkeypatch.context() as patch:
                patch.setattr(inpaint, 'infer_image', infer)
                cli('video-repair', 'pvrs', 'test', '--prompt', 'repair synthetic texture',
                    '--width', 128, '--height', 128)
        monkeypatch.setattr(inpaint, 'repair_job', lambda *a, **k: pytest.fail('Assembly must not invoke inference'))
        monkeypatch.setattr(inpaint, 'local_client', lambda *a, **k: pytest.fail('Assembly must not contact ComfyUI'))
        return source, directory

    return cli, prepare, project


@pytest.mark.parametrize('vfr', [False, True])
def test_preview_master_comparison_preserve_exact_timeline_and_streams(scene, vfr, monkeypatch):
    run = assembly_media.run

    def require_inline_filter(command):
        if command[0] == 'ffmpeg':
            assert '-/bsf:v' not in command
            diagnostic = Path(command[-1]).parent.parent / 'duration.bsf'
            assert command[command.index('-bsf:v') + 1] == diagnostic.read_text()
        return run(command)

    monkeypatch.setattr(assembly_media, 'run', require_inline_filter)
    cli, prepare, _ = scene
    source, directory = prepare(vfr=vfr, audio=vfr)
    before = digest(source)
    phase3b_report = (directory / 'report.html').read_bytes()
    expected = FIXTURES['VFR_TIMESTAMPS'] if vfr else [0, 40, 80, 120, 160, 200]
    expected_holds = [b-a for a,b in zip(expected, expected[1:])] + [40]
    for profile in ('preview', 'master', 'comparison'):
        receipt = cli('video-assemble', 'pvrs', 'test', '--output-profile', profile)
        measurements = receipt['verification']
        scale = 1 if profile == 'master' else 1000
        assert measurements['pts_ticks'] == [pts * scale for pts in expected]
        assert measurements['playback_duration_ticks'] == [ticks * scale for ticks in expected_holds]
        assert measurements['decoded_frames_verified'] == 6
        assert measurements['max_timestamp_error_seconds'] == 0
        assert Fraction(measurements['final_frame_seconds']) == Fraction(1, 25)
        assert Fraction(measurements['video_duration_seconds']) == Fraction(expected[-1]+40, 1000)
        assert measurements['lossless_frames_verified'] == (6 if profile == 'master' else None)
        assert receipt['output_bytes'] > 1
        assert Path(receipt['output']).with_name('duration.bsf').read_text() == 'setts=duration=40000'
        if profile == 'master' and vfr:
            assert measurements['packet_duration_ticks'] == [40] * 6
            assert [item['action'] for item in measurements['tracks']] == ['copied', 'copied']
            assert all(item['packet_payload_match'] for item in measurements['tracks'])
            assert measurements['container_duration_seconds'] == '2/5'
        if profile == 'comparison' and vfr:
            assert [item['action'] for item in measurements['tracks']] == ['transcoded', 'omitted']
        assert cli('video-assembly-verify', 'pvrs', 'test', '--output-name', profile)[
            'output_sha256'] == receipt['output_sha256']
    assert digest(source) == before
    assert len(cli('video-assembly-status', 'pvrs', 'test')) == 3
    html = (directory / 'playback.html').read_text()
    assert '<video ' in html and 'Repair and skip transitions' in html and 'Playback' in html
    assert (directory / 'report.html').read_bytes() == phase3b_report


def test_nonzero_start_audio_origin_and_final_duration(scene):
    cli, prepare, _ = scene
    source, _ = prepare(offset=True)
    original = digest(source)
    planned = cli('video-assembly-plan', 'pvrs', 'test', '--output-profile', 'master')
    assert Fraction(planned['timeline_origin_seconds']) == Fraction(1, 10)
    assert Fraction(planned['first_video_pts_seconds']) == Fraction(17, 100)
    for profile, scale in [('master', 1), ('preview', 1000), ('comparison', 1000)]:
        result = cli('video-assemble', 'pvrs', 'test', '--output-profile', profile)
        data = result['verification']
        assert data['pts_ticks'] == [(170 + time) * scale for time in FIXTURES['VFR_TIMESTAMPS']]
        assert data['playback_duration_ticks'][-1] == 75 * scale
        assert Fraction(data['final_frame_seconds']) == Fraction(75, 1000)
        assert [track['start_seconds'] for track in data['tracks'] if track['action'] != 'omitted'] == (
            ['0'] if profile == 'comparison' else ['0', '0'])
        retained = [track for track in data['tracks'] if track['action'] != 'omitted']
        assert all(track['language_preserved'] for track in retained)
        assert all(track['dispositions_preserved'] for track in retained)
    assert digest(source) == original


def test_strict_partial_stale_and_corrupt_artifacts(scene):
    cli, prepare, project = scene
    _, directory = prepare()
    with Manifest.open(directory) as manifest:
        first = next(manifest.rows({'kind': 'frame', 'start': 1}))
        output = project / first['output_path']
        good = output.read_bytes()
        manifest.update(1, repair_key='stale-config')
        manifest.update(4, repair_status='uncertain')
    assert 'stale' in cli('video-assemble', 'pvrs', 'test', code=1)
    receipt = cli('video-assemble', 'pvrs', 'test', '--partial-preview')
    assert [(row['frame_index'], row['state']) for row in receipt['summary']['substitutions']] == [
        (1, 'stale'), (4, 'uncertain')]
    assert receipt['verification']['frame_count'] == 6
    assert 'Original frame substitutions' in (directory / 'playback.html').read_text()
    with Manifest.open(directory) as manifest:
        manifest.update(1, repair_key=first['repair_key'])
        manifest.update(4, repair_status='completed')
    output.write_bytes(b'damaged output')
    assert 'SHA-256 changed' in cli('video-assembly-plan', 'pvrs', 'test', code=1)
    assert cli('video-assembly-plan', 'pvrs', 'test', '--partial-preview')['substitutions'][0]['state'] == 'corrupt'
    output.unlink()
    assert 'corrupt' in cli('video-assemble', 'pvrs', 'test', code=1)
    output.write_bytes(good)
    with Manifest.open(directory) as manifest:
        manifest.update(0, repair_status='pending', analysis_status='pending')
    assert 'pending' in cli('video-assembly-plan', 'pvrs', 'test', code=1)
    (directory / 'frames/frame-000000000.png').unlink()
    assert 'original extracted PNG' in cli('video-assembly-plan', 'pvrs', 'test', '--partial-preview', code=1)


def test_interruption_atomic_replace_and_verification(scene, monkeypatch):
    cli, prepare, _ = scene
    _, directory = prepare()
    before = cli('video-assemble', 'pvrs', 'test', '--output-profile', 'preview')
    old = Path(before['output'])
    assert cli('video-assemble', 'pvrs', 'test')['reused']

    def interrupted(command):
        if command[0] == 'ffmpeg':
            Path(command[-1]).write_bytes(b'unverified encoding')
            raise KeyboardInterrupt
        return run(command)

    run = assembly_media.run
    with monkeypatch.context() as patch:
        patch.setattr(assembly_media, 'run', interrupted)
        assert 'Interrupted' in cli('video-assemble', 'pvrs', 'test', '--replace', code=130)
    assert not list((directory / 'assemblies/preview').glob('.assembly-*'))
    assert cli('video-assembly-status', 'pvrs', 'test')[0]['output'] == str(old)
    assert digest(old) == before['output_sha256']

    def failed(*args):
        raise ValueError('independent verification failed')

    with monkeypatch.context() as patch:
        patch.setattr(video_assembly, 'verify_output', failed)
        assert 'independent verification failed' in cli('video-assemble', 'pvrs', 'test', '--replace', code=1)
    assert cli('video-assembly-status', 'pvrs', 'test')[0]['output'] == str(old)
    after = cli('video-assemble', 'pvrs', 'test', '--replace', '--crf', 25)
    assert after['output'] != str(old) and old.is_file()
    output = Path(after['output'])
    output.write_bytes(output.read_bytes() + b'corrupt')
    assert 'output hash changed' in cli('video-assembly-verify', 'pvrs', 'test', code=1)


def test_rotation_aspect_ratio_and_alpha_master(scene, tmp_path):
    cli, prepare, _ = scene
    source, _ = prepare(repair=False, audio=False)
    oriented = tmp_path / 'oriented.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-noautorotate', '-display_rotation:v:0', '90',
                    '-i', str(source), '-vf', 'setsar=4/3', '-c:v', 'ffv1',
                    '-fps_mode', 'passthrough', '-threads:v', '1', str(oriented)], check=True)
    cli('video-init', 'pvrs', 'oriented', '--source', oriented, raw=True)
    masks = tmp_path / 'blank-masks'
    masks.mkdir()
    for index in range(6):
        Image.new('L', (160, 96)).save(masks / f'frame-{index:09d}.png')
    cli('video-analyze', 'pvrs', 'oriented', '--masks', masks)
    for profile in ('preview', 'master'):
        result = cli('video-assemble', 'pvrs', 'oriented', '--output-profile', profile)
        stream = assembly_media.media_info(result['output'])['streams'][0]
        assert (stream['width'], stream['height']) == (160, 96)
        assert assembly_media.rotation(stream) == 90 and stream['sample_aspect_ratio'] == '4:3'

    still = tmp_path / 'alpha.png'
    rgba = Image.new('RGBA', (64, 48), (130, 101, 52, 17))
    ImageDraw.Draw(rgba).rectangle((8, 5, 16, 15), fill=(12, 123, 173, 241))
    rgba.save(still)
    deep = tmp_path / 'deep.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(still), '-c:v', 'ffv1',
                    '-threads:v', '1', '-pix_fmt', 'gbrap10le', str(deep)], check=True)
    cli('video-init', 'pvrs', 'deep', '--source', deep, raw=True)
    Image.new('L', (64, 48)).save(masks / 'frame-000000000.png')
    cli('video-analyze', 'pvrs', 'deep', '--masks', masks)
    assert '8-bit SDR' in cli('video-assemble', 'pvrs', 'deep', code=1)
    result = cli('video-assemble', 'pvrs', 'deep', '--output-profile', 'master')
    assert result['verification']['lossless_frames_verified'] == 1


def test_fractional_frame_rate_and_compatible_aac_copy(scene, tmp_path):
    cli, prepare, _ = scene
    source, _ = prepare(repair=False, audio=False)
    fractional = tmp_path / 'fractional.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-framerate', '30000/1001', '-i',
                    str(source.parent / 'frame-%09d.png'), '-f', 'lavfi', '-i', 'sine=duration=0.24',
                    '-c:v', 'libx264', '-bf', '0', '-pix_fmt', 'yuv420p', '-threads:v', '1',
                    '-video_track_timescale', '30000', '-c:a', 'aac', str(fractional)], check=True)
    cli('video-init', 'pvrs', 'fractional', '--source', fractional, raw=True)
    blanks = tmp_path / 'empty'
    blanks.mkdir()
    for index in range(6):
        Image.new('L', (160, 96)).save(blanks / f'frame-{index:09d}.png')
    cli('video-analyze', 'pvrs', 'fractional', '--masks', blanks)
    preview = cli('video-assemble', 'pvrs', 'fractional')['verification']
    master = cli('video-assemble', 'pvrs', 'fractional', '--output-profile', 'master')['verification']
    assert preview['pts_ticks'] == [round(index * Fraction(1001, 30000) * 1000000) for index in range(6)]
    assert preview['tracks'][0]['action'] == 'copied'
    assert preview['tracks'][0]['packet_payload_match']
    assert master['tracks'][0]['output_codec'] == 'pcm_f32le'
    assert master['tracks'][0]['trim_samples'] == 10584
    assert master['tracks'][0]['decoded_pcm_samples_verified'] == 10584
    assert 0 < master['max_timestamp_error_seconds'] <= 0.001001


def test_postprocessed_variant_requires_explicit_selection_and_separate_identity(scene):
    pytest.importorskip('cv2')
    cli, prepare, project = scene
    _, directory = prepare()
    baseline = cli('video-assemble', 'pvrs', 'test', '--output-profile', 'master')
    with Manifest.open(directory) as manifest:
        original = {row['frame_index']: (row['output_path'], row['output_sha256']) for row in manifest.rows()}
    variant = ['--variant', 'test-suite/edge-blend']
    assert 'variant-unavailable' in cli('video-assembly-plan', 'pvrs', 'test', *variant, code=1)
    partial = cli('video-assembly-plan', 'pvrs', 'test', '--partial-preview', *variant)
    assert [row['frame_index'] for row in partial['substitutions']] == [1, 4]
    result = cli('video-postprocess', 'pvrs', 'test', '--suite', 'test-suite', '--method', 'edge-blend')
    assert [row['frame_index'] for row in result['frames'] if row['variants']] == [1, 4]
    kwargs = ['--output-profile', 'master', *variant]
    assert 'owns this assembly name' in cli('video-assemble', 'pvrs', 'test', *kwargs,
                                           '--replace', '--output-name', 'master', code=1)
    candidate = cli('video-assemble', 'pvrs', 'test', *kwargs)
    receipt = json.loads(Path(candidate['receipt']).read_text())
    assert candidate['name'] == 'master-test-suite-edge-blend'
    assert candidate['fingerprint'] != baseline['fingerprint']
    assert candidate['verification']['pts_ticks'] == baseline['verification']['pts_ticks']
    assert candidate['verification']['tracks'] == baseline['verification']['tracks']
    assert candidate['verification']['lossless_frames_verified'] == 6
    for row in receipt['plan']['frames']:
        path, fingerprint = original[row['index']]
        assert digest(project/path) == fingerprint
        if row['state'] == 'skipped':
            assert row['original'] == row['selected']
            assert 'variant_receipt' not in row
        else:
            assert digest(Path(row['variant_receipt'])) == row['variant_receipt_sha256']
            assert row['selected_sha256'] != fingerprint
    assert cli('video-assembly-verify', 'pvrs', 'test', '--output-name', 'master')[
        'output_sha256'] == baseline['output_sha256']
    first = next(row for row in receipt['plan']['frames'] if row.get('variant_receipt'))
    path = Path(first['variant_receipt'])
    path.write_text(path.read_text() + '\n')
    assert 'variant receipt changed' in cli('video-assembly-verify', 'pvrs', 'test',
                                           '--output-name', candidate['name'], code=1)


def test_temporal_variant_provenance_and_lossless_vfr(scene):
    pytest.importorskip('cv2')
    cli, prepare, project = scene
    source, directory = prepare()
    source_sha = digest(source)
    baseline = cli('video-assemble', 'pvrs', 'test', '--output-profile', 'master')
    cli('video-postprocess', 'pvrs', 'test', '--suite', 'spatial', '--method', 'poisson')
    temporal = cli('video-temporal-repair', 'pvrs', 'test', '--suite', 'sequence',
                   '--method', 'temporal-blend', '--spatial-variant', 'spatial/poisson')
    records = temporal['variants']
    assert [record['context']['target']['frame_index'] for record in records] == [1, 4]
    assert [[frame['frame_index'] for frame in record['context']['neighbors']] for record in records] == [[0, 2], [3, 5]]
    for record in records:
        assert record['version'] and record['context']['video_sha256'] == source_sha
        assert record['context']['spatial_variant'] == 'spatial/poisson'
        assert record['output_sha256'] == digest(Path(record['path']))
        assert record['confidence_sha256'] == digest(Path(record['path']).with_name('confidence.png'))
        assert record['outside_mask_verified']
    candidate = cli('video-assemble', 'pvrs', 'test', '--output-profile', 'master',
                    '--variant', 'sequence/temporal-blend')
    for key in ('pts_ticks', 'playback_duration_ticks', 'tracks'):
        assert candidate['verification'][key] == baseline['verification'][key]
    assert candidate['verification']['lossless_frames_verified'] == 6
    assembly = json.loads(Path(candidate['receipt']).read_text())
    for frame in assembly['plan']['frames']:
        if frame['state'] == 'skipped':
            assert frame['selected_sha256'] == frame['original_sha256']
            assert 'variant_receipt' not in frame
    assert cli('video-assembly-verify', 'pvrs', 'test', '--output-name', candidate['name'])[
        'output_sha256'] == candidate['output_sha256']
    assert digest(source) == source_sha
    assert cli('video-temporal-repair', 'pvrs', 'test', '--disable')['state'] == 'disabled'
    with Manifest.open(directory) as manifest:
        manifest.update(0, analysis_identity='changed-approval')
    assert 'neighbor no longer matches' in cli('video-assembly-plan', 'pvrs', 'test',
                                               '--variant', 'sequence/temporal-blend', code=1)


@pytest.mark.parametrize('file_options', [True, False])
def test_large_vfr_duration_filter_uses_file_or_fails_closed(tmp_path, monkeypatch, file_options):
    path = tmp_path / 'duration.bsf'
    expression = assembly_media.duration_expression([40000, 80000] * 6000)
    assert len(expression) > 131072

    def probe(command, **kwargs):
        assert command == ['ffmpeg', '-/bsf:v', str(path), '-version']
        return subprocess.CompletedProcess(command, 0 if file_options else 1)

    monkeypatch.setattr(subprocess, 'run', probe)
    if file_options:
        assert assembly_media.duration_filter_args(['ffmpeg'], path, expression) == ['-/bsf:v', str(path)]
    else:
        with pytest.raises(ValueError, match='exceed the safe FFmpeg command-line budget'):
            assembly_media.duration_filter_args(['ffmpeg'], path, expression)
    assert path.read_text() == f'setts=duration={expression}'
