from io import BytesIO
from pathlib import Path
import shutil

from PIL import Image
import pytest

from app import native_scaling, reference_benchmark, scaling_fixture
from app.comfy_video import ComfyVideo, graph, validate_graph, verify_reference_outputs
from app.native_reference import prepare
from app.video_media import digest


NAMES = {name: {'filename': name} for name in ('diffusion_models', 'text_encoders', 'vae')}
ROOT = Path(__file__).resolve().parents[1]


def test_reference_preprocessing_and_orientation(tmp_path):
    path = tmp_path/'photo.jpeg'
    exif = Image.Exif()
    exif[274] = 6
    Image.new('RGB', (40, 20), 'red').save(path, exif=exif)
    original = digest(path)
    png, spec = prepare(path, (64, 64))
    assert prepare(path, (64, 64)) == (png, spec)
    assert spec['original_sha256'] == digest(path) == original
    assert spec['original_dimensions'] == [40, 20]
    assert spec['oriented_dimensions'] == [20, 40]
    assert spec['content_box'] == [16, 0, 48, 64]
    with Image.open(BytesIO(png)) as image:
        assert image.size == (64, 64)
        assert image.getpixel((0, 0)) == (128, 128, 128)
        assert not image.getexif()
    fake = tmp_path/'wrong.png'
    fake.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match='single PNG'):
        prepare(fake, (64, 64))
    fake.write_bytes(b'invalid')
    with pytest.raises(ValueError, match='decode'):
        prepare(fake, (64, 64))


def test_reference_graph_and_incompatible_schema():
    kwargs = (NAMES, list('abcde'), 256, 144, 42, 'restore', 20)
    original = graph(*kwargs, masks=list('12345'))
    reference = graph(*kwargs, masks=list('12345'), reference='photo.png')
    assert 'reference_image' not in original['condition']['inputs']
    assert original['decode']['inputs']['samples'] == ['sample', 0]
    assert reference['condition']['inputs']['reference_image'] == ['reference', 0]
    assert reference['condition']['inputs']['control_masks'] == original['condition']['inputs']['control_masks']
    assert reference['trim-reference']['inputs'] == {'samples': ['sample', 0], 'trim_amount': ['condition', 3]}
    assert reference['decode']['inputs']['samples'] == ['trim-reference', 0]
    core = {key: ['IMAGE'] for key in original['condition']['inputs']}
    with pytest.raises(ValueError, match='Incompatible schema for WanVaceToVideo'):
        validate_graph({'condition': reference['condition']},
                       {'WanVaceToVideo': {'input': {'required': core}}})
    with pytest.raises(ValueError, match='Incompatible schema for TrimVideoLatent'):
        validate_graph({'trim': reference['trim-reference']}, {})


def test_reference_output_frame_order_and_count():
    images = [{'filename': f'wan_{i:05}_.png', 'subfolder': 'phase5b', 'type': 'output'}
              for i in range(11, 16)]
    verify_reference_outputs(images)
    with pytest.raises(ValueError, match='batch order'):
        verify_reference_outputs(images[::-1])
    with pytest.raises(ValueError, match='batch order'):
        verify_reference_outputs(images[:-1]+images[:1])
    with pytest.raises(ValueError, match='unexpected count'):
        ComfyVideo.outputs(None, {'outputs': {'save': {'images': images}}}, 4)


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='FFmpeg tools required')
def test_matched_benchmark_dry_run_and_stale_reference(tmp_path):
    project = tmp_path/'pvrs'
    fixture = project/'fixtures'/'phase6e-temporal'
    scaling_fixture.prepare(fixture)
    reference_benchmark.prepare(fixture)
    endpoint = 'http://127.0.0.1:1'
    settings = (project, ROOT/'config', endpoint, tmp_path/'no-models')
    _, baseline = native_scaling.plan('t33', 'r512', *settings)
    for stage in reference_benchmark.STAGES:
        args, draft = native_scaling.plan(stage, None, *settings)
        assert draft['evaluation_indices'] == list(range(38, 43))
        assert draft['spec']['dimensions'] == [512, 288]
        if stage == 'a':
            assert draft['spec'] == baseline['spec']
        else:
            assert args.length == (81 if stage.startswith('confirm-') else 33)
            assert draft['spec']['reference_image']['processed_dimensions'] == [512, 288]
        if stage in reference_benchmark.ARMS:
            with pytest.raises(ValueError, match='reference_image'):
                native_scaling.verify_spec(Path('baseline'), baseline['spec'], draft['spec'])
            assert {k: v for k, v in draft['spec'].items() if k != 'reference_image'} == baseline['spec']
    assert not (project/'native-video').exists()
    suite = project/'benchmarks'/'phase6f'
    suite.mkdir(parents=True)
    assert 'Phase 6F reference conditioning' in native_scaling.report(suite, True).read_text()
    (fixture/'references'/'b.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='provenance'):
        native_scaling.plan('b', None, *settings)
