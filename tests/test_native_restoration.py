from fractions import Fraction
from io import BytesIO
import json
from pathlib import Path
import runpy
import shutil
from types import SimpleNamespace

from PIL import Image, ImageDraw
import pytest

from app.comfy_video import graph
from app.native_restore import canvas_box, composite, condition, plan_masks, render_clip
from app.resource_summary import summarize

ROOT = Path(__file__).resolve().parents[1]


def test_model_mask_batch_preserves_phase5b_graph():
    names = {key: {'filename': key} for key in ('diffusion_models', 'text_encoders', 'vae')}
    frames = list('abcde')
    creative = graph(names, frames, 256, 144, 42, 'p', 20)
    masked = graph(names, frames, 256, 144, 42, 'p', 20, masks=list('vwxyz'))
    assert 'control_masks' not in creative['condition']['inputs']
    assert masked['condition']['inputs']['control_masks'] == ['control-masks', 0]
    assert masked['control-masks']['inputs'] == {'channel': 'red', 'image': ['mask-batch-4', 0]}
    assert masked['sample'] == creative['sample']


def test_authoritative_mask_and_exact_composite(tmp_path):
    size = (24, 16)
    mask = Image.new('L', size)
    ImageDraw.Draw(mask).rectangle((4, 4, 13, 11), fill=255)
    mask.save(tmp_path/'mask.png')
    manifest = tmp_path/'masks.json'
    data = {'source_sha256': 'source', 'frames': [{'index': 7, 'pts': '3/4', 'mask': 'mask.png'}]}
    manifest.write_text(json.dumps(data))
    row = {'index': 7, 'source_pts': '3/4', 'source_dimensions': size}
    approved, provenance = plan_masks(manifest, [row], 'source')[0]
    assert approved.tobytes() == mask.tobytes() and len(provenance['sha256']) == 64
    with pytest.raises(ValueError, match='timestamp'):
        plan_masks(manifest, [{**row, 'source_pts': '7/8'}], 'source')
    source = Image.new('RGB', size, (13, 24, 35))
    model = Image.new('RGB', (16, 16), (50, 60, 70))
    box = canvas_box(size, model.size)
    assert condition(approved, model.size, box, mask=True).getpixel((0, 0)) == 0
    result = composite(source, approved, model, box)
    assert result.getpixel((5, 5)) == (50, 60, 70)
    assert result.getpixel((0, 0)) == (13, 24, 35)
    assert composite(source, Image.new('L', size), model, box).tobytes() == source.tobytes()


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='FFmpeg tools required')
def test_vfr_lossless_presentation(tmp_path):
    mapping = [{'source_pts': pts, 'source_duration': hold}
               for pts, hold in [('1/10', '1/12'), ('11/60', '1/6'), ('7/20', '1/12')]]
    for index in range(3):
        Image.new('RGB', (32, 24), (index, 104, 43)).save(tmp_path/f'{index:03d}.png')
    render_clip(tmp_path, tmp_path/'vfr.mp4', mapping, Fraction(1, 60), lossless=True)


def test_resource_summary_distinguishes_peak_types():
    result = summarize([
        {'gpu_used_bytes': 50, 'allocated_bytes': 20, 'peak_allocated_bytes': 49, 'wsl_swap_bytes': 0,
         'wsl_available_bytes': 101, 'host': {'pagefile_used_bytes': 10, 'available_bytes': 40}},
        {'gpu_used_bytes': 80, 'allocated_bytes': 40, 'peak_allocated_bytes': 51, 'wsl_swap_bytes': 5,
         'wsl_available_bytes': 90, 'host': {'pagefile_used_bytes': 15, 'available_bytes': 30}},
    ])
    assert result['sampled_peaks']['allocated_bytes'] == 40
    assert result['allocator_reported_peaks']['peak_allocated_bytes'] == 51
    assert result['minimum_available']['host.available_bytes'] == 30
    assert result['paging_growth_from_first_available_sample']['wsl_swap_bytes'] == 5


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='FFmpeg tools required')
@pytest.mark.parametrize('case', ('empty', 'intermittent'))
def test_masked_job_end_to_end_without_inference(tmp_path, monkeypatch, case):
    from app import native_video
    module = runpy.run_path(str(ROOT/'scripts/native-restoration-acceptance.py'))
    project = tmp_path/'pvrs'
    module['prepare'](project/'fixtures')
    fixture = project/'fixtures'/'phase6c'/case
    model_names = {key: {'filename': key} for key in ('diffusion_models', 'text_encoders', 'vae')}
    monkeypatch.setattr(native_video, 'components', lambda *_: ('fake', model_names))
    monkeypatch.setattr(native_video, 'collect', lambda _: {})
    monkeypatch.setattr(native_video, 'limit_reason', lambda *_: None)
    monkeypatch.setattr(native_video, 'observe', lambda *_: None)
    calls = []

    class Client:
        provider = 'comfyui'

        def __init__(self, _):
            assert case != 'empty'

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def idle(self):
            return True

        def runtime(self):
            return {'devices': [{'type': 'cuda'}]}

        def upload(self, path):
            return str(path)

        def validate(self, workflow):
            assert 'control_masks' in workflow['condition']['inputs']
            return {}

        def submit(self, _):
            calls.append('submitted')
            return 'prompt-id'

        def completed(self, _):
            return {'outputs': {'save': {'images': [{}] * 5}}}

        def outputs(self, _, count):
            return [{}] * count

        def download(self, _):
            data = BytesIO()
            Image.new('RGB', (256, 144), 'green').save(data, format='PNG')
            return data.getvalue()

    monkeypatch.setattr(native_video, 'ComfyVideo', Client)
    args = SimpleNamespace(name=f'phase6c-{case}', mask_manifest=fixture/'masks.json',
                           source=fixture/'source.mp4', models=tmp_path if case != 'empty' else tmp_path/'absent',
                           cuda_telemetry='http://127.0.0.1:1', cuda_min_available_mib=4096,
                           cuda_max_paging_mib=2048, seed=42, steps=20, timeout=5, backend_pid=None,
                           fps='12', width=256, height=144, start=0, length=5, prompt='restore',
                           comfy_revision='test')
    endpoint = 'http://127.0.0.1:1'
    job = native_video.run(args, ROOT/'config', project, endpoint, 'cuda')
    assert json.loads((job/'job.json').read_text())['outside_mask_verified']
    assert native_video.run(args, ROOT/'config', project, endpoint, 'cuda') == job
    assert len(calls) == (case != 'empty')
    indices = range(5) if case == 'empty' else (1, 3)
    assert all((job/'source'/f'{i:03d}.png').read_bytes() == (job/'generated'/f'{i:03d}.png').read_bytes()
               for i in indices)
    # Exercise the offline evaluator with a synthetic comparison arm and no real inference.
    baseline = project/'baseline'
    baseline.mkdir()
    hashes = []
    from app.video_media import digest
    for i in range(5):
        path = baseline/f'{i:03d}.png'
        shutil.copyfile(job/'source'/path.name, path)
        hashes.append(digest(path))
    native_video.write(baseline/'baseline.json', {'source_sha256': digest(args.source),
                                                'hashes': hashes, 'repair_seconds': []})
    module['evaluate'](project, case, baseline)
    assert (job/'acceptance'/'report.html').is_file()
