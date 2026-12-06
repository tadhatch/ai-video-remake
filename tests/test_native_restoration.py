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
from app.native_restore import canvas_box, composite, condition, expand_mask, plan_geometry, plan_masks, render_clip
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
@pytest.mark.parametrize('case', ('empty', 'empty-reference', 'intermittent', 'regional', 'stationary', 'blocked'))
def test_masked_job_end_to_end_without_inference(tmp_path, monkeypatch, case):
    from app import native_video
    module = runpy.run_path(str(ROOT/'scripts/native-restoration-acceptance.py'))
    project = tmp_path/'pvrs'
    module['prepare'](project/'fixtures')
    fixture_case = {'regional': 'intermittent', 'empty-reference': 'empty', 'blocked': 'stationary'}.get(case, case)
    empty = fixture_case == 'empty'
    fixture = project/'fixtures'/'phase6c'/fixture_case
    model_names = {key: {'filename': key} for key in ('diffusion_models', 'text_encoders', 'vae')}
    monkeypatch.setattr(native_video, 'components', lambda *_: ('fake', model_names))
    monkeypatch.setattr(native_video, 'collect', lambda _: {})
    monkeypatch.setattr(native_video, 'limit_reason', lambda *_: None)
    monkeypatch.setattr(native_video, 'observe', lambda *_: None)
    calls = []
    lost_once = case == 'regional'

    class Client:
        provider = 'comfyui'

        def __init__(self, _):
            assert not empty

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def idle(self):
            return True

        def require_idle(self):
            assert self.idle()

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
            nonlocal lost_once
            if lost_once:
                lost_once = False
                import httpx
                raise httpx.ReadTimeout('mock lost poll after acknowledgement')
            return {'outputs': {'save': {'images': [{}] * 5}}}

        def outputs(self, _, count):
            return [{'filename': f'wan_{index:05}_.png', 'subfolder': 'phase5b', 'type': 'output'}
                    for index in range(count)]

        def download(self, _):
            data = BytesIO()
            Image.new('RGB', (256, 144), 'green').save(data, format='PNG')
            return data.getvalue()

    monkeypatch.setattr(native_video, 'ComfyVideo', Client)
    args = SimpleNamespace(name=f'phase6c-{case}', mask_manifest=fixture/'masks.json',
                           source=fixture/'source.mp4', models=tmp_path if not empty else tmp_path/'absent',
                           cuda_telemetry='http://127.0.0.1:1', cuda_min_available_mib=4096,
                           cuda_max_paging_mib=2048, seed=42, steps=20, timeout=5, backend_pid=None,
                           fps='12', width=256, height=144, start=0, length=5, prompt='restore',
                           comfy_revision='test')
    endpoint = 'http://127.0.0.1:1'
    if case in ('empty-reference', 'regional'):
        from app.comfy_video import REFERENCE_REVISION
        args.comfy_revision = REFERENCE_REVISION
        args.reference_image = fixture/'truth'/'frame-000000000.png'
        reference_bytes = args.reference_image.read_bytes()
    if case == 'regional':
        import httpx
        args.max_temperature_c = 85
        args.strategy, args.context_padding, args.conditioning_mask_expansion = 'regional', 32, 8
        args.dry_run = True
        plan = json.loads(native_video.run(args, ROOT/'config', project, endpoint, 'cuda'))
        assert plan['geometry']['expansion_radius'] == 8
        assert len({tuple(row['crop']) for row in plan['frame_mapping']}) == 1
        assert not (project/'native-video').exists()
        args.dry_run = False
        with pytest.raises(httpx.ReadTimeout):
            native_video.run(args, ROOT/'config', project, endpoint, 'cuda')
        args.reference_image.write_bytes((fixture/'truth'/'frame-000000001.png').read_bytes())
        with pytest.raises(ValueError, match='different inputs'):
            native_video.run(args, ROOT/'config', project, endpoint, 'cuda')
        args.reference_image.write_bytes(reference_bytes)
    if case == 'blocked':
        import httpx
        from app import native_scaling as scaling

        suite = project/'suite'
        suite.mkdir()
        args, plan = scaling.plan('r256', None, project, ROOT/'config', endpoint, tmp_path)
        old = project/'native-video'/args.name
        receipt_path = suite/'stage-r256.json'

        def unavailable(_):
            raise httpx.ConnectError('503 NVML unavailable')

        def execute(**kwargs):
            return scaling.execute('r256', suite, project, args, plan, ROOT/'config', endpoint, **kwargs)

        monkeypatch.setattr(native_video, 'collect', unavailable)
        with pytest.raises(httpx.ConnectError, match='NVML'):
            execute()
        initial = receipt_path.read_bytes()
        original_job = (old/'job.json').read_bytes()
        receipt = json.loads(initial)
        assert receipt['status'] == 'blocked' and receipt['submission_attempted'] is False
        assert json.loads(original_job)['status'] == 'blocked'
        assert receipt['prompt_id'] is None and not calls
        with pytest.raises(httpx.ConnectError, match='NVML'):
            execute(retry_blocked=True)
        assert receipt_path.read_bytes() == initial and not calls

        monkeypatch.setattr(native_video, 'collect', lambda _: {})
        monkeypatch.setattr(scaling, 'ComfyVideo', Client)

        def busy(_):
            raise ValueError('ComfyUI queue is active or ambiguous')

        with monkeypatch.context() as patch:
            patch.setattr(Client, 'require_idle', busy)
            with pytest.raises(ValueError, match='queue is active'):
                execute(retry_blocked=True)
        assert receipt_path.read_bytes() == initial and not calls

        job = execute(retry_blocked=True)
        assert job.name == 'phase6e-r256-attempt-2' and len(calls) == 1
        assert (old/'job.json').read_bytes() == original_job
        result = json.loads(receipt_path.read_bytes())
        assert result['status'] == 'completed' and result['attempt_number'] == 2
        assert result['submission_attempted'] is True
        archived = result['previous_attempts'][0]
        assert archived['attempt_number'] == 1 and archived['reason'] == receipt['reason']
        assert archived['submission_attempted'] is False
        with pytest.raises(ValueError, match='completed benchmark'):
            execute(retry_blocked=True)
        assert execute() == job and len(calls) == 1
        return
    if case == 'stationary':
        from app import native_scaling as scaling
        args, planned = scaling.plan('r256', None, project, ROOT/'config', endpoint, tmp_path)
        args.name = 'phase6c-stationary'
        args.dry_run = False
        baseline = native_video.run(args, ROOT/'config', project, endpoint, 'cuda')
        summary = json.loads((baseline/'resource-summary.json').read_text())
        assert summary['thresholds']['max_temperature_c'] == 83
        args.name = 'phase6e-r256'
        suite = project/'suite'
        suite.mkdir()
        changed = {**planned, 'spec': {**planned['spec'], 'seed': 43}}
        with pytest.raises(ValueError, match='seed'):
            scaling.execute('r256', suite, project, args, changed, ROOT/'config', endpoint, reuse=baseline)
        assert scaling.execute('r256', suite, project, args, planned, ROOT/'config', endpoint, reuse=baseline) == baseline
        receipt = scaling.receipts(suite)['r256']
        job, _ = scaling.completed_job(receipt)
        from app.regional_review import derive
        derive(job, 'poisson')
        output = scaling.report(suite)
        report = json.loads((output.parent/'results.json').read_text())['stages']['r256']
        assert set(report['methods']) == {'raw', 'poisson'}
        assert report['frame_count'] == 5 and report['backend_seconds'] is None
        assert (output.parent/report['report']).is_file()
        assert len(calls) == 1
        return
    job = native_video.run(args, ROOT/'config', project, endpoint, 'cuda')
    assert json.loads((job/'job.json').read_text())['outside_mask_verified']
    assert native_video.run(args, ROOT/'config', project, endpoint, 'cuda') == job
    assert len(calls) == (not empty)
    state = json.loads((job/'job.json').read_text())
    expected_temperature = 85 if case == 'regional' else 83
    assert state['spec']['cuda_telemetry']['limits']['max_temperature_c'] == expected_temperature
    if case in ('empty-reference', 'regional'):
        assert state['spec']['reference_image']['processed_dimensions'] == [256, 144]
        assert state['outputs']['reference.png'] == state['spec']['reference_image']['processed_sha256']
        assert args.reference_image.read_bytes() == reference_bytes
        if empty:
            assert 'prompt_id' not in state and not (job/'workflow.json').exists()
    if not empty:
        summary = json.loads((job/'resource-summary.json').read_text())
        assert summary['thresholds']['max_temperature_c'] == expected_temperature
    indices = range(5) if empty else (1, 3)
    assert all((job/'source'/f'{i:03d}.png').read_bytes() == (job/'generated'/f'{i:03d}.png').read_bytes()
               for i in indices)
    if case == 'regional':
        from app.regional_review import compare, derive
        for method in ('poisson', 'boundary-color'):
            variant = derive(job, method)
            assert json.loads((variant/'variant.json').read_text())['outside_mask_verified']
            for i in (1, 3):
                filename = f'{i:03d}.png'
                assert (variant/'frames'/filename).read_bytes() == (job/'source'/filename).read_bytes()
            assert derive(job, method) == variant
        review = compare([job], job/'regional-review', fixture/'truth', evaluation_indices=[1, 2, 3])
        assert 'Processed conditioning reference' in review.read_text()
        report = json.loads((review.parent/'results.json').read_text())
        assert [row['source_frame'] for row in report['methods'][0]['frames']] == [1, 2, 3]
        assert len(calls) == 1
        args.conditioning_mask_expansion = 0
        with pytest.raises(ValueError, match='different inputs'):
            native_video.run(args, ROOT/'config', project, endpoint, 'cuda')
        args.conditioning_mask_expansion = 8
        removed = (job/'generated/000.png').read_bytes()
        (job/'generated/000.png').unlink()
        with pytest.raises(ValueError, match='output hash changed'):
            native_video.run(args, ROOT/'config', project, endpoint, 'cuda')
        assert json.loads((job/'job.json').read_text())['status'] == 'corrupt'
        (job/'generated/000.png').write_bytes(removed)
        return
    if case == 'empty-reference':
        return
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


def test_regional_union_edges_disjoint_and_empty():
    from PIL import ImageChops
    size = (320, 192)
    first, second, empty = (Image.new('L', size) for _ in range(3))
    first.putpixel((0, 0), 255)
    ImageDraw.Draw(second).rectangle((61, 52, 72, 65), fill=255)
    second.putpixel((110, 22), 255)
    assert expand_mask(first, 0).tobytes() == first.tobytes()
    enlarged = expand_mask(first, 8)
    assert enlarged.getbbox() == (0, 0, 9, 9)
    assert not ImageChops.subtract(first, enlarged).getbbox()
    assert not expand_mask(empty, 8).getbbox()
    plan = plan_geometry([first, empty, second], size, (256, 144), 'regional', 32, 8)
    assert plan['authoritative_union'] == (0, 0, 111, 66)
    assert plan['crop'] == (0, 0, 151, 106)
    assert plan['frames'][1]['model_mask_pixels'] == 0
    assert plan_geometry([empty], size, (256, 144), 'regional')['effective_strategy'] == 'full-frame'


def test_inverse_regional_letterbox_uses_source_coordinates():
    source = Image.new('RGB', (70, 60), 'purple')
    mask = Image.new('L', source.size)
    ImageDraw.Draw(mask).rectangle((40, 22, 43, 24), fill=255)
    crop = (35, 18, 55, 25)
    box = canvas_box((20, 7), (32, 32))
    generated = Image.new('RGB', (32, 32), 'blue')
    generated.paste((10, 200, 20), box)
    result = composite(source, mask, generated, box, crop)
    assert result.getpixel((40, 23)) == (10, 200, 20)
    assert result.getpixel((39, 23)) == source.getpixel((39, 23))
