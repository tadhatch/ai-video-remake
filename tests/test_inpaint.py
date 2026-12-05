import json
from dataclasses import replace
from io import BytesIO

import httpx
import pytest
import yaml
from PIL import Image

from app import inpaint, jobs
from app.cli import main
from app.comfy import ComfyClient
from app.config import load_settings
from app.masks import MaskProviderRegistry, MaskSource, ManualMaskProvider, acquire_mask, load_provider


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setenv('AI_PROJECTS_DIR', str(tmp_path / 'projects'))
    monkeypatch.setenv('AI_PROFILE', 'mac-dev')
    settings = load_settings(model='sdxl-photo-inpaint', inpainting=True)
    frame = tmp_path / 'source.png'
    image = Image.new('RGBA', (80, 40), (10, 20, 30, 201))
    image.putpixel((0, 0), (123, 57, 28, 0))
    image.save(frame)
    jobs.create_project(settings, 'repair', frame)
    mask = tmp_path / 'mask.png'
    return settings, frame, mask


def run_job(scene, **kwargs):
    settings, frame, mask = scene
    return inpaint.repair_job(settings.projects, 'repair', frame, ManualMaskProvider(), mask,
                              prompt='repair damage', **kwargs)


def test_empty_is_success_without_model_or_backend(scene, monkeypatch):
    settings, frame, mask = scene
    Image.new('L', (80, 40)).save(mask)
    original = frame.read_bytes()

    def unexpected(*args):
        pytest.fail('Skipped job must never select a model or contact ComfyUI')

    monkeypatch.setattr(inpaint, 'ComfyClient', unexpected)
    job = run_job(scene, load_inference=unexpected)
    result = yaml.safe_load((job / 'job.yaml').read_text())
    assert result['status'] == 'skipped'
    assert result['skip_reason'] == 'empty_mask'
    assert result['mask']['coverage_percentage'] == 0
    assert (job / 'image-000.png').read_bytes() == frame.read_bytes() == original
    assert inpaint.completion_statistics(settings.projects / 'repair') == {
        'successful': 1, 'total': 1, 'statuses': {'skipped': 1}}


def test_frame_timing_is_available_to_mask_provider_and_cache(scene):
    settings, frame, mask = scene
    Image.new('L', (80, 40)).save(mask)

    class TimingProvider(ManualMaskProvider):
        def cache_dependencies(self, source, mask_path):
            return {**super().cache_dependencies(source, mask_path),
                    'frame_index': source.frame_index, 'pts': source.pts,
                    'time_base': source.time_base}

        def acquire(self, source, mask_path):
            assert source.frame_index == 7
            assert source.time_base == (1, 90000)
            return super().acquire(source, mask_path)

    outcomes = []
    for pts in (3003, 3003, 6006):
        provenance = {'frame_index': 7, 'pts': pts, 'time_base': [1, 90000]}
        jobs.write_yaml(frame.with_suffix('.yaml'), provenance)
        job = inpaint.repair_job(settings.projects, 'repair', frame, TimingProvider(), mask)
        metadata = yaml.safe_load((job / 'job.yaml').read_text())
        assert metadata['frame_provenance'] == provenance
        outcomes.append(metadata['mask_cache']['status'])
    assert outcomes == ['miss', 'hit', 'miss']


@pytest.mark.parametrize('bad_mask,error', [
    ('dimensions', 'dimensions'),
    ('gray', 'black and white'),
    ('color', 'black and white'),
    ('alpha', 'opaque binary PNG'),
    ('corrupt', 'cannot identify'),
    ('missing', 'No such file'),
])
def test_invalid_masks(scene, bad_mask, error):
    settings, _, mask = scene
    if bad_mask == 'dimensions':
        Image.new('L', (81, 40)).save(mask)
    elif bad_mask == 'gray':
        Image.new('L', (80, 40), 127).save(mask)
    elif bad_mask == 'color':
        Image.new('RGB', (80, 40), (255, 0, 0)).save(mask)
    elif bad_mask == 'alpha':
        Image.new('RGBA', (80, 40)).save(mask)
    elif bad_mask == 'corrupt':
        mask.write_bytes(b'corrupt')
    with pytest.raises(RuntimeError, match=error):
        run_job(scene)
    record = next((settings.projects / 'repair/inpainting').glob('*/job.yaml'))
    metadata = yaml.safe_load(record.read_text())
    assert metadata['status'] == 'failed'
    assert metadata['mask']['status'] == 'invalid'


def test_registered_provider_and_review(scene, tmp_path):
    class ReviewProvider(ManualMaskProvider):
        name = 'review'
        version = '2'

        def acquire(self, source, mask_path):
            assert source.frame_index == 7
            return replace(super().acquire(source, mask_path), status='review_required', confidence=0.5)

    registry = MaskProviderRegistry()
    registry.register('review', ReviewProvider)
    with pytest.raises(ValueError, match='duplicate'):
        registry.register('review', ReviewProvider)
    file = tmp_path / 'mask_providers.yaml'
    file.write_text('default: review\nproviders:\n  review: {type: review}\n')
    provider = load_provider(config_dir=tmp_path, providers=registry)
    _, frame, mask = scene
    Image.new('1', (80, 40), 1).save(mask)
    source = MaskSource(frame, 'source', (80, 40), frame_index=7, pts=10, time_base=(1, 24))
    report, image = acquire_mask(provider, source, mask)
    assert report.status == 'review_required'
    assert report.provider == 'review' and report.version == '2'
    assert report.coverage_percentage == 100 and report.confidence == 0.5
    assert image.getpixel((0, 0)) == 255

    for config in ('[]', 'providers: []', 'default: absent\nproviders: {}',
                   'default: review\nproviders: {review: {type: unknown}}',
                   'default: review\nproviders: {review: {type: review, options: {bad: 1}}}'):
        file.write_text(config)
        with pytest.raises(ValueError):
            load_provider(config_dir=tmp_path, providers=registry)


def test_provider_failure_distinguished_from_invalid(scene):
    class FailingProvider(ManualMaskProvider):
        def acquire(self, source, mask_path):
            raise RuntimeError('detector failed')

    settings, frame, mask = scene
    with pytest.raises(RuntimeError, match='provider_failed: detector failed'):
        inpaint.repair_job(settings.projects, 'repair', frame, FailingProvider(), mask)
    record = next((settings.projects / 'repair/inpainting').glob('*/job.yaml'))
    assert yaml.safe_load(record.read_text())['mask']['status'] == 'provider_failed'


def make_regions(path):
    mask = Image.new('L', (80, 40))
    mask.paste(255, (7, 6, 22, 17))
    mask.paste(255, (53, 20, 72, 33))
    mask.save(path)
    return mask


def test_cli_mask_only_commands_need_no_model_config(scene, tmp_path, capsys):
    settings, frame, mask = scene
    make_regions(mask)
    (tmp_path / 'mask_providers.yaml').write_text('default: manual\nproviders: {manual: {type: manual}}\n')
    common = ['--frame', str(frame), '--mask', str(mask)]
    assert main(['--config-dir', str(tmp_path), 'validate-mask', *common]) == 0
    assert json.loads(capsys.readouterr().out)['coverage_percentage'] == 12.875
    for command in ('analyze-mask', 'preview-mask'):
        assert main(['--config-dir', str(tmp_path), command, 'repair', *common]) == 0
        job = settings.projects / 'repair/inpainting' / capsys.readouterr().out.strip().split('/')[-1]
        metadata = yaml.safe_load((job / 'job.yaml').read_text())
        assert metadata['status'] == 'analyzed'
        assert metadata['operation'] == 'analysis'
        assert (job / 'preview.png').exists() == (command == 'preview-mask')
    assert main(['--config-dir', str(tmp_path), 'inpaint-stats', 'repair']) == 0
    assert json.loads(capsys.readouterr().out)['total'] == 0


def test_masked_http_generation_preserves_all_outside_pixels(scene, monkeypatch):
    settings, frame, mask_path = scene
    mask = make_regions(mask_path)
    original = frame.read_bytes()
    generated = BytesIO()
    Image.new('RGB', (64, 64), (200, 170, 100)).save(generated, format='PNG')
    uploaded = []
    submitted = []

    def handler(request):
        if request.url.path == '/upload/image':
            uploaded.append(request.content)
            return httpx.Response(200, json={'name': f'upload-{len(uploaded)}.png'})
        if request.url.path == '/prompt':
            submitted.append(json.loads(request.content)['prompt'])
            return httpx.Response(200, json={'prompt_id': 'repair-id'})
        if request.url.path == '/history/repair-id':
            return httpx.Response(200, json={'repair-id': {'status': {'completed': True}, 'outputs': {
                '9': {'images': [{'filename': 'result.png', 'type': 'output'}]}}}})
        if request.url.path == '/view':
            return httpx.Response(200, content=generated.getvalue())
        raise AssertionError(request.url)

    monkeypatch.setattr(inpaint, 'ComfyClient', lambda url: ComfyClient(url, transport=httpx.MockTransport(handler)))
    job = run_job(scene, load_inference=lambda: settings, width=64, height=64, seed=0)
    assert len(uploaded) == 2
    assert submitted[0]['1']['inputs']['ckpt_name'] == 'juggernautXL_ragnarok.safetensors'
    assert submitted[0]['3']['inputs']['image'] == 'upload-2.png'
    assert submitted[0]['7']['inputs']['latent_image'] == ['11', 0]
    assert submitted[0]['11']['inputs']['mask'] == ['10', 0]
    assert frame.read_bytes() == original
    with Image.open(frame) as source, Image.open(job / 'image-000.png') as output:
        for y in range(source.height):
            for x in range(source.width):
                expected = (200, 170, 100, 201) if mask.getpixel((x, y)) else source.getpixel((x, y))
                assert output.getpixel((x, y)) == expected
    metadata = yaml.safe_load((job / 'job.yaml').read_text())
    assert metadata['status'] == 'completed'
    assert metadata['mask']['provider'] == 'manual'
    assert metadata['mask']['snapshot_sha256']
    assert metadata['parameters']['seed'] == 0
    assert metadata['inference_plan']['content_box'] == [0, 16, 64, 48]
    assert metadata['prompt_id'] == 'repair-id'
    assert yaml.safe_load((job / 'image-000.yaml').read_text()) == metadata


def test_output_checks_and_local_backend(scene):
    settings, _, mask = scene
    make_regions(mask)
    with pytest.raises(RuntimeError, match='local loopback'):
        run_job(scene, load_inference=lambda: replace(settings, comfy_url='https://example.com'))
    generated = BytesIO()
    Image.new('RGB', (16, 16)).save(generated, format='PNG')
    with pytest.raises(ValueError, match='inference dimensions'):
        inpaint.validate_backend_output(generated.getvalue(), (8, 8))
    source = Image.new('RGBA', (8, 8))
    changed = source.copy()
    changed.putpixel((0, 0), (255, 0, 0, 0))
    with pytest.raises(ValueError, match='outside'):
        inpaint.validate_output(source, Image.new('L', source.size), changed)


def test_review_job_records_candidate_and_blocks_inference(scene):
    class ReviewProvider(ManualMaskProvider):
        def acquire(self, source, mask_path):
            return replace(super().acquire(source, mask_path), status='review_required')

    settings, frame, mask = scene
    make_regions(mask)

    def unexpected():
        pytest.fail('Unapproved candidate must not select a model')

    job = inpaint.repair_job(settings.projects, 'repair', frame, ReviewProvider(), mask,
                              load_inference=unexpected, preview=True)
    metadata = yaml.safe_load((job / 'job.yaml').read_text())
    assert metadata['status'] == 'review_required'
    assert metadata['mask']['approved_mask'] is None
    assert (job / metadata['mask']['snapshot']).is_file()
    assert (job / metadata['preview']).is_file()
    assert metadata['outputs'] == []


@pytest.mark.parametrize('fail_second', [False, True])
def test_regional_requests_and_partial_failure(scene, monkeypatch, fail_second):
    from app.regions import RepairOptions

    settings, frame, mask_path = scene
    mask = make_regions(mask_path)
    original = frame.read_bytes()
    pending = []
    uploads = []

    def handler(request):
        if request.url.path == '/upload/image':
            uploads.append(request.content)
            return httpx.Response(200, json={'name': f'upload-{len(uploads)}.png'})
        if request.url.path == '/prompt':
            pending.append(json.loads(request.content)['prompt'])
            return httpx.Response(200, json={'prompt_id': str(len(pending))})
        if request.url.path.startswith('/history/'):
            prompt = request.url.path.rsplit('/', 1)[-1]
            return httpx.Response(200, json={prompt: {'status': {'completed': True}, 'outputs': {
                '9': {'images': [{'filename': f'{prompt}.png', 'type': 'output'}]}}}})
        if request.url.path == '/view':
            index = int(request.url.params['filename'].split('.')[0])
            if fail_second and index == 2:
                return httpx.Response(500)
            dimensions = (24, 24) if index == 1 else (32, 24)
            generated = BytesIO()
            Image.new('RGB', dimensions, (220, index * 50, 200)).save(generated, format='PNG')
            return httpx.Response(200, content=generated.getvalue())
        raise AssertionError(request.url)

    monkeypatch.setattr(inpaint, 'ComfyClient',
                        lambda url: ComfyClient(url, transport=httpx.MockTransport(handler)))
    options = RepairOptions(strategy='regional', context_padding=3, group_gap=4, feather_radius=2)
    kwargs = dict(load_inference=lambda: settings, width=64, height=64, seed=42, options=options)
    if fail_second:
        with pytest.raises(RuntimeError, match='500'):
            run_job(scene, **kwargs)
        job = next((settings.projects / 'repair/inpainting').iterdir())
    else:
        job = run_job(scene, **kwargs)
    metadata = yaml.safe_load((job / 'job.yaml').read_text())
    assert metadata['region_plan']['inference_requests'] == 2
    assert metadata['region_plan']['estimated_inference_pixels'] == 24 * (24 + 32)
    assert metadata['feathering']['radius_pixels'] == 2
    assert metadata['requests'][0]['status'] == 'completed'
    assert metadata['requests'][0]['prompt_id'] == '1'
    assert metadata['requests'][1]['prompt_id'] == '2'
    assert frame.read_bytes() == original
    if fail_second:
        assert metadata['status'] == metadata['requests'][1]['status'] == 'failed'
        assert not (job / 'image-000.png').exists()
    else:
        assert metadata['status'] == metadata['requests'][1]['status'] == 'completed'
        with Image.open(frame) as source, Image.open(job / 'image-000.png') as output:
            inpaint.validate_output(source, mask, output)
            assert output.size == (80, 40)
            assert output.getpixel((12, 11)) != source.getpixel((12, 11))
            assert output.getpixel((60, 26)) != source.getpixel((60, 26))
        assert metadata['outside_mask_verified']


def test_inference_parameters_do_not_invalidate_cache(scene):
    _, _, path = scene
    Image.new('L', (80, 40)).save(path)
    first = run_job(scene, width=64, height=64, strength=0.4, cfg=3.0, sampler='euler',
                    scheduler='normal', seed=32, steps=21, negative_prompt='a')
    second = run_job(scene, width=256, height=256, strength=0.9, cfg=7.0, sampler='heun',
                     scheduler='karras', seed=54, steps=7, negative_prompt='b')
    before, after = (yaml.safe_load((job / 'job.yaml').read_text())['mask_cache']
                     for job in (first, second))
    assert before['status'] == 'miss'
    assert after == {'status': 'hit', 'key': before['key']}


def test_planning_preview_and_cache_cli(scene, capsys):
    settings, frame, mask = scene
    make_regions(mask)
    assert main(['preview-mask', 'repair', '--frame', str(frame), '--mask', str(mask), '--plan',
                 '--strategy', 'regional', '--group-gap', '0', '--width', '64', '--height', '64']) == 0
    job = next((settings.projects / 'repair/inpainting').iterdir())
    assert (job / 'preview.png').is_file() and (job / 'plan-preview.png').is_file()
    assert yaml.safe_load((job / 'job.yaml').read_text())['region_plan']['inference_requests'] == 2
    capsys.readouterr()
    assert main(['mask-cache', 'inspect']) == 0
    assert json.loads(capsys.readouterr().out)['entries'] == 1
    assert main(['mask-cache', 'clear']) == 0
    assert json.loads(capsys.readouterr().out)['removed'] == 1


def test_nonempty_cache_reused_with_different_model_and_generation_options(scene, monkeypatch):
    settings, frame, mask_path = scene
    make_regions(mask_path)

    def infer(runtime, parameters, paths, job, metadata, request, timeout):
        with Image.open(paths[0]) as canvas:
            buffer = BytesIO()
            canvas.save(buffer, format='PNG')
        return buffer.getvalue()

    monkeypatch.setattr(inpaint, 'infer_image', infer)
    first = run_job(scene, load_inference=lambda: settings, seed=11, width=64, height=64)
    alternate = load_settings(model='sdxl-inpaint', inpainting=True)
    second = inpaint.repair_job(settings.projects, 'repair', frame, ManualMaskProvider(), mask_path,
                                load_inference=lambda: alternate, prompt='different prompt',
                                negative_prompt='different negative', seed=19, width=128, height=128,
                                sampler='heun', scheduler='karras', steps=9, cfg=2, strength=0.3)
    before, after = (yaml.safe_load((job / 'job.yaml').read_text()) for job in (first, second))
    assert before['parameters']['checkpoint'] != after['parameters']['checkpoint']
    assert before['mask_cache']['status'] == 'miss'
    assert after['mask_cache'] == {'status': 'hit', 'key': before['mask_cache']['key']}
    assert after['status'] == 'completed'
