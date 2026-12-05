import hashlib
from io import BytesIO
import json

import httpx
from PIL import Image, ImageDraw
import pytest
import yaml

from app import inpaint, jobs
from app.benchmark_report import generate_report
from app.comfy import ComfyClient
from app.config import load_settings
from app.inpaint_comparison import MODELS, build_cases, has_headroom, loading_times, main
from app.masks import ManualMaskProvider
from app.regions import RepairOptions


def model_schemas(runtime):
    return {'CheckpointLoaderSimple': (
                {'ckpt_name': [[runtime.model['checkpoint']]]}, ['MODEL', 'CLIP', 'VAE']),
            'UNETLoader': (
                {'unet_name': [[runtime.model['diffusion_model']['filename']]],
                 'weight_dtype': [['default']]}, ['MODEL']),
            'InpaintModelConditioning': (
                {'positive': ['CONDITIONING'], 'negative': ['CONDITIONING'], 'vae': ['VAE'],
                 'pixels': ['IMAGE'], 'mask': ['MASK'], 'noise_mask': ['BOOLEAN']},
                ['CONDITIONING', 'CONDITIONING', 'LATENT'])}


def test_dedicated_profile_and_workflow_keep_defaults():
    runtime = load_settings('mac-dev', MODELS['dedicated'], inpainting=True)
    default = load_settings('mac-dev', inpainting=True)
    assert default.model_name == 'sdxl-inpaint'
    assert load_settings('mac-dev').model_name == 'sdxl-dev'
    params = jobs.generation_parameters(runtime, 'repair', 42, 60, {})
    graph = inpaint.render_inpaint_workflow(runtime, dict(params, image='source.png', mask='mask.png',
                                                        output_prefix='repair'))
    assert graph['11']['class_type'] == 'InpaintModelConditioning'
    assert graph['11']['inputs']['vae'] == ['1', 2]
    assert graph['11']['inputs']['mask'] == ['10', 0]
    assert graph['11']['inputs']['noise_mask'] is True
    assert graph['4']['inputs']['clip'] == ['1', 1]
    assert graph['8']['inputs']['vae'] == ['1', 2]
    assert graph['7']['inputs']['model'] == ['12', 0]
    assert graph['7']['inputs']['positive'] == ['11', 0]
    assert graph['7']['inputs']['negative'] == ['11', 1]
    assert graph['7']['inputs']['latent_image'] == ['11', 2]
    roles = inpaint.model_components(runtime.model)
    assert roles['diffusion_model']['size_bytes'] == 5135178560
    assert len(roles['diffusion_model']['sha256']) == 64
    assert roles['text_encoder_clip_l'] == roles['text_encoder_openclip_big_g'] == roles['vae']
    assert roles['vae']['filename'] == 'juggernautXL_ragnarok.safetensors'


@pytest.mark.parametrize('valid_schema', [True, False])
def test_dedicated_regional_job_and_backend_preflight(tmp_path, monkeypatch, valid_schema):
    monkeypatch.setenv('AI_PROJECTS_DIR', str(tmp_path))
    runtime = load_settings('mac-dev', MODELS['dedicated'], inpainting=True)
    frame, supplied_mask = tmp_path / 'source.png', tmp_path / 'mask.png'
    source = Image.new('RGBA', (80, 64), (42, 91, 123, 220))
    source.save(frame)
    original = frame.read_bytes()
    mask = Image.new('L', source.size)
    ImageDraw.Draw(mask).polygon([(0, 2), (9, 1), (12, 7), (5, 14), (0, 13)], fill=255)
    mask.save(supplied_mask)
    jobs.create_project(runtime, 'repair', frame)
    schemas = model_schemas(runtime)
    if not valid_schema:
        schemas['InpaintModelConditioning'][0].pop('noise_mask')
    calls = []
    generated = BytesIO()
    Image.new('RGB', (64, 64), (150, 120, 50)).save(generated, format='PNG')

    def handler(request):
        path = request.url.path
        calls.append(path)
        if path.startswith('/object_info/'):
            name = path.rsplit('/', 1)[1]
            inputs, outputs = schemas[name]
            return httpx.Response(200, json={name: {'input': {'required': inputs}, 'output': outputs}})
        if path == '/upload/image':
            return httpx.Response(200, json={'name': 'uploaded.png'})
        if path == '/prompt':
            graph = json.loads(request.content)['prompt']
            assert graph['7']['inputs']['model'] == ['12', 0]
            return httpx.Response(200, json={'prompt_id': 'dedicated'})
        if path == '/history/dedicated':
            return httpx.Response(200, json={'dedicated': {'status': {'completed': True}, 'outputs': {
                '9': {'images': [{'filename': 'output.png', 'type': 'output'}]},
            }}})
        if path == '/view':
            return httpx.Response(200, content=generated.getvalue())
        raise AssertionError(path)

    monkeypatch.setattr(inpaint, 'ComfyClient',
                        lambda url: ComfyClient(url, transport=httpx.MockTransport(handler)))

    def run():
        return inpaint.repair_job(runtime.projects, 'repair', frame, ManualMaskProvider(), supplied_mask,
                                  load_inference=lambda: runtime, width=128, height=128, prompt='repair',
                                  options=RepairOptions(strategy='regional', context_padding=0,
                                                        regional_min_edge=64))

    if not valid_schema:
        with pytest.raises(RuntimeError, match='incompatible InpaintModelConditioning'):
            run()
        assert all(path.startswith('/object_info/') for path in calls)
        return
    job = run()
    metadata = yaml.safe_load((job / 'job.yaml').read_text())
    assert metadata['backend_schema_verified']
    assert metadata['model_components'] == inpaint.model_components(runtime.model)
    assert metadata['outside_mask_verified']
    assert frame.read_bytes() == original
    with Image.open(job / 'image-000.png') as output:
        inpaint.validate_output(source, mask, output)
        assert output.getpixel((4, 5)) == (150, 120, 50, 220)

    Image.new('L', source.size).save(supplied_mask)
    calls.clear()
    job = run()
    assert yaml.safe_load((job / 'job.yaml').read_text())['status'] == 'skipped'
    assert not calls and (job / 'image-000.png').read_bytes() == original


def test_comparison_uses_identical_saved_inputs_and_pairs_reports(tmp_path, monkeypatch):
    monkeypatch.setenv('AI_PROJECTS_DIR', str(tmp_path))
    project = tmp_path / 'pvrs'
    for name, location in [('brick', 'quality-mps'), ('landscape', 'landscape-mps')]:
        directory = project / 'benchmarks' / location
        directory.mkdir(parents=True)
        mask = Image.new('L', (32, 32))
        ImageDraw.Draw(mask).polygon([(2, 2), (5, 2), (9, 8), (2, 9)], fill=255)
        for kind in ('reference', 'damaged'):
            Image.new('RGB', mask.size, 'brown').save(directory / f'{kind}.png')
        mask.save(directory / 'mask.png')
        files = {kind: f'{kind}.png' for kind in ('reference', 'damaged', 'mask')}
        jobs.write_yaml(directory / 'benchmark.yaml', {
            'cases': [{'fixture': name, 'fixtures': files, 'settings': {'prompt': name}}],
            'fixture_hashes': {file: hashlib.sha256((directory / file).read_bytes()).hexdigest()
                               for file in files.values()},
        })
    destination = project / 'benchmarks' / 'comparison'
    runtimes = {arm: load_settings('mac-dev', model, inpainting=True) for arm, model in MODELS.items()}
    cases = build_cases(project, destination, runtimes, 384, cold_pair=True)
    assert len(cases) == 6
    for pair in (cases[0:2], cases[2:4], cases[4:6]):
        first, second = pair
        assert first['arm'] != second['arm']
        assert first['settings'] == second['settings']
        assert first['plan'] == second['plan'] and first['fixtures'] == second['fixtures']
    results = {}
    for case in cases:
        job = project / case['id']
        job.mkdir()
        with Image.open(destination / case['fixtures']['reference']) as image:
            image.save(job / 'image-000.png')
        jobs.write_yaml(job / 'job.yaml', {'outside_mask_verified': True, 'elapsed_seconds': 0.2})
        results[case['id']] = [{'status': 'completed', 'job': job.name}]
    report = generate_report(destination, project, {'profile': 'mac-dev', 'model': 'paired', 'mode': 'paired',
                                                   'cases': cases, 'results': results})
    html = report.read_text()
    assert '384 px matched workflow comparison' in html
    assert 'Juggernaut XL latent mask' in html and 'SDXL dedicated inpainting' in html
    assert 'edge and geometry' in html and 'Model components' in html
    jobs.write_yaml(project / 'project.yaml', {'name': 'pvrs'})
    checkpoint = tmp_path / 'juggernautXL_ragnarok.safetensors'
    checkpoint.write_bytes(b'mock checkpoint')
    assert main(['--project', 'pvrs', '--name', 'plan']) == 0
    assert main(['--project', 'pvrs', '--name', 'plan', '--checkpoint-file', str(checkpoint)]) == 0
    saved = yaml.safe_load((project / 'benchmarks/plan/benchmark.yaml').read_text())
    assert saved['cases'][0]['model_components']['vae']['sha256'] == hashlib.sha256(
        checkpoint.read_bytes()).hexdigest()


def test_resolution_scaling_requires_measured_headroom():
    memory = {'minimum_system_free_pct': 35, 'swap_start_mib': 500, 'swap_peak_mib': 510}
    manifest = {'cases': [{'id': 'brick', 'arm': 'latent', 'values': {'regional_min_edge': 384}}],
                'results': {'brick': [{'status': 'completed', 'memory': memory}]}}
    assert has_headroom(manifest, 'latent')
    assert not has_headroom(manifest, 'dedicated')
    memory['swap_peak_mib'] = 1500
    assert not has_headroom(manifest, 'latent')
    memory.update(swap_peak_mib=510, minimum_system_free_pct=18)
    assert not has_headroom(manifest, 'latent')


def test_loading_measurement_excludes_offload_and_late_progress(tmp_path):
    log = tmp_path / 'backend.log'
    log.write_text('1.0 got prompt\n2.0 Requested to load SDXL\n3.0 Unloaded partially\n'
                   '5.0 loaded completely\n6.0 0%|\n8.0 100%|\n'
                   '10.0 got prompt\n11.0 100%|\n')
    assert loading_times(log, 0) == {'backend_prompt_setup_seconds': [5.0],
                                    'logged_weight_load_seconds': [3.0], 'load_events': 1}
    assert loading_times(log, 0, since=9)['load_events'] == 0
