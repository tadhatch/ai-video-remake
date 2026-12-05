import json
import math
import re
from pathlib import Path

import pytest
import yaml
from PIL import Image, ImageDraw

from app import benchmark, inpaint, jobs
from app.benchmark_report import generate_report, quality_metrics
from app.cli import main as cli_main
from app.config import load_settings
from app.masks import ManualMaskProvider, load_provider
from app.regions import DimensionLimits, RepairOptions, plan_regions

CONFIG_PATH = Path(__file__).resolve().parents[1] / 'config' / 'regional-benchmark.yaml'


def test_regional_target_preserves_content_ratio_and_respects_caps():
    mask = Image.new('L', (240, 100))
    ImageDraw.Draw(mask).polygon([(0, 1), (71, 1), (63, 9), (20, 18), (0, 13)], fill=255)
    limits = DimensionLimits(16, 32)
    options = dict(strategy='regional', context_padding=0)
    _, [native] = plan_regions(mask, 512, 512, RepairOptions(**options), limits)
    _, [target] = plan_regions(mask, 512, 512, RepairOptions(**options, regional_min_edge=256), limits)
    _, [capped] = plan_regions(mask, 192, 96, RepairOptions(**options, regional_min_edge=768), limits)
    _, [full] = plan_regions(mask, 512, 512, RepairOptions(regional_min_edge=768), limits)
    assert native.crop == target.crop == capped.crop == (0, 1, 72, 19)
    assert native.canvas.size == (80, 32)
    assert target.canvas.size == (256, 64)
    assert target.canvas.content_box == (0, 0, 256, 64)
    assert capped.canvas.size == (192, 48)
    assert full.canvas.size == (512, 512)
    empty = Image.new('L', mask.size)
    assert plan_regions(empty, 512, 512, RepairOptions(**options, regional_min_edge=256)) == ([], [])


def test_regional_upscaling_maps_source_coordinates(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('AI_PROJECTS_DIR', str(tmp_path))
    settings = load_settings(model='sdxl-photo-inpaint', inpainting=True)
    frame, mask_path = tmp_path / 'frame.png', tmp_path / 'mask.png'
    source = Image.new('RGBA', (75, 40), (20, 30, 40, 150))
    source.save(frame)
    mask = Image.new('L', source.size)
    ImageDraw.Draw(mask).polygon([(0, 10), (14, 8), (21, 12), (14, 18), (0, 16)], fill=255)
    mask.save(mask_path)
    jobs.create_project(settings, 'test', frame)
    assert cli_main(['--model', 'sdxl-photo-inpaint', 'analyze-mask', 'test', '--frame', str(frame),
                     '--mask', str(mask_path), '--strategy', 'regional', '--context-padding', '2',
                     '--regional-min-edge', '128']) == 0
    analysis = Path(capsys.readouterr().out.strip())
    metadata = yaml.safe_load((analysis / 'job.yaml').read_text())
    assert metadata['region_plan']['regions'][0]['width'] == 128

    def generated(runtime, parameters, input_paths, *args):
        from io import BytesIO
        width, height = parameters['width'], parameters['height']
        assert width == 128 and height < width
        with Image.open(input_paths[1]) as uploaded:
            assert uploaded.size == (width, height) and uploaded.getbbox()
        stream = BytesIO()
        Image.new('RGB', (width, height), (180, 90, 60)).save(stream, format='PNG')
        return stream.getvalue()

    monkeypatch.setattr(inpaint, 'infer_image', generated)
    job = inpaint.repair_job(tmp_path, 'test', frame, ManualMaskProvider(), mask_path,
                             load_inference=lambda: settings, prompt='repair', width=256, height=256,
                             options=RepairOptions(strategy='regional', regional_min_edge=128,
                                                   context_padding=2))
    with Image.open(job / 'image-000.png') as output:
        inpaint.validate_output(source, mask, output)
        assert output.getpixel((3, 12)) == (180, 90, 60, 150)
        assert output.size == source.size


def test_benchmark_config_stages_and_invalid_values(tmp_path):
    quick = benchmark.read_config(CONFIG_PATH, 'quick')
    extended = benchmark.read_config(CONFIG_PATH, 'extended')
    assert len(list(benchmark.variants(quick, 'brick'))) == 8
    assert len(list(benchmark.variants(quick, 'landscape'))) == 1
    variants = list(benchmark.variants(extended, 'brick'))
    assert len(variants) == 15
    assert all(sum(values[key] != extended['baseline'][key] for key in benchmark.SWEEPS) == 1
               for _, values in variants[1:])
    invalid = yaml.safe_load(CONFIG_PATH.read_text())
    invalid['quick']['sweeps']['regional_min_edge'] = [False]
    path = tmp_path / 'invalid.yaml'
    jobs.write_yaml(path, invalid)
    with pytest.raises(ValueError, match='nonnegative integer'):
        benchmark.read_config(path, 'quick')


def test_quality_metrics_for_known_repair():
    mask = Image.new('L', (4, 4))
    mask.paste(255, (1, 1, 3, 3))
    reference = Image.new('RGB', mask.size, (100,) * 3)
    damaged = reference.copy()
    damaged.paste((0,) * 3, mask=mask)
    output = reference.copy()
    output.paste((90,) * 3, mask=mask)
    output.putpixel((0, 0), (99, 100, 100))
    metrics = quality_metrics(reference, damaged, output, mask)
    assert metrics['mae'] == metrics['boundary_mae'] == 10
    assert metrics['psnr_db'] == pytest.approx(20 * math.log10(255 / 10))
    assert 0 < metrics['ssim'] < 1
    assert metrics['outside_changed_pixels'] == metrics['outside_max_channel_delta'] == 1
    ideal = quality_metrics(reference, damaged, reference, mask)
    assert ideal['mae'] == ideal['outside_changed_pixels'] == 0
    assert ideal['ssim'] == 1 and ideal['psnr_db'] == '∞'


def test_resume_retains_successes_failures_and_generates_self_contained_report(tmp_path, monkeypatch):
    monkeypatch.setenv('AI_PROJECTS_DIR', str(tmp_path))
    runtime = load_settings(model='sdxl-photo-inpaint', inpainting=True)
    provider = load_provider()
    project = tmp_path / 'pvrs'
    directory = project / 'benchmarks' / 'test'
    config = benchmark.read_config(CONFIG_PATH, 'quick')
    config.update(fixtures=['brick'], sweeps={'regional_min_edge': [0]})
    cases = benchmark.build_plan(directory, config, runtime)
    path, manifest = benchmark.manifest_for(directory, cases, runtime, provider, config, 'quick')
    calls = []

    def fake_repair(projects, name, frame, provider, mask, *, on_job_created, **kwargs):
        calls.append(kwargs['options'].regional_min_edge)
        job = project / 'inpainting' / str(len(calls))
        job.mkdir(parents=True)
        on_job_created(job)
        if len(calls) == 2:
            jobs.write_yaml(job / 'job.yaml', {'status': 'failed'})
            raise RuntimeError('mock failure')
        Image.open(frame).save(job / 'image-000.png')
        jobs.write_yaml(job / 'job.yaml', {'status': 'completed', 'outside_mask_verified': True,
                                          'elapsed_seconds': 2.3, 'mask_cache': {'status': 'hit'},
                                          'requests': [{'prompt_id': 'id', 'elapsed_seconds': 2.1}]})
        return job

    monkeypatch.setattr(benchmark, 'repair_job', fake_repair)
    assert benchmark.run_cases(path, manifest, runtime, project, provider, cold_start=True)
    path, manifest = benchmark.manifest_for(directory, cases, runtime, provider, config, 'quick')
    assert not benchmark.run_cases(path, manifest, runtime, project, provider)
    assert calls == [384, 0, 0]
    first, second = manifest['results'].values()
    assert len(first) == 1 and first[0]['timing'] == 'cold-start'
    assert [attempt['status'] for attempt in second] == ['failed', 'completed']
    assert second[0]['timing'] == 'warm sequence'
    report = generate_report(directory, project, manifest)
    html = report.read_text()
    encoded = re.search(r'<script type="application/json" id="assets">(.*?)</script>', html)[1]
    assets = json.loads(encoded)
    assert len(assets) >= 5 and all(data.startswith('data:image/png;base64,') for data in assets.values())
    assert 'Resolution contact sheet' in html
    assert 'Outside-mask verification passed' in html
    assert 'Before and after divider' in html
    assert 'Boundary gradient MAE' in html
    assert 'mock failure' in html
    assert 'http://' not in html and 'https://' not in html
    with pytest.raises(ValueError, match='inputs changed'):
        benchmark.manifest_for(directory, cases, runtime, provider, {**config, 'seed': 124}, 'quick')


def test_interruption_records_attempt_and_retries(tmp_path, monkeypatch):
    monkeypatch.setenv('AI_PROJECTS_DIR', str(tmp_path))
    runtime = load_settings(model='sdxl-photo-inpaint', inpainting=True)
    provider = load_provider()
    project = tmp_path / 'pvrs'
    directory = project / 'benchmarks' / 'interruption'
    config = benchmark.read_config(CONFIG_PATH, 'quick')
    config.update(fixtures=['brick'], sweeps={})
    cases = benchmark.build_plan(directory, config, runtime)
    path, manifest = benchmark.manifest_for(directory, cases, runtime, provider, config, 'quick')

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(benchmark, 'repair_job', interrupted)
    with pytest.raises(KeyboardInterrupt):
        benchmark.run_cases(path, manifest, runtime, project, provider)
    manifest = yaml.safe_load(path.read_text())
    assert manifest['results'][cases[0]['id']][0]['status'] == 'interrupted'

    def repaired(projects, name, frame, provider, mask, *, on_job_created, **kwargs):
        job = project / 'inpainting' / 'retry'
        job.mkdir(parents=True)
        on_job_created(job)
        with Image.open(frame) as image:
            image.save(job / 'image-000.png')
        jobs.write_yaml(job / 'job.yaml', {'status': 'completed', 'outside_mask_verified': True})

    monkeypatch.setattr(benchmark, 'repair_job', repaired)
    assert not benchmark.run_cases(path, manifest, runtime, project, provider)
    assert [attempt['status'] for attempt in manifest['results'][cases[0]['id']]] == [
        'interrupted', 'completed']
