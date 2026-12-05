
from PIL import Image, ImageDraw
import pytest
import yaml

pytest.importorskip('cv2')
pytest.importorskip('numpy')

from app.cli import main
from app.inpaint import validate_output
from app.postprocess import DEFAULTS, lab, load_methods, publish, read_job, run_method, sha, verify_variant

import numpy as np


@pytest.fixture
def pictures():
    mask = Image.new('L', (40, 32))
    ImageDraw.Draw(mask).rectangle((6, 6, 26, 24), fill=255)
    source = Image.new('RGB', mask.size, (130, 140, 150))
    source.paste((240, 20, 80), mask=mask)
    baseline = Image.new('RGB', mask.size, (130, 140, 150))
    baseline.paste((65, 85, 115), mask=mask)
    return source, baseline, mask


def test_configuration_and_selection(tmp_path):
    config = tmp_path/'postprocessing.yaml'
    config.write_text('methods:\n  color-chroma: {strength: 0.2}\n')
    assert set(load_methods(config)) == set(DEFAULTS)
    assert load_methods(config, ['color-chroma']) == {
        'color-chroma': {**DEFAULTS['color-chroma'], 'strength': 0.2}}
    with pytest.raises(ValueError, match='Unknown'):
        load_methods(config, ['unsupported'])
    config.write_text('methods:\n  poisson: {iterations: 0}\n')
    with pytest.raises(ValueError, match='iterations'):
        load_methods(config)


@pytest.mark.parametrize('method', DEFAULTS)
def test_exact_rgb_alpha_and_empty_bypass(method, pictures):
    source, baseline, mask = pictures
    source, baseline = source.convert('RGBA'), baseline.convert('RGBA')
    alpha = Image.linear_gradient('L').resize(source.size)
    source.putalpha(alpha)
    baseline.putalpha(alpha)
    output, _ = run_method(method, source, baseline, mask)
    validate_output(source, mask, output)
    assert output.getchannel('A').tobytes() == alpha.tobytes()
    assert output.tobytes() != baseline.tobytes()
    empty_output, info = run_method(method, baseline, baseline, Image.new('L', source.size))
    assert empty_output.tobytes() == baseline.tobytes()
    assert info['state'] == 'empty-mask'


@pytest.mark.parametrize('method,axes', [('color-luma', [0]), ('color-chroma', [1, 2])])
def test_color_only_adjusts_selected_lab_channels(method, axes, pictures):
    source, baseline, mask = pictures
    adjusted, details = run_method(method, source, baseline, mask)
    known, before, after = [lab(np.asarray(image)) for image in (source, baseline, adjusted)]
    assert np.linalg.norm(known[0, 0, axes]-after[16, 16, axes]) < np.linalg.norm(
        known[0, 0, axes]-before[16, 16, axes])
    unused = sorted(set(range(3))-set(axes))
    assert details['lab_shift'][unused[0]] == 0
    assert np.max(np.abs(after[16, 16, unused]-before[16, 16, unused])) < .6


@pytest.mark.parametrize('method', DEFAULTS)
def test_trusted_neighbors_and_boundary(method, pictures):
    source, baseline, mask = pictures
    output, details = run_method(method, source, baseline, mask)
    changed_damage = source.copy()
    changed_damage.paste((5, 200, 211), mask=mask)
    alternate, _ = run_method(method, changed_damage, baseline, mask)
    assert (output.tobytes() == alternate.tobytes()) == (method != 'feather')
    if method in ('edge-blend', 'poisson'):
        target = np.asarray(source.getpixel((5, 16)), float)
        assert np.linalg.norm(output.getpixel((6, 16))-target) < np.linalg.norm(
            baseline.getpixel((6, 16))-target)
    if method == 'poisson':
        assert details['interior_pixels'] and details['iterations_used'] > 0
        assert output.getpixel((16, 16)) != baseline.getpixel((16, 16))
    if method == 'edge-blend':
        assert np.max(np.abs(np.array(output.getpixel((16, 16)), int)-baseline.getpixel((16, 16)))) <= 1


def test_insufficient_and_invalid_mask(pictures):
    source, baseline, _ = pictures
    full = Image.new('L', source.size, 255)
    for method in ('color-luma', 'color-chroma', 'edge-blend', 'poisson'):
        output, details = run_method(method, source, baseline, full)
        assert details['state'] == 'insufficient-context'
        assert output.tobytes() == baseline.tobytes()
    full.putpixel((0, 0), 128)
    with pytest.raises(ValueError, match='binary mask'):
        run_method('poisson', source, baseline, full)


def write_job(job, source, baseline, mask, status):
    root = job.parent
    source_file = root/'source.png'
    job.mkdir(parents=True)
    source.save(source_file)
    baseline.save(job/'image-000.png')
    mask.save(job/'mask.png')
    (job/'job.yaml').write_text(yaml.safe_dump({
        'status': status, 'outside_mask_verified': True, 'input_frame': str(source_file),
        'input_sha256': sha(source_file.read_bytes()),
        'mask': {'snapshot_sha256': sha((job/'mask.png').read_bytes())}}))
    return source_file


def test_publish_provenance_immutability_and_tampering(tmp_path, pictures):
    job = tmp_path/'job'
    source = write_job(job, *pictures, 'completed')
    protected = [source, job/'job.yaml', job/'mask.png', job/'image-000.png']
    original = [path.read_bytes() for path in protected]
    inputs = read_job(job)
    result = publish(inputs, 'suite', 'poisson', {})
    receipt, output, path = verify_variant(inputs, 'suite/poisson')
    assert receipt['output_sha256'] == sha(output.read_bytes())
    assert receipt['inputs'] == inputs.hashes
    assert receipt['processing_seconds'] > 0 and receipt['outside_mask_verified']
    before = path.read_bytes()
    assert publish(inputs, 'suite', 'poisson', {})['reused']
    assert result['receipt'] == str(path) and path.read_bytes() == before
    with pytest.raises(ValueError, match='new suite'):
        publish(inputs, 'suite', 'poisson', {'strength': .4})
    assert [file.read_bytes() for file in protected] == original
    with pytest.raises(ValueError, match='baseline'):
        read_job(job, 'a'*64)
    output.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='identity'):
        verify_variant(inputs, 'suite/poisson')


def test_empty_job_and_explicit_disable(tmp_path, pictures, capsys):
    source, _, mask = pictures
    job = tmp_path/'empty'
    write_job(job, source, source, Image.new('L', mask.size), 'skipped')
    assert publish(read_job(job), 'suite', 'poisson', {})['state'] == 'empty-mask'
    assert not (job/'postprocess').exists()
    assert main(['postprocess-job', 'pvrs', 'unused', '--disable']) == 0
    assert 'disabled' in capsys.readouterr().out
