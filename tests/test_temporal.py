import json
import runpy
import shutil
from fractions import Fraction
from pathlib import Path

import pytest

cv2 = pytest.importorskip('cv2')
np = pytest.importorskip('numpy')

from app import inpaint
from app.cli import main
from app.jobs import write_yaml
from app.temporal_metrics import MotionOptions, Sample, measure_pair
from app.video_media import digest

FIXTURES = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/temporal-acceptance.py'))


def textured(size=(96, 128)):
    rng = np.random.default_rng(17)
    return cv2.GaussianBlur(rng.integers(30, 210, (*size, 3), dtype=np.uint8), (3, 3), 0)


def sample(index, pts, truth, output=None, mask=None):
    return Sample(index, Fraction(pts), output is not None, truth, output if output is not None else truth,
                  mask if mask is not None else np.zeros(truth.shape[:2], bool), truth)


def test_color_luminance_geometry_and_vfr_intervals():
    truth = textured()
    mask = np.zeros(truth.shape[:2], bool)
    mask[25:66, 36:84] = True
    truth[25:66, 57:62] = [250, 250, 250]
    flicker = truth.copy()
    flicker[mask] = [220, 26, 82]
    flickered = sample(1, '4/25', truth, flicker, mask)
    record, _ = measure_pair(sample(0, '2/25', truth), flickered, MotionOptions(flow=False))
    assert record['interval'] == '2/25'
    assert record['raw']['local_color_discontinuity'] > 35
    assert record['raw']['local_luminance_discontinuity'] > 3
    assert record['raw']['boundary_edge_error'] > 1
    assert record['raw']['original_frame_difference'] == 0
    assert record['score_per_second'] == pytest.approx(record['score'] / 0.08, rel=1e-4)
    shifted = truth.copy()
    shifted[mask] = np.roll(truth, 7, axis=1)[mask]
    geometry, _ = measure_pair(sample(1, '4/25', truth, truth, mask),
                               sample(2, '7/25', truth, shifted, mask), MotionOptions(flow=False))
    assert geometry['interval'] == '3/25'
    assert geometry['transition'] == 'repaired to repaired'
    assert geometry['raw']['local_edge_discontinuity'] > 3
    assert geometry['spatial_current']['assembled_masked_mae'] > 0


def test_motion_compensation_reduces_static_error_moving_with_subject():
    base = textured()
    mask = np.zeros(base.shape[:2], bool)
    mask[25:65, 32:70] = True
    edited = base.copy()
    edited[mask] = np.minimum(edited[mask].astype(np.int16)+40, 255)
    matrix = np.float32([[1, 0, 7], [0, 1, 0]])
    move = lambda frame: cv2.warpAffine(frame, matrix, base.shape[1::-1], borderMode=cv2.BORDER_REFLECT)
    before = sample(0, 0, base, edited, mask)
    after = sample(1, '1/12', move(base), move(edited), move(mask.astype(np.uint8)).astype(bool))
    record, picture = measure_pair(before, after, MotionOptions())
    assert not record['scene_cut']
    assert record['compensated']['assembled_frame_difference'] < record['raw']['assembled_frame_difference'] * .35
    assert record['compensated']['masked_rgb_error'] < record['raw']['masked_rgb_error'] * .3
    assert record['confidence']['local_reliable_fraction'] > 0.7
    assert record['confidence']['out_of_view_fraction'] > 0
    assert picture['motion_heat'] is not None


def test_scene_cut_and_low_texture_are_explicit():
    first = np.full((64, 80, 3), (20, 45, 185), np.uint8)
    second = np.full_like(first, (208, 60, 32))
    mask = np.ones(first.shape[:2], np.bool_)
    cut, image = measure_pair(sample(0, 0, first), sample(1, '1/10', second, second, mask), MotionOptions())
    assert cut['scene_cut'] and cut['score'] is None and image is None
    gentle = first + 5
    record, _ = measure_pair(sample(0, 0, first), sample(1, '1/10', gentle, gentle, mask), MotionOptions())
    assert not record['scene_cut'] and record['score'] == 0
    assert record['confidence']['local_reliable_fraction'] == 0
    assert record['confidence']['low_texture_fraction'] == 1
    assert record['score_basis'].startswith('raw fallback')


@pytest.mark.skipif(not (shutil.which('ffmpeg') and shutil.which('ffprobe')), reason='FFmpeg required')
def test_controls_report_matches_injected_events_and_remains_read_only(tmp_path, monkeypatch, capsys):
    projects = tmp_path/'projects'
    project = projects/'pvrs'
    project.mkdir(parents=True)
    monkeypatch.setenv('AI_PROJECTS_DIR', str(projects))
    monkeypatch.setattr(inpaint, 'repair_job', lambda *a, **k: pytest.fail('Unexpected inference'))
    monkeypatch.setattr(inpaint, 'local_client', lambda *a, **k: pytest.fail('Unexpected ComfyUI access'))
    receipt = FIXTURES['create_fixture'](tmp_path/'fixture', Fraction(12), 2, (160, 120))
    fixture = json.loads(receipt.read_text())
    original, candidate = (receipt.parent/fixture[key] for key in ('original','candidate'))
    write_yaml(project/'project.yaml', {'source': str(original)})
    fingerprints = digest(original), digest(candidate)
    assert main(['video-init','pvrs','control']) == 0
    capsys.readouterr()
    assert main(['video-extract','pvrs','control','--all']) == 0
    capsys.readouterr()
    assert main(['video-temporal-analyze','pvrs','control','--control',str(receipt),'--analysis-edge','128']) == 0
    result = json.loads(capsys.readouterr().out)
    diagnostics = json.loads(Path(result['diagnostics']).read_text())
    assert result['frames'] == 24
    assert result['analysis_dimensions'] == [128, 96]
    assert diagnostics['ground_truth_directory'] == str(receipt.parent/'truth')
    assert all(row['reference'] == 'ground truth' for row in diagnostics['transitions'])
    assert [row['frame_index'] for row in diagnostics['transitions'] if row['scene_cut']] == fixture['scene_cuts']
    assert max(row['raw']['temporal_rgb_error'] for row in diagnostics['transitions']
               if row['transition']=='original to original' and not row['scene_cut']) == 0
    scored = {row['frame_index'] for row in diagnostics['ranked_frames']}
    assert all(int(index) in scored for index, effect in fixture['injected_events'].items()
               if 'flash' in effect or 'geometry' in effect)
    html = Path(result['report']).read_text()
    assert 'motion-compensated' in html and 'Scene cut' in html and 'data-temporal-seek' in html
    assert 'http://' not in html and 'https://' not in html
    assert main(['video-temporal-report','pvrs','control']) == 0
    assert fingerprints == (digest(original),digest(candidate))
