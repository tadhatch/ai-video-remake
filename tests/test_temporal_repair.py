from fractions import Fraction

from PIL import Image
import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('cv2')

from app.inpaint import validate_output
from app.temporal_repair import Options, Sample, load_options, options, process


@pytest.fixture
def patch(monkeypatch):
    yy, xx = np.indices((44, 48), dtype=np.float32)
    texture = np.clip(120 + 35*np.sin(xx*.6) + 29*np.cos(yy*.48), 0, 255).astype(np.uint8)
    truth = np.stack((texture, texture, texture), axis=2)
    mask = np.zeros(texture.shape, bool)
    mask[16:27, 16:31] = True
    damaged = truth.copy()
    damaged[mask] = 0
    baseline = damaged.copy()
    baseline[mask] = (200, 65, 70)
    target = Sample(damaged, mask, Fraction(3, 40), {'frame_index': 1})
    neighbor = Sample(truth.copy(), np.zeros_like(mask), Fraction(0), {'frame_index': 0})
    following = Sample(truth.copy(), np.zeros_like(mask), Fraction(7, 40), {'frame_index': 2})
    valid = np.ones_like(mask)
    monkeypatch.setattr('app.temporal_repair.motion_map', lambda *_: (xx, yy, valid, {}))
    return Image.fromarray(baseline), target, [neighbor, following], truth, valid


def test_configuration(tmp_path):
    path = tmp_path/'repair.yaml'
    path.write_text('max_gap_seconds: 0.11\nmin_anchor_fraction: 0.72\n')
    assert load_options(path).min_anchor_fraction == .72
    assert load_options(path).max_gap_seconds == .11
    for malformed in ({'min_anchor_fraction': 1.2}, {'anchor_radius': True},
                      {'max_gap_seconds': float('inf')}, {'unknown': 4}):
        with pytest.raises(ValueError, match='temporal'):
            options(malformed)


@pytest.mark.parametrize('method', ('temporal-blend', 'temporal-color'))
def test_vfr_correction_preserves_outside_and_inputs(patch, method):
    baseline, target, neighbors, truth, _ = patch
    before = baseline.tobytes(), target.pixels.tobytes(), [n.pixels.tobytes() for n in neighbors]
    result, ledger, confidence = process(method, baseline, target, neighbors, Options())
    assert ledger['accepted_pixels'] == target.mask.sum()
    assert ledger['regions'][0]['state'] == 'accepted'
    assert ledger['comparisons'][0]['interval_seconds'] != ledger['comparisons'][1]['interval_seconds']
    assert confidence[target.mask].min() > 0
    actual = np.asarray(result, dtype=float)
    assert np.abs(actual-truth)[target.mask].mean() < np.abs(np.asarray(baseline, float)-truth)[target.mask].mean()
    validate_output(Image.fromarray(target.pixels), Image.fromarray(target.mask.astype(np.uint8)*255), result)
    assert before == (baseline.tobytes(), target.pixels.tobytes(), [n.pixels.tobytes() for n in neighbors])


@pytest.mark.parametrize('obstacle,reason', [
    ('cut', 'scene cut'),
    ('occlusion', 'unoccluded'),
    ('invalid', 'unoccluded'),
    ('transparent', 'unoccluded'),
    ('anchors', 'undamaged anchors'),
    ('gap', 'timestamp gap'),
    ('missing', 'both sides'),
])
def test_verified_fallback_for_rejected_regions(patch, obstacle, reason):
    baseline, target, neighbors, _, valid = patch
    if obstacle == 'cut':
        neighbors[0].pixels[:] = (0, 250, 40)
    elif obstacle == 'occlusion':
        neighbors[0].pixels[target.mask] = (16, 240, 180)
    elif obstacle == 'invalid':
        neighbors[0].mask[:] = target.mask
    elif obstacle == 'transparent':
        neighbors[0].opaque = ~target.mask
    elif obstacle == 'anchors':
        valid[:] = False
    elif obstacle == 'gap':
        neighbors[0].pts = -Fraction(1, 4)
    elif obstacle == 'missing':
        neighbors.pop()
    output, info, _ = process('temporal-blend', baseline, target, neighbors, Options())
    assert info['accepted_pixels'] == 0
    assert reason in info['regions'][0]['reason']
    assert output.tobytes() == baseline.tobytes()


def test_configured_anchor_threshold_and_empty_mask(patch):
    baseline, target, neighbors, _, valid = patch
    valid[:, :24] = False
    _, info, _ = process('temporal-color', baseline, target, neighbors, Options(min_anchor_fraction=.85))
    assert info['regions'][0]['state'] == 'rejected'
    target.mask[:] = False
    result, info, confidence = process('temporal-color', baseline, target, neighbors, Options())
    assert not info['regions'] and not confidence.any()
    assert result.tobytes() == baseline.tobytes()
