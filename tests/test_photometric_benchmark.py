import numpy as np
import pytest

from app.photometric_benchmark import LIMITS, corrections, fit_residual, neighbor_reference
from app.overlap_diagnostics import spatial


@pytest.fixture
def inputs():
    source = np.full((96, 96, 3), 100, np.uint8)
    mask = np.zeros(source.shape[:2], bool)
    mask[28:68, 28:68] = True
    return source, mask


@pytest.mark.parametrize('color', [(114, 114, 114), (113, 101, 104)])
def test_conservative_luminance_and_chrominance(inputs, color):
    source, mask = inputs
    raw = source.copy()
    raw[mask] = color
    variants, fit = corrections(source, raw, mask)
    assert fit['state'] == 'fitted'
    assert np.all(np.abs(fit['bounded_lab_shift']) <= LIMITS)
    assert spatial(source, variants['V2'], mask)['mask']['rgb_mae'] < spatial(source, raw, mask)['mask']['rgb_mae']
    assert np.array_equal(variants['V3'][48, 48], raw[48, 48])
    assert all(np.array_equal(result[~mask], source[~mask]) for result in variants.values())


def test_contaminated_region_does_not_influence_fit(inputs):
    source, mask = inputs
    raw = source.copy()
    raw[mask] = 112
    corrupted = source.copy()
    corrupted[mask] = (245, 0, 60)
    a, fit_a = corrections(source, raw, mask)
    b, fit_b = corrections(corrupted, raw, mask)
    assert fit_a == fit_b
    assert all(np.array_equal(a[k], b[k]) for k in a)
    raw[~mask] = 40
    with pytest.raises(ValueError, match='outside'):
        corrections(source, raw, mask)


def test_unreliable_boundary_and_motion_abstain(inputs):
    source, mask = inputs
    raw = source.copy()
    raw[mask] = (250, 20, 186)
    variants, fit = corrections(source, raw, mask)
    assert 'fallback' in fit['state']
    assert all(np.array_equal(value, raw) for value in variants.values())
    assert neighbor_reference(source, raw, mask, source, mask)[0] is None
    vector = fit_residual(np.tile([12, -8, 9], (32, 1)))
    assert np.array_equal(vector, [5, -3, 3])
    assert fit_residual(np.tile([100, 0, 0], (32, 1))) is None


def test_moving_edges_are_not_inserted_from_neighbor(inputs):
    source, mask = inputs
    source[:, :48] = 90
    raw = source.copy()
    neighbor = np.roll(source, 10, axis=1)
    variants, fit = corrections(source, raw, mask, [(neighbor, np.zeros_like(mask))])
    assert np.array_equal(variants['V0'], raw)
    assert variants['V2'][48, 46, 0] < variants['V2'][48, 49, 0]
    assert np.array_equal(variants['V2'][~mask], source[~mask])
    assert fit.get('accepted_neighbor_count', 0) == 0
