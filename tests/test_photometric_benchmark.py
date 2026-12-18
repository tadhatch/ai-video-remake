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
    assert fit['variants']['V2']['status'] == 'applied'
    assert np.all(np.abs(fit['fits']['V2']['applied_lab_offset']) <= LIMITS)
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
    assert fit['variants']['V1']['status'] == fit['variants']['V2']['status'] == 'refused'
    assert fit['rejected_samples'] == fit['boundary_sample_count']
    assert fit['variants']['V4']['stages'] == {'photometric': False, 'boundary': True}
    for key in ('V3', 'V4', 'V5'):
        assert fit['variants'][key]['status'] == 'applied'
        assert np.any(variants[key][mask] != raw[mask])
        assert np.array_equal(variants[key][~mask], source[~mask])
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
    assert fit['motion']['accepted_neighbors'] == 0


def test_full_mask_abstains_and_empty_mask_skips(inputs):
    source, mask = inputs
    for area, status in [(np.ones_like(mask), 'refused'), (np.zeros_like(mask), 'clean skip')]:
        variants, receipt = corrections(source, source, area)
        assert all(receipt['variants'][key]['status'] == status for key in variants if key != 'V0')
        assert all(np.array_equal(value, source) for value in variants.values())


def test_effectiveness_reports_no_op_for_refusal_and_unchanged_attempt(inputs):
    from app.photometric_benchmark import VARIANTS, effectiveness, effectiveness_verdict, pixel_changes

    source, mask = inputs
    changes = pixel_changes(source, source.copy(), mask)
    stats = effectiveness([
        {'correction': {'status': 'refused'}, 'pixel_changes': changes},
        {'correction': {'status': 'no pixel change'}, 'pixel_changes': changes},
    ])
    assert stats['result'] == 'NO-OP'
    assert stats['refused'] == stats['corrections_attempted'] == stats['no pixel change'] == 1
    assert stats['applied'] == stats['changed_pixels_inside'] == 0
    summary = {key: {'effectiveness': stats} for key in VARIANTS}
    assert 'inconclusive for correction effectiveness' in effectiveness_verdict(summary)


def test_adaptive_luminance_does_not_stack_offsets(inputs, monkeypatch):
    from app import photometric_correction as component

    source, mask = inputs
    raw = source.copy()
    raw[mask] = 114
    variants, receipt = component.corrections(source, raw, mask, experimental=True)
    assert receipt['variants']['V6']['photometric_fit'] == 'Lab'
    assert np.array_equal(variants['V6'], variants['V4'])

    original_fit = component.fit_residual

    def reject_lab(values, *, channels, diagnostics):
        fit = original_fit(values, channels=channels, diagnostics=diagnostics)
        if channels == (0, 1, 2):
            diagnostics['reason'] = 'test refusal'
            return None
        return fit

    monkeypatch.setattr(component, 'fit_residual', reject_lab)
    variants, receipt = component.corrections(source, raw, mask, experimental=True)
    assert receipt['variants']['V4']['stages'] == {'photometric': False, 'boundary': True}
    assert receipt['variants']['V4']['boundary_capped']
    assert receipt['variants']['V6']['photometric_fit'] == 'luminance'
    assert not np.array_equal(variants['V4'][mask], variants['V6'][mask])
    assert np.array_equal(source[~mask], variants['V6'][~mask])
