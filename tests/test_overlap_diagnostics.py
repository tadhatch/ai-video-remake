import numpy as np
import pytest

from app.overlap_diagnostics import aggregates, preservation, spatial, transition


def sample(index, source, mask, *, selected=None, truth=True, owner='source-png'):
    return {'index': index, 'pts': f'{index}/12', 'source': source, 'selected': source if selected is None else selected,
            'truth': source if truth else None, 'mask': mask, 'owner': owner,
            'kind': 'original' if owner == 'source-png' else 'repaired'}


def test_spatial_identity_and_color_shift():
    base = np.full((64, 64, 3), 100, np.uint8)
    mask = np.zeros(base.shape[:2], bool)
    mask[12:52, 12:52] = True
    identical = spatial(base, base, mask)
    assert identical['mask']['rgb_mae'] == identical['mask']['delta_e76'] == 0
    brighter = base.copy()
    brighter[mask] += 20
    light = spatial(base, brighter, mask)
    assert light['mask']['signed_lab'][0] > 0 and light['core']['rgb_mae'] == 20
    assert light['mask']['chroma_mae'] < .1
    tinted = base.copy()
    tinted[mask] = (145, 80, 110)
    color = spatial(base, tinted, mask)
    assert color['mask']['signed_lab'][1] > 20
    assert color['mask']['chroma_mae'] > light['mask']['chroma_mae']
    assert preservation(base, tinted, mask) == 0
    tinted[0, 0] = 255
    with pytest.raises(ValueError, match='outside'):
        preservation(base, tinted, mask)
    assert spatial(base, base, np.zeros_like(mask))['mask']['rgb_mae'] is None


def test_motion_flash_switch_and_missing_truth():
    image = np.random.default_rng(4).integers(30, 180, size=(64, 64, 3), dtype=np.uint8)
    moving = np.roll(image, 2, axis=1)
    mask = np.zeros(image.shape[:2], bool)
    mask[16:48, 16:48] = True
    a = sample(0, image, mask, owner='a')
    b = sample(1, moving, mask, owner='a')
    natural = transition(a, b)
    assert natural['fixed']['reference_frame_difference'] > 0
    assert natural['fixed']['masked_rgb_error'] == 0
    assert natural['compensated']['masked_rgb_error'] == 0
    flash = moving.copy()
    flash[mask] += 40
    b.update(selected=flash, owner='b')
    switch = transition(a, b)
    assert switch['window_change'] and switch['fixed']['masked_rgb_error'] == 40
    assert aggregates([natural, switch])['cross-window']['count'] == 1
    clean = sample(0, image, np.zeros_like(mask))
    assert transition(clean, b)['type'] == 'original-to-repaired'
    assert transition(b, sample(2, moving, np.zeros_like(mask)))['type'] == 'repaired-to-original'
    assert transition(clean, sample(1, moving, np.zeros_like(mask)))['type'] == 'original-to-original'
    b['truth'] = None
    unreferenced = transition(a, b)
    assert unreferenced['compensated'] is None
    assert 'reference-free' in unreferenced['basis']


def test_low_texture_and_scene_boundary_abstention():
    base = np.full((64, 64, 3), 50, np.uint8)
    mask = np.ones((64, 64), bool)
    a, b = sample(0, base, mask, owner='a'), sample(1, base, mask, owner='a')
    result = transition(a, b)
    assert result['compensated'] is None
    assert result['motion']['local_invalid_pixels'] == mask.size
    assert transition(a, b, cut=True)['fixed'] is None
