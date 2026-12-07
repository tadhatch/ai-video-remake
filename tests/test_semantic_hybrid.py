import numpy as np

from app.semantic_cv import correspondence, motion
from app.semantic_hybrid import compose
from app.scaling_fixture import frame


def test_clean_centroid_motion_and_stationary_control():
    earlier = np.array(frame(30)[0])
    later = np.array(frame(48)[0])
    mask = np.zeros(earlier.shape[:2], bool)
    moving = motion(earlier, later, mask, mask, '3/2', True)
    assert moving['foreground']['direction'] == 'right'
    assert moving['foreground']['dx'] == 45
    stationary = motion(earlier, earlier, mask, mask, '3/2', True)
    assert stationary['foreground']['direction'] == 'stationary'
    assert motion(earlier, later, mask, mask, '3/2', False)['foreground'] is None


def test_unmasked_reference_is_insufficient_without_alignment():
    ref = np.array(frame(30)[0])
    target, mask = np.array(frame(40)[3]), np.array(frame(40)[2]).astype(bool)
    blank = np.zeros_like(mask)
    assert not correspondence(target, ref, mask, blank, None, None, True)['usable']
    assert not correspondence(target, ref, mask, blank, 25, 0, False)['usable']
    qualified = correspondence(target, ref, mask, blank, 25, 0, True)
    assert qualified['usable'] and qualified['unmasked_coverage'] == 1
    assert qualified['projected_warm_pixels'] > 0


def test_prompts_cannot_promote_rejected_or_conflicting_semantics():
    cv = {'case': 'moving', 'reference_candidates': {'F02': {'usable': True}, 'F03': {'usable': False}},
          'edges': {'segments': [{}]}, 'clean_motion': {'foreground': {'direction': 'right'}}}
    valid = {'id': 'V02', 'frame': 'F02', 'object': 'sailboat', 'disposition': 'accepted'}
    invalid = {'id': 'V03', 'frame': 'F03', 'object': 'purple hull', 'disposition': 'rejected'}
    result = compose(cv, [valid, invalid])
    assert result['semantic_ids'] == ['V02']
    assert 'Leave uncertain' in result['positive'] and 'purple' not in result['positive']
    assert compose(cv, [valid, invalid], {'abstain': False, 'evidence': ['V03'], 'object': 'sailboat'}) is None
    assert compose(cv, [valid], {'abstain': False, 'evidence': ['V02'], 'object': 'rock'}) is None
    assert compose(cv, [valid], {'abstain': True, 'evidence': ['V02'], 'object': 'sailboat'}) is None
