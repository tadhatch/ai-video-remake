from copy import deepcopy
from fractions import Fraction

import pytest

from app.long_video import choose_owner, fingerprint, make_plan


def fixture(count, damaged=(), *, cuts=(), unknown=(), **options):
    settings = {'length': 33, 'overlap': 8, 'stride': 25, 'fps': '12', 'dimensions': [512, 288],
                'prompt': 'Repair the geometry', 'seed': 42, 'steps': 20, 'strategy': 'fixed',
                'ownership': 'interior', 'cuts': list(cuts), 'ignore_cuts': [], 'references': [],
                'machine_profile': 'pc-video', 'profile': {'device': 'cuda'}}
    settings.update(options)
    frames = [{'index': index, 'frame_id': f'frame-{index:09d}', 'width': 32, 'height': 16,
               'pts': index, 'pts_origin': 'pts', 'source_pts': str(Fraction(index, 12)), 'duration_ticks': 1,
               'mask_state': 'unknown' if index in unknown else 'damaged' if index in damaged else 'clean',
               'masked_pixels': None if index in unknown else int(index in damaged),
               'frame_path': f'frames/{index}.png', 'frame_sha256': 'png', 'frame_bytes': 80}
              for index in range(count)]
    source = {'video': {'time_base': '1/12'}, 'size_bytes': 400,
              'audio': [{'index': 1}], 'subtitles': [{'index': 2}]}
    return source, frames, {}, settings


def verify_ownership(plan):
    assert [item['source_index'] for item in plan['output_ownership']] == list(range(len(plan['frames'])))
    windows = {item['id']: item for item in plan['windows']}
    for frame, entry in zip(plan['frames'], plan['output_ownership']):
        assert entry['source_pts'] == frame['source_pts']
        owner = entry['owner']
        if frame['mask_state'] == 'clean':
            assert owner == 'source-png' and entry['expected_artifact'] == frame['frame_path']
        elif frame['mask_state'] == 'damaged':
            assert owner in entry['repair_candidates'] and entry['source_index'] in windows[owner]['owned_frames']
    for window in windows.values():
        slots = window['model_slots']
        assert len(slots) >= 5 and len(slots) % 4 == 1
        assert [slot['source_index'] for slot in slots if slot['output_eligible']] == list(
            range(*window['source_range']))
        assert all(slot['synthetic'] != slot['output_eligible'] for slot in slots)
        assert sum(slot['synthetic'] for slot in slots) == window['padding_frames']
        assert not window['generation_dependencies']


@pytest.mark.parametrize('count,ends,slots', [(2, [2], [5]), (33, [33], [33]), (74, [33, 58, 74], [33, 33, 25])])
def test_window_lengths_overlap_and_padding(count, ends, slots):
    plan = make_plan(*fixture(count, range(count)))
    verify_ownership(plan)
    assert [window['source_range'][1] for window in plan['windows']] == ends
    assert [len(window['model_slots']) for window in plan['windows']] == slots
    if count == 74:
        assert [overlap['source_range'] for overlap in plan['overlaps']] == [[25, 33], [50, 58]]
        assert plan['workload']['generation_overlap_slots'] == 16
        assert len(plan['output_ownership'][30]['repair_candidates']) == 2
    elif count == 33:
        assert plan['workload']['runtime']['projected_backend_seconds'] == 68.239


@pytest.mark.parametrize('length,overlap', [(33, 4), (65, 8), (65, 16), (81, 24)])
def test_candidate_window_and_overlap_configurations(length, overlap):
    plan = make_plan(*fixture(length * 2, range(length * 2), length=length, overlap=overlap, stride=length-overlap))
    verify_ownership(plan)
    assert plan['windows'][1]['source_range'][0] == length - overlap
    assert plan['overlaps'][0]['source_range'] == [length - overlap, length]


def test_scene_cut_inside_nominal_overlap_and_overrides():
    source, frames, detected, settings = fixture(72, [1, 27, 28, 30, 69], cuts=[28, 30],
                                                ignore_cuts=[40], references=[1, 29, 31])
    detected.update({'27': {'decision': 'ambiguous'}, '40': {'decision': 'detected'}, '41': {'decision': 'detected'}})
    plan = make_plan(source, frames, detected, settings)
    verify_ownership(plan)
    assert [scene['source_range'] for scene in plan['scenes']] == [[0, 28], [28, 30], [30, 41], [41, 72]]
    for window in plan['windows']:
        start, end = window['source_range']
        assert not any(start < cut < end for cut in [28, 30, 41])
        if start == 28:
            assert window['padding_frames'] == 3
            assert [r['source_index'] for r in window['references'] if r['explicit']] == [29]
    assert any('Ambiguous' in warning for warning in plan['warnings'])
    assert plan['scene_boundaries'][3]['decision'] == 'ignored'


@pytest.mark.parametrize('damage', [[], [10, 34, 39, 69, 70], list(range(72)), list(range(0, 72, 2))])
def test_fixed_vs_damage_aware_and_determinism(damage):
    source, frames, detected, settings = fixture(72, damage)
    fixed = make_plan(source, frames, detected, settings)
    assert fingerprint(fixed) == fingerprint(make_plan(source, frames, detected, settings))
    adaptive = make_plan(source, frames, detected, dict(settings, strategy='damage-aware'))
    verify_ownership(fixed)
    verify_ownership(adaptive)
    assert fingerprint(fixed) != fingerprint(adaptive)
    assert adaptive['workload']['generation_windows'] <= fixed['workload']['generation_windows']
    if len(damage) == 5:
        assert fixed['workload']['generation_windows'] == 3
        assert adaptive['workload']['generation_windows'] == 2
    if not damage:
        assert fixed['workload']['skipped_windows'] == 3
        assert adaptive['windows'] == []


def test_nonzero_vfr_exact_source_holds_and_stream_identity():
    source, frames, detected, settings = fixture(3, [1])
    source['video']['time_base'] = '1/1000'
    for frame, pts in zip(frames, (1001, 1024, 1062)):
        frame.update(pts=pts, source_pts=str(Fraction(pts, 1000)))
    plan = make_plan(source, frames, detected, settings)
    verify_ownership(plan)
    assert [f['presentation_hold'] for f in plan['output_ownership']] == ['23/1000', '19/500', '1/1000']
    assert plan['windows'][0]['model_slots'][1]['model_pts'] == '1/12'
    assert plan['windows'][0]['model_slots'][1]['source_pts'] == '128/125'
    assert plan['execution_contract']['requires_temporal_mapping_review']
    assert plan['source']['audio'] and plan['source']['subtitles']
    frames[-1]['duration_ticks'] = None
    assert make_plan(source, frames, detected, settings)['output_ownership'][-1]['presentation_hold'] is None


def test_invalid_plans_block_and_distinct_ownership_policies():
    source, frames, detected, settings = fixture(6, [2], unknown=[1])
    plan = make_plan(source, frames, detected, settings)
    assert plan['status'] == 'blocked' and plan['output_ownership'][2]['owner'] == 'blocked'
    assert plan['workload']['generation_windows'] == 0
    for changes in ({'length': 32}, {'stride': 26}, {'fps': '0'}, {'dimensions': [511, 288]},
                    {'cuts': [0]}, {'cuts': [2], 'ignore_cuts': [2]}, {'references': [100]}):
        with pytest.raises(ValueError):
            make_plan(source, frames, detected, dict(settings, **changes))
    bad = deepcopy(frames)
    bad[1]['source_pts'] = bad[0]['source_pts']
    with pytest.raises(ValueError, match='strictly increase'):
        make_plan(source, bad, detected, settings)
    candidates = [{'id': 'a', 'source_range': [0, 33]}, {'id': 'b', 'source_range': [20, 29]}]
    assert choose_owner(23, candidates, 'midpoint')['id'] == 'b'
    assert choose_owner(23, candidates, 'interior')['id'] == 'a'
