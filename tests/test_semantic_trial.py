import pytest

from app.semantic_trial import GIB, gate


@pytest.mark.parametrize(('change', 'count', 'rss', 'reason'), [
    ({}, 0, 8*GIB, None),
    ({'free_disk_bytes': 20*GIB-1}, 0, 0, 'free disk'),
    ({'swap_bytes': GIB//2}, 0, 0, 'swap'),
    ({}, 3, 0, 'pressure'),
    ({}, 0, 8*GIB+1, 'RSS'),
])
def test_resource_guard(change, count, rss, reason):
    initial = {'free_disk_bytes': 42*GIB, 'swap_bytes': 0}
    result = gate(initial | change, initial, count, rss)
    if reason:
        assert reason in result
    else:
        assert result is None


@pytest.mark.parametrize(('raw', 'message'), [
    ('{"frames":[],"frames":[]}', 'Duplicate key'),
    ('{"confidence":NaN}', 'Nonfinite constant'),
    ('{"confidence":1e999}', 'Nonfinite constant'),
    ('```json {} ```', 'Expecting value'),
])
def test_malformed_output_is_retained_as_invalid(raw, message):
    from app.semantic_trial import validate_plan

    plan, errors = validate_plan(raw, [], {})
    assert plan is None and message in errors[0]


def test_trial_request_keeps_reviewer_expectations_separate(tmp_path, monkeypatch):
    import app.semantic_trial as trial
    from app.semantic_feasibility import prepare

    monkeypatch.setattr(trial, 'SUITE', tmp_path)
    prepare(tmp_path/'inputs')
    request = trial.request_for('b-both')
    assert [item['index'] for item in request['inputs']] == [40, 30, 48]
    assert all('/c-reference/' in path for path in request['images'])
    assert 'Use frames 30 and 48 to infer' not in request['prompt']
    assert trial.request_for('smoke')['max_tokens'] == 160


def test_evidence_checks_absolute_frame_ids_and_rational_timestamps():
    from app.semantic_trial import evidence_errors

    inputs = [{'index': 40, 'pts': '10/3'}]
    plan = {'frames': [{'index': 40, 'pts': '40/12'}],
            'observed_objects': [{'description': 'Hull', 'evidence_frames': [40]}],
            'spatial_relationships': [], 'motion': [], 'masked_region': {}}
    assert evidence_errors(plan, inputs) == []
    plan['frames'][0]['index'] = 0
    plan['observed_objects'][0]['evidence_frames'] = [0]
    errors = evidence_errors(plan, inputs)
    assert len(errors) == 2 and 'timestamps' in errors[0] and 'absent' in errors[1]
