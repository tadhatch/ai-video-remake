import pytest

from app import semantic_staged as staged
from app.semantic_feasibility import prepare


def test_mask_representation_ids_and_source_hashes(tmp_path, monkeypatch):
    prepare(tmp_path/'inputs')
    monkeypatch.setattr(staged.trial, 'SUITE', tmp_path)
    arms = {arm: staged.inputs('references', arm, tmp_path/arm) for arm in 'ABCDE'}
    assert len({manifest['region']['mask_sha256'] for manifest in arms.values()}) == 1
    for manifest in arms.values():
        rows = {row['id']: row for row in manifest['images']}
        assert rows['F01']['index'] == 40
        assert rows['F02']['index'] == 30
        assert rows['F03']['index'] == 48
    assert [row['id'] for row in arms['B']['images']] == ['F01', 'M01', 'F02', 'F03']
    assert [row['id'] for row in arms['D']['images']] == ['F01', 'F04', 'F02', 'F03']
    assert arms['C']['images'][0]['image_sha256'] != arms['E']['images'][0]['image_sha256']


def test_resolution_rejects_masks_missing_and_repeated_ids():
    manifest = {'images': [{'id': 'F01', 'role': 'target', 'index': 40, 'pts': '10/3'},
                           {'id': 'M01', 'role': 'binary mask'}]}
    resolved, errors = staged.resolve_evidence({'observations': [
        {'id': 'O01', 'image': 'F01'}, {'id': 'O01', 'image': 'F01'},
        {'id': 'O02', 'image': 'M01'}, {'id': 'O03', 'image': 'F02'}]}, manifest)
    assert resolved['O01']['resolved_image']['pts'] == '10/3'
    assert len(errors) == 3


def test_cross_scene_and_ineligible_inferences_cannot_be_promoted():
    evidence = {'O01': {'resolved_image': {'scene': 'lake', 'role': 'target'}},
                'O02': {'resolved_image': {'scene': 'wall', 'role': 'clean reference'}}}
    item = {'id': 'I01', 'evidence': ['O01', 'O02'], 'support': 'ambiguous',
            'layer': 'foreground', 'geometry': 'triangle', 'appearance': 'canvas', 'motion': 'none'}
    reason = {'inferences': [item], 'abstain': False, 'uncertainties': ['Exact tip hidden']}
    assert 'crosses a scene cut' in staged.check_reasoning(reason, evidence)[1][0]
    with pytest.raises(ValueError, match='unreviewed'):
        staged.candidates(evidence, reason, ['I01'])
    item.update(support='geometry-inferred', evidence=['O01'])
    plan = staged.candidates(evidence, reason, ['I01'])
    assert plan['instructions'][0]['evidence'] == ['O01']
    assert plan['uncertainties'] == ['Exact tip hidden']
    assert 'Leave uncertain details unspecified' in plan['positive']
    with pytest.raises(ValueError):
        staged.candidates(evidence, {**reason, 'abstain': True}, ['I01'])


def test_placeholder_observations_are_not_evidence():
    assert staged.empty_observations([{'id': 'O01', 'element': ' none '},
                                      {'id': 'O02', 'element': 'Horizon'}]) == ['O01']


def test_failed_evidence_does_not_reach_reasoning(tmp_path, monkeypatch):
    calls = []

    def infer(model, processor, prompt, images, schema, path, stage):
        calls.append(stage)
        path.write_text('invalid output')
        return None, ['invalid output']

    monkeypatch.setattr(staged, 'infer', infer)
    result = staged.run_case(None, None, {'case': 'cut', 'images': [], 'region': None}, tmp_path, False)
    assert calls == ['evidence']
    assert result['status'] == 'invalid structured response'
    assert not (tmp_path/'reasoning.txt').exists()
