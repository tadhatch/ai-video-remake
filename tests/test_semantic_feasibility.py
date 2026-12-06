import hashlib
import json

from app.semantic_feasibility import CROP, prepare
import pytest


def test_prepare_separates_review_expectations_and_inference_assets(tmp_path):
    destination = tmp_path/'inputs'
    prepare(destination)
    review = json.loads((destination/'review-only.json').read_text())
    assert set(key[0] for key in review) == set('abcdefg')
    assert 'No model responses' in (destination/'review.html').read_text()
    for case in review:
        folder = destination/case
        entries = json.loads((folder/'inputs.json').read_text())
        assert {path.name for path in folder.iterdir()} == {'inputs.json', *(row['file'] for row in entries)}
        for row in entries:
            assert row['input_sha256'] == hashlib.sha256((folder/row['file']).read_bytes()).hexdigest()
    c = json.loads((destination/'c-reference/inputs.json').read_text())
    assert [(item['index'], item['role']) for item in c] == [(40, 'overlay'), (30, 'clean'), (48, 'clean')]
    f = json.loads((destination/'f-boundary/inputs.json').read_text())
    assert f[2]['crop'] == list(CROP)
    with pytest.raises(FileExistsError):
        prepare(destination)
