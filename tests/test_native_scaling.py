from fractions import Fraction
from pathlib import Path
import runpy
import shutil

import pytest

from app import native_scaling as scaling, native_video, scaling_fixture


CONFIG = Path(__file__).resolve().parents[1]/'config'
ENDPOINT = 'http://127.0.0.1:1'


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='FFmpeg tools required')
def test_dry_plan_retains_common_frames_and_independent_axes(tmp_path, monkeypatch):
    def no_backend(*_):
        pytest.fail('Dry planning must not contact ComfyUI')

    monkeypatch.setattr(native_video, 'ComfyVideo', no_backend)
    project = tmp_path/'pvrs'
    runpy.run_path(str(CONFIG.parent/'scripts/native-restoration-acceptance.py'))['prepare'](project/'fixtures')
    fixture = project/'fixtures'/'phase6e-temporal'
    scaling_fixture.prepare(fixture)
    for stage, dimensions in scaling.RES_STAGE.items():
        _, plan = scaling.plan(stage, None, project, CONFIG, ENDPOINT, tmp_path/'no-models')
        assert plan['spec']['dimensions'] == list(dimensions)
        assert plan['geometry']['expansion_radius'] == 0
        assert len(plan['spec']['frame_mapping']) == 5
    _, regional = scaling.plan('regional', 'r384', project, CONFIG, ENDPOINT, tmp_path/'no-models')
    assert regional['geometry']['expansion_radius'] == 8
    assert regional['spec']['regional_geometry']['effective_strategy'] == 'regional'
    baseline = None
    for count in scaling.WINDOWS:
        _, plan = scaling.plan(f't{count}', 'r384', project, CONFIG, ENDPOINT, tmp_path/'no-models')
        frames = plan['spec']['frame_mapping']
        assert len(frames) == count
        assert all(Fraction(row['source_duration']) == Fraction(1, 12) for row in frames)
        assert plan['spec']['dimensions'] == [384, 224]
        shared = [row for row in frames if row['index'] in plan['evaluation_indices']]
        if baseline is None:
            baseline = shared
        assert [row['index'] for row in shared] == list(range(38, 43))
        keys = ('index', 'source_pts', 'source_duration', 'source_dimensions', 'canvas_box')
        assert [{k: r[k] for k in keys} for r in shared] == [{k: r[k] for k in keys} for r in baseline]
    assert not (project/'native-video').exists()
    reference, foreground, mask, damaged = scaling_fixture.frame(40)
    assert reference.tobytes() != damaged.tobytes()
    assert foreground.getbbox() and mask.getbbox()
    assert scaling_fixture.frame(39)[2].getbbox() is None


def test_stage_gates_and_shared_scoring():
    assert scaling.blocked('r384', None, {}) == 'r256 must complete first'
    assert scaling.blocked('t17', 'r384', {'r384': {'status': 'completed'}}) == 't5 must complete first'
    assert 'uncertain' in scaling.blocked('t5', 'r256', {'r384': {'status': 'uncertain'}})
    assert scaling.blocked('t9', 'r256', {'r256': {'status': 'completed'},
                                         't5': {'status': 'completed',
                                                'plan': {'selected_resolution': 'r384'}}})
    label = 'repaired to original'
    entry = {'frames': [{'source_frame': i, 'against_ground_truth': {'mae': i},
                         'temporal': {'transition': label, 'score': i}} for i in range(10)],
             'spatial_means': {'mae': 0}, 'temporal_means': {label: 0}, 'cpu_postprocessing_seconds': 0}
    assert scaling.summarize_method(entry, [4, 5, 6]) == {
        'spatial': {'mae': 5}, 'temporal': {label: 5.5}, 'cpu_postprocessing_seconds': 0,
        'cpu_postprocessing_seconds_per_frame': 0}


def test_lost_submission_blocks_progression_and_never_resubmits(tmp_path, monkeypatch):
    from types import SimpleNamespace

    suite = tmp_path/'suite'
    suite.mkdir()
    planned = {'selected_resolution': None}
    args = SimpleNamespace(name='phase6e-r256')
    submissions = []

    def lost(*_):
        submissions.append(True)
        job = tmp_path/'native-video'/args.name
        job.mkdir(parents=True)
        native_video.write(job/'job.json', {'status': 'uncertain'})
        raise RuntimeError('lost acknowledgement')

    monkeypatch.setattr(native_video, 'run', lost)
    with pytest.raises(RuntimeError, match='lost acknowledgement'):
        scaling.execute('r256', suite, tmp_path, args, planned, CONFIG, ENDPOINT)
    with pytest.raises(ValueError, match='No new submission'):
        scaling.execute('r256', suite, tmp_path, args, planned, CONFIG, ENDPOINT, resume=True)
    with pytest.raises(ValueError, match='requires review'):
        scaling.execute('r384', suite, tmp_path, args, planned, CONFIG, ENDPOINT)
    assert len(submissions) == 1
    assert 'lost acknowledgement' in scaling.report(suite).read_text()
