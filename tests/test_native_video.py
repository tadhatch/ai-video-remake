from fractions import Fraction
from types import SimpleNamespace

from PIL import Image
import httpx
import pytest
import yaml

from app.native_video import graph, select_frames, storage, submit_once, validate_frames, validate_graph
from app.video_media import digest


def test_mapping_and_immutable_source(tmp_path):
    path = tmp_path/'source.bin'
    path.write_bytes(b'original')
    before = digest(path)
    inventory = [(i, t, 'pts', None, (320, 192)) for i, t in enumerate([0, 3, 4, 7, 10, 11])]
    result = select_frames(inventory, 1, 5, Fraction(1, 24), Fraction(12))
    assert [x['index'] for x in result] == [1, 2, 3, 4, 5]
    assert result[0]['source_pts'] == '1/8' and result[-1]['model_pts'] == '1/3'
    assert digest(path) == before
    with pytest.raises(ValueError, match='incomplete'):
        select_frames(inventory, 2, 5, Fraction(1, 24), Fraction(12))


def test_pinned_configuration_and_graph():
    config = yaml.safe_load(open('config/native-video.yaml'))
    assert sum(entry[0] for entry in config['components'].values()) == 11_299_242_015
    names = dict(zip(('diffusion_models', 'text_encoders', 'vae'),
                     ({'filename': str(i)} for i in range(3))))
    data = graph(names, [f'{i}.png' for i in range(5)], 256, 144, 42, 'watercolor', 20)
    assert data['condition']['inputs']['control_video'] == ['batch-4', 0]
    assert data['encoder']['inputs']['device'] == 'cpu'
    validate_graph({'a': {'class_type': 'Example', 'inputs': {'size': 5}}},
                   {'Example': {'input': {'required': {'size': ['INT']}}, 'output': []}})
    with pytest.raises(ValueError, match='schema'):
        validate_graph(data, {})
    with pytest.raises(ValueError, match='Incompatible'):
        validate_graph({'a': {'class_type': 'Example', 'inputs': {'clip': ['a', 0]}}},
                       {'Example': {'input': {'required': {'clip': ['CLIP']}}, 'output': ['IMAGE']}})


def test_submit_persists_state_and_uncertainty():
    state, history = {}, []
    persist = lambda: history.append(dict(state))
    def submit(_):
        assert history[-1] == {'status': 'submitting', 'submission_attempted': True}
        return 'abc'

    submit_once(SimpleNamespace(submit=submit), {}, state, persist)
    assert history[-1] == {'status': 'queued', 'submission_attempted': True,
                           'prompt_id': 'abc', 'inference': {'job_id': 'abc'}}

    def lost(_):
        raise httpx.ReadTimeout('acknowledgement lost')

    state.clear()
    with pytest.raises(httpx.ReadTimeout):
        submit_once(SimpleNamespace(submit=lost), {}, state, persist)
    assert history[-1]['status'] == 'uncertain' and 'prompt_id' not in history[-1]
    assert history[-1]['submission_attempted'] is True


def test_resource_gate_and_frame_validation(tmp_path):
    assert storage([tmp_path], minimum=0)[str(tmp_path)] > 0
    with pytest.raises(ValueError, match='storage gate'):
        storage([tmp_path], minimum=2**90)
    png = tmp_path/'a.png'
    Image.new('RGB', (32, 16)).save(png)
    assert validate_frames([png], (32, 16), 1) == [digest(png)]
    with pytest.raises(ValueError, match='Expected 5'):
        validate_frames([png], (32, 16), 5)
    with pytest.raises(ValueError, match='dimensions'):
        validate_frames([png], (32, 32), 1)


def test_resource_stop_accepts_empty_interrupt_response(tmp_path, monkeypatch):
    from app.comfy import BackendExecutionError
    from app.native_video import STOP, watch

    calls = []
    response = httpx.Response(200, request=httpx.Request('POST', 'http://127.0.0.1/interrupt'))
    from app.comfy_video import ComfyVideo

    def backend(request):
        if request.url.path == '/queue':
            return httpx.Response(200, json={'queue_running': [[1, 'acknowledged']]})
        calls.append(request.read())
        return response

    client = ComfyVideo('http://127.0.0.1:8188', transport=httpx.MockTransport(backend))
    sample = {'pressure_level': 2, 'disk_free_bytes': STOP['minimum_free_bytes']+1,
              'swap_used_bytes': STOP['swap_growth_bytes']}
    monkeypatch.setattr('app.native_video.sample_resource', lambda *_: sample)
    with pytest.raises(BackendExecutionError, match='Resource stopping threshold'):
        watch(client, 'acknowledged', 5, 1, tmp_path, [{'swap_used_bytes': 0}])
    client.http.close()
    assert calls == [b'{"prompt_id":"acknowledged"}']
