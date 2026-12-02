import json
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from abi import language_models, pipeline, sessions
from abi.api import app
from abi.common import LABELS, sha256
from abi.training import EmotionHead


def english_fixture(root):
    model = EmotionHead(3).eval()
    path = root / 'english.pt'
    identity = {'kind': 'emotion2vec', 'seed': 42}
    torch.save({'identity': identity, 'mean': torch.ones(3), 'scale': torch.full((3,), 2.),
                'input_size': 3, 'model_state': model.state_dict()}, path)
    value = {'profile': language_models.PROFILE, 'labels': list(LABELS),
             'languages': {'en': {'kind': 'emotion2vec', 'checkpoint': 'english.pt',
                                 'checkpoint_sha256': sha256(path), 'identity': identity}},
             'encoders': {'emotion2vec': {}}}
    (root / 'configs/language_models.json').write_text(json.dumps(value))
    return model


@pytest.mark.parametrize('language', ['en', 'hi', 'gu'])
def test_api_automatically_selects_latest_for_every_language(isolated, language):
    with TestClient(app) as client:
        response = client.post('/api/sessions', json={'language': language})
        assert response.status_code == 200
        assert response.json()['model_profile'] == language_models.PROFILE
        assert client.post('/api/sessions', json={'language': language, 'model_profile': 'stable'}).json()['model_profile'] == 'stable'


def test_english_reuses_training_normalisation_and_weights(isolated):
    model = english_fixture(isolated)
    engine = language_models.EnglishEngine()
    values = np.arange(3, dtype=np.float32)
    with torch.inference_mode():
        expected = model(((torch.from_numpy(values) - 1) / 2).unsqueeze(0)).softmax(1)[0].numpy()
    assert np.allclose(engine.predict_features(values), expected, atol=1e-7)
    assert engine.selection['profile'] == language_models.PROFILE
    with pytest.raises(ValueError):
        engine.predict_features(np.full(3, np.nan))
    with (isolated / 'english.pt').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        language_models.EnglishEngine()


def test_registry_class_order_is_enforced(isolated):
    english_fixture(isolated)
    path = isolated / 'configs/language_models.json'
    value = json.loads(path.read_text())
    value['labels'].reverse()
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='class order'):
        language_models.validate_profile(language_models.PROFILE, 'en')


@pytest.mark.parametrize('language', ['en', 'hi', 'gu'])
def test_latest_failure_never_uses_original_english_fallback(isolated, monkeypatch, language):
    monkeypatch.setattr(language_models, 'language_engine', lambda lang: (_ for _ in ()).throw(ValueError('asset unavailable')))
    monkeypatch.setattr(pipeline, 'ser_engine', lambda: pytest.fail('Original fallback must not run'))
    monkeypatch.setattr(pipeline, 'load_audio', lambda *a, **k: (np.zeros(48000, dtype=np.float32), {}))
    monkeypatch.setattr(pipeline, 'write_canonical', lambda *a: None)
    monkeypatch.setattr(pipeline, 'detect_speech', lambda a: [{'start_sample': 0, 'end_sample': 48000}])
    monkeypatch.setattr(pipeline, 'diarize', lambda *a: [{'start_sample': 0, 'end_sample': 48000, 'speaker_id': 'speaker_0'}])
    monkeypatch.setattr(pipeline, 'acoustics', lambda *a: None)
    source = isolated / 'input.wav'; source.write_bytes(b'fixture')
    result = pipeline.analyse(source, language, run_asr=False, model_profile=language_models.PROFILE)
    assert result['stage_status']['emotion'] == 'unavailable'
    assert result['model_manifest']['ser_selection']['status'] == 'unavailable'
    assert not any(w['code'] == 'cross_language_pilot' for w in result['warnings'])
    assert result['whole_clip_emotion'] is None
