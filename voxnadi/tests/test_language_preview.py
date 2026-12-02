import json
import numpy as np
import pytest
import torch
from abi import pipeline, sessions
from abi.common import LABELS, sha256
from abi.preview import LayerHead, PreviewEngine, PROFILE


def registry(root, language='hi', labels=LABELS):
    path=root/'head.pt'
    model=LayerHead(3,2,4).eval()
    identity={'language':language,'seed':42,'pooling':'learned-layers'}
    torch.save({'identity':identity,'labels':list(labels),'mean':torch.full((2,3),2.),
                'scale':torch.full((2,3),3.),'model_state':model.state_dict()},path)
    entry={'checkpoint':'head.pt','checkpoint_sha256':sha256(path),'identity':identity,
           'validation_summary':{},'validation_clips':4,'quality_note':'test fixture'}
    (root/'configs/language_preview.json').write_text(json.dumps({'profile':PROFILE,'encoder':{},'languages':{language:entry}}))
    return model


def test_explicit_session_profile_and_language_guards(isolated):
    registry(isolated)
    assert sessions.create()['model_profile']=='stable'
    assert sessions.create(language='hi',model_profile=PROFILE)['model_profile']==PROFILE
    with pytest.raises(ValueError):sessions.create(language='en',model_profile=PROFILE)
    with pytest.raises(ValueError):sessions.create(language='hi',model_profile='arbitrary-path')


def test_preview_uses_saved_training_normalisation_and_pooling(isolated):
    model=registry(isolated)
    engine=PreviewEngine('hi')
    features=np.arange(6,dtype=np.float32).reshape(2,3)
    with torch.inference_mode():
        expected=model(((torch.from_numpy(features)-2)/3).unsqueeze(0)).softmax(1)[0].numpy()
    assert np.allclose(engine.predict_features(features),expected,atol=1e-7)
    with pytest.raises(ValueError):engine.predict_features(np.full((2,3),np.nan))


def test_checksum_and_label_order_are_enforced(isolated):
    registry(isolated,labels=tuple(reversed(LABELS)))
    with pytest.raises(ValueError,match='class order'):PreviewEngine('hi')
    registry(isolated)
    with (isolated/'head.pt').open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='checksum'):PreviewEngine('hi')


def test_candidate_failure_never_falls_back_to_english(isolated,monkeypatch):
    registry(isolated)
    from abi import preview
    monkeypatch.setattr(preview,'preview_engine',lambda lang:(_ for _ in ()).throw(ValueError('preview failed')))
    monkeypatch.setattr(pipeline,'ser_engine',lambda:pytest.fail('English fallback must not run'))
    monkeypatch.setattr(pipeline,'load_audio',lambda *a,**k:(np.zeros(48000,dtype=np.float32),{}))
    monkeypatch.setattr(pipeline,'write_canonical',lambda *a:None)
    monkeypatch.setattr(pipeline,'detect_speech',lambda a:[{'start_sample':0,'end_sample':48000}])
    monkeypatch.setattr(pipeline,'diarize',lambda *a:[{'start_sample':0,'end_sample':48000,'speaker_id':'speaker_0'}])
    monkeypatch.setattr(pipeline,'acoustics',lambda *a:None)
    source=isolated/'input.wav';source.write_bytes(b'fixture')
    result=pipeline.analyse(source,'hi',run_asr=False,model_profile=PROFILE)
    assert result['stage_status']['emotion']=='unavailable'
    assert result['model_manifest']['ser_selection']['status']=='unavailable'
    assert not any(w['code']=='cross_language_pilot' for w in result['warnings'])
    assert result['whole_clip_emotion'] is None
