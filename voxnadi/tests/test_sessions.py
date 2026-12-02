import csv
import io
import struct
import time
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from abi.api import app
from abi import sessions,pilot
from abi.common import write_json
from abi.live import decode_packet
from abi.reporting import session_html,session_csv


def wav():
    data=io.BytesIO();sf.write(data,np.zeros(32000,dtype=np.float32),16000,format='WAV');return data.getvalue()


def test_invalid_upload_and_path_validation(isolated):
    with TestClient(app) as client:
        sid=client.post('/api/sessions',json={}).json()['id']
        assert client.put(f'/api/sessions/{sid}/audio',content=b'not audio').status_code==400
        assert client.get(f'/api/sessions/{sid}').json()['status']=='empty'
        assert client.post(f'/api/sessions/{sid}/analyse',json={}).status_code==400
        assert client.get('/api/sessions/not-a-valid-id').status_code==400
        assert client.get('/api/artifacts/../../configs/research.json').status_code==404
        assert client.post('/api/sessions',json={},headers={'Origin':'https://evil.invalid'}).status_code==403
        (isolated/'artifacts/thesis').mkdir(parents=True)
        (isolated/'artifacts/thesis/report.docx').write_bytes(b'controlled-report-fixture')
        (isolated/'artifacts/other.docx').write_bytes(b'outside-approved-report-folder')
        assert client.get('/api/artifacts/thesis/report.docx').content==b'controlled-report-fixture'
        assert client.get('/api/artifacts/other.docx').status_code==404


@pytest.mark.parametrize('experiment', ['hindi-emotion-v1', 'gujarati-emotion-v1'])
def test_experiment_predictions_and_audio_are_scoped(isolated, experiment):
    study = isolated / 'artifacts/experiments' / experiment
    run_id = 'wavlm_seed42_fixture'
    for root, label in ((isolated, 'neutral'), (study, 'happy')):
        run = root / 'artifacts/runs' / run_id
        write_json(run / 'run.json', {'run_id': run_id, 'status': 'completed'})
        write_json(run / 'validation_predictions.json', [{'true_label': label, 'predicted_label': label}])
        write_json(root / 'data/manifests/corpus.json', {'records': [{'clip_id': 'clip', 'path': 'data/sample.wav'}]})
        (root / 'data/sample.wav').write_bytes(wav())

    with TestClient(app) as client:
        url = f'/api/runs/{run_id}/predictions'
        assert client.get(url).json()[0]['true_label'] == 'neutral'
        assert client.get(url, params={'experiment': experiment}).json()[0]['true_label'] == 'happy'
        assert client.get(url, params={'experiment': '../..'}).status_code == 404
        assert client.get('/api/clips/clip/audio', params={'experiment': experiment}).content == wav()
        write_json(study / 'data/manifests/corpus.json',
                   {'records': [{'clip_id': 'clip', 'path': str(isolated / 'data/sample.wav')}]})
        assert client.get('/api/clips/clip/audio', params={'experiment': experiment}).status_code == 404


def test_long_audio_rejected_before_decoding(isolated,monkeypatch):
    from abi.audio import load_audio
    from types import SimpleNamespace
    monkeypatch.setattr(sf,'info',lambda path:SimpleNamespace(duration=1801))
    monkeypatch.setattr(sf,'read',lambda *a,**k:pytest.fail('Oversized audio must not be decoded'))
    with pytest.raises(ValueError,match='exceeds 30 minutes'):load_audio(isolated/'long.wav',max_seconds=1800)


def test_crashed_capture_recovers_all_written_pcm(isolated):
    import wave
    session=sessions.create(source='microphone');sid=session['id']
    audio=sessions.directory(sid)/'input.wav'
    with wave.open(str(audio),'wb') as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(bytes(64000))
    with audio.open('r+b') as f:
        f.seek(4);f.write(struct.pack('<I',36+1024));f.seek(40);f.write(struct.pack('<I',1024))
    assert sf.info(audio).frames==512
    sessions.update(sid,status='recording')
    sessions.recover()
    assert sf.info(audio).frames==32000
    recovered=sessions.get(sid)
    assert recovered['status']=='interrupted'
    assert recovered['duration_seconds']==2.
    assert recovered['capture_interrupted']


def test_upload_export_reconciliation_and_escaping(isolated,analysis_result):
    with TestClient(app) as client:
        session=client.post('/api/sessions',json={'name':'<script>alert(1)</script>=1'}).json();sid=session['id']
        assert client.put(f'/api/sessions/{sid}/audio',content=wav()).status_code==200
        assert client.get(f'/api/sessions/{sid}').json()['duration_seconds']==2.
        write_json(sessions.directory(sid)/'result.json',analysis_result)
        out=client.get(f'/api/sessions/{sid}/export/json').json()
        assert out['analysis']['metrics']==analysis_result['metrics']
        report=client.get(f'/api/sessions/{sid}/export/report').text
        assert '<script>alert(1)</script>' not in report
        assert '&lt;script&gt;' in report
        assert 'speech_seconds,0.0,seconds' in client.get(f'/api/sessions/{sid}/export/csv').text
        assert 'emotion_summary,,,,coverage,0.0,' in client.get(f'/api/sessions/{sid}/export/csv').text
        assert client.delete(f'/api/sessions/{sid}').status_code==200
        assert client.get(f'/api/sessions/{sid}/audio').status_code==404
        assert client.get('/api/sessions').json()==[]


def test_csv_neutralises_untrusted_spreadsheet_formulas(analysis_result):
    value=session_csv({'name':'=HYPERLINK("https://example.org")'},analysis_result)
    assert "'=HYPERLINK" in value


def test_transcript_view_recovers_word_labels_and_preserves_ambiguous_text(isolated, analysis_result):
    def segment(start, end, text, speaker=None):
        return {"start_sample": start, "end_sample": end, "text": text, "speaker_id": speaker}

    original = [segment(0, 900, "Hello, maybe later."), segment(1000, 1700, "નમસ્તે દુનિયા.")]
    words = [
        segment(0, 200, "Hello,", "speaker_1"),
        segment(250, 500, "maybe"),
        segment(600, 900, "later.", "speaker_2"),
        segment(1400, 1700, "દુનિયા.", "speaker_2"),
    ]
    analysis_result["transcript"] = {"segments": original, "words": words}
    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={}).json()["id"]
        write_json(sessions.directory(sid) / "result.json", analysis_result)
        path = f"/api/sessions/{sid}"
        result = client.get(path + "/result").json()
        assert result["transcript"]["segments"] == original
        assert result["transcript"]["words"] == words
        expected = words[:3] + original[1:]
        assert result["transcript"]["display_segments"] == expected
        assert sessions.result(sid)["transcript"] == analysis_result["transcript"]

        exported = client.get(path + "/export/json").json()["analysis"]
        assert exported["transcript"] == result["transcript"]
        csv_rows = csv.DictReader(io.StringIO(client.get(path + "/export/csv").text))
        assert [(row["speaker_id"], row["value"]) for row in csv_rows if row["section"] == "transcript"] == [
            (row["speaker_id"] or "", row["text"]) for row in expected
        ]
        html = client.get(path + "/export/report").text
        assert "speaker_1</small><br>Hello," in html
        assert "unattributed</small><br>maybe" in html
        assert "unattributed</small><br>નમસ્તે દુનિયા." in html


def test_annotation_validation_and_cross_language_partition(isolated):
    data=pilot.initialise()
    pilot.register('pilot_en_development',['P1','P2'],'a'*32)
    pilot.register('pilot_hi_development',['P1','P3'],'b'*32)
    with pytest.raises(ValueError,match='cannot cross'):
        pilot.register('pilot_gu_evaluation',['P1','P4'],'c'*32)
    template=pilot.annotation_template('a'*32)
    pilot.validate_annotation(template,16000)
    with pytest.raises(ValueError):pilot.validate_annotation({**template,'segments':None},16000)
    with pytest.raises(ValueError):pilot.validate_annotation({**template,'segments':[{'start_sample':0,'end_sample':16001,'speaker_id':'P1','emotion':'happy'}]},16000)
    with pytest.raises(ValueError):pilot.validate_annotation({**template,'segments':[{'start_sample':0,'end_sample':100,'speaker_id':'P1','emotion':'unknown'}]},16000)


def test_packet_duplicate_integrity_and_offset():
    packet=struct.pack('<IQI',0,0,4)+b'\x00\x00\x01\x00'
    seq,offset,audio,checksum=decode_packet(packet,0,0,{})
    assert len(audio)==2
    assert decode_packet(packet,1,2,{0:checksum})[2] is None
    with pytest.raises(ValueError):decode_packet(packet[:-1]+b'\x03',1,2,{0:checksum})
    with pytest.raises(ValueError):decode_packet(struct.pack('<IQI',1,1,4)+packet[16:],1,2,{})
    with pytest.raises(ValueError):decode_packet(b'bad header',0,0,{})


def test_deleted_session_cannot_be_resurrected(isolated,analysis_result,monkeypatch):
    import threading
    from abi import pipeline
    entered=threading.Event();release=threading.Event()
    def analysis(*args,**kwargs):entered.set();release.wait(3);return analysis_result
    monkeypatch.setattr(pipeline,'analyse',analysis)
    session=sessions.create();sid=session['id'];(sessions.directory(sid)/'input.wav').write_bytes(wav())
    sessions.queue(sid);assert entered.wait(3);sessions.delete(sid);release.set()
    deadline=time.monotonic()+3
    while sid in sessions.ACTIVE and time.monotonic()<deadline:time.sleep(.01)
    assert not (sessions.directory(sid)/'result.json').exists()
    assert sessions.get(sid,True)['deleted']


def test_empty_pilot_is_not_evaluation_evidence(isolated,monkeypatch):
    from abi import scoring
    monkeypatch.setattr('abi.evaluation.validate_selection',lambda:{'selection_id':'fixture'})
    with pytest.raises(ValueError,match='real continuous'):
        scoring.evaluate_pilot('pilot_en_evaluation')


def test_pilot_with_missing_audio_cannot_produce_research_scores(isolated,monkeypatch):
    from abi import scoring
    monkeypatch.setattr('abi.evaluation.validate_selection',lambda:{'selection_id':'fixture'})
    pilot.register('pilot_en_evaluation',['P1','P2'],'a'*32)
    monkeypatch.setattr(sessions,'get',lambda sid:{'source':'microphone','language':'en'})
    monkeypatch.setattr(sessions,'result',lambda sid:{'duration_samples':32000,'gaps':[{'start_sample':0,'end_sample':1000}]})
    with pytest.raises(ValueError,match='without missing audio'):
        scoring.evaluate_pilot('pilot_en_evaluation')


def test_live_packet_ack_duplicate_and_saved_duration(isolated,monkeypatch,analysis_result):
    from abi import live,pipeline
    class FakeVAD:
        def feed(self,audio):return []
        def regions(self,end):return []
    monkeypatch.setattr(live,'LiveVAD',FakeVAD)
    monkeypatch.setattr(sessions,'queue',lambda sid,**kwargs:sessions.update(sid,status='queued'))
    with TestClient(app) as client:
        sid=client.post('/api/sessions',json={'source':'microphone'}).json()['id']
        with client.websocket_connect(f'/api/sessions/{sid}/live') as ws:
            ws.send_json({'type':'start','sample_rate':16000});assert ws.receive_json()['type']=='ready'
            packet=struct.pack('<IQI',0,0,1024)+bytes(1024)
            ws.send_bytes(packet);assert ws.receive_json()['end_sample']==512
            ws.send_bytes(packet);assert ws.receive_json()['duplicate']
            ws.send_json({'type':'stop'});assert ws.receive_json()['duration_seconds']==.032
        assert sf.info(sessions.directory(sid)/'input.wav').frames==512
        assert sessions.get(sid)['capture_interrupted'] is False


@pytest.mark.parametrize('profile', ['stable', 'language-updated-v1'])
def test_live_short_utterance_respects_selected_profile(isolated,monkeypatch,profile):
    from abi import live
    class FakeVAD:
        def __init__(self):self.n=0
        def feed(self,audio):
            self.n+=len(audio)
            return [{'type':'speech.end','sample':52800}] if self.n==64000 else []
        def regions(self,end):
            return [{'start_sample':27200,'end_sample':52800}] if self.n>=64000 else []
    class FakeEngine:
        def predict(self,audio):return np.array([.05,.05,.85,.05])
    monkeypatch.setattr(live,'LiveVAD',FakeVAD)
    monkeypatch.setattr(live,'ser_engine',lambda:FakeEngine())
    monkeypatch.setattr(sessions,'queue',lambda sid,**kwargs:sessions.update(sid,status='queued'))
    scored=[];pending=[]
    with TestClient(app) as client:
        sid=client.post('/api/sessions',json={'source':'microphone','model_profile':profile}).json()['id']
        with client.websocket_connect(f'/api/sessions/{sid}/live') as ws:
            ws.send_json({'type':'start','sample_rate':16000});ws.receive_json()
            for seq in range(8):
                ws.send_bytes(struct.pack('<IQI',seq,seq*16000,32000)+bytes(32000))
                while True:
                    message=ws.receive_json()
                    if message['type']=='emotion' and message.get('score') is not None:scored.append(message)
                    if message.get('label')=='pending_final_analysis':pending.append(message)
                    if message['type']=='ack' and message['seq']==seq:break
            ws.send_json({'type':'stop'})
            while True:
                message=ws.receive_json()
                if message['type']=='emotion' and message.get('score') is not None:scored.append(message)
                if message['type']=='saved':break
    if profile=='stable':
        assert any(s['label']=='sad' and s['end_sample']==52800 for s in scored)
    else:
        assert not scored
        assert pending
