from __future__ import annotations
from .common import LABELS, location, now, read_json, write_json
from .checkpoints import record
from threading import RLock
from functools import wraps

LOCK=RLock()
def locked(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        with LOCK: return function(*args,**kwargs)
    return wrapped


@locked
def initialise() -> dict:
    path = location("data", "pilot", "registry.json")
    existing = read_json(path)
    if existing:
        return existing
    data = {"schema_version": 1, "created_at": now(), "participants": {}, "sessions": [
        {"session_id": f"pilot_{language}_{partition}", "language": language, "partition": partition,
         "target_minutes": 10, "participant_ids": [], "audio_session_id": None}
        for language in ("en", "hi", "gu") for partition in ("development", "evaluation")]}
    write_json(path, data)
    record("1.4", "needs_input", "Six pilot slots created. Real recordings, four voices per language and independent labels are required.", ["data/pilot/registry.json", "docs/Pilot_Annotation_Guide.md"])
    for sub in ("6.2", "6.3", "6.4"):
        record(sub, "needs_input", "Requires real continuous pilot recordings and adjudicated independent annotations.", ["docs/Pilot_Annotation_Guide.md"])
    return data


@locked
def register(session_id: str, participant_ids: list[str], audio_session_id: str) -> dict:
    if len(participant_ids) != 2 or len(set(participant_ids)) != 2 or any(not p or not p.replace("_", "").replace("-", "").isalnum() for p in participant_ids):
        raise ValueError("Two distinct anonymous participant IDs are required")
    data = initialise()
    session = next((s for s in data["sessions"] if s["session_id"] == session_id), None)
    if session is None:
        raise ValueError("Unknown pilot slot")
    for person in participant_ids:
        previous = data["participants"].get(person)
        if previous and previous["partition"] != session["partition"]:
            raise ValueError("A participant cannot cross development/evaluation partitions in any language")
    for person in participant_ids:
        data["participants"][person] = {"partition": session["partition"]}
    session.update(participant_ids=participant_ids, audio_session_id=audio_session_id)
    write_json(location("data", "pilot", "registry.json"), data)
    refresh_checkpoints()
    return data


def validate_annotation(data: dict, duration_samples: int) -> dict:
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list) or not isinstance(data.get("words"), list):
        raise ValueError("Annotation must contain segments and words arrays")
    if data.get("schema_version") != 1 or data.get("sample_rate") != 16000 or not data.get("session_id"):
        raise ValueError("Annotation must declare schema version 1, session ID and 16 kHz sample clock")
    annotator = data.get("annotator_id")
    if annotator not in {"rater_1", "rater_2", "adjudicated"}:
        raise ValueError("Annotator must be rater_1, rater_2 or adjudicated")
    for segment in data.get("segments", []):
        if not isinstance(segment, dict):
            raise ValueError("Each segment must be an object")
        a, b = segment.get("start_sample"), segment.get("end_sample")
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= duration_samples:
            raise ValueError("Segment boundaries must lie inside the recording")
        if not isinstance(segment.get("speaker_id"), str) or not segment["speaker_id"]:
            raise ValueError("Speaker ID required")
        if segment.get("emotion") is not None and segment["emotion"] not in LABELS:
            raise ValueError("Emotion must be one of the four classes or null")
    for word in data.get("words", []):
        if not isinstance(word, dict):
            raise ValueError("Each word must be an object")
        a, b = word.get("start_sample"), word.get("end_sample")
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= duration_samples or not isinstance(word.get("text"), str):
            raise ValueError("Word interval or text is invalid")
    for speaker in {s['speaker_id'] for s in data['segments']}:
        segments=sorted((s for s in data['segments'] if s['speaker_id']==speaker),key=lambda s:s['start_sample'])
        if any(a['end_sample']>b['start_sample'] for a,b in zip(segments[:-1],segments[1:])):
            raise ValueError('Reference segments for the same speaker cannot overlap')
    return data


def annotation_template(session_id: str) -> dict:
    return {"schema_version": 1, "session_id": session_id, "sample_rate": 16000,
            "annotator_id": "rater_1", "complete":False, "segments": [], "words": [],
            "notes": "Annotate independently without viewing predictions. Empty annotations are not completion evidence."}


def refresh_checkpoints():
    from . import sessions
    from .common import fingerprint
    data=read_json(location('data/pilot/registry.json'))
    if not data: return
    recordings=[];evaluated=[]
    for slot in data['sessions']:
        if not slot.get('audio_session_id') or len(slot['participant_ids'])!=2: continue
        try: recording=sessions.get(slot['audio_session_id'])
        except FileNotFoundError: continue
        if recording.get('duration_seconds',0)<480 or recording.get('source')=='verification':continue
        recordings.append(slot)
        result=read_json(location('artifacts/pilot',slot['session_id'],'evaluation.json'))
        if slot['partition']=='evaluation' and result and result['pilot_slot']==slot:
            try: analysis=sessions.result(slot['audio_session_id'])
            except FileNotFoundError:continue
            current={role:fingerprint(read_json(sessions.directory(slot['audio_session_id'])/'annotations'/f'{role}.json')) for role in ('rater_1','rater_2','adjudicated')}
            if result.get('analysis_id')==fingerprint(analysis) and result['annotation_ids']==current:evaluated.append(slot)
    if len(recordings)==6:
        record('1.4','completed','Six genuine pilot recordings registered with globally separated speaker pairs; each at least eight minutes.',['data/pilot/registry.json'])
    if len(evaluated)==3:
        evidence=[f"artifacts/pilot/{s['session_id']}/evaluation.json" for s in evaluated]
        for sub in ('6.2','6.3','6.4'):
            record(sub,'completed','Held-out continuous recordings scored for all three languages with independent and adjudicated references; 2×2 ablation saved.',evidence)
    else:
        from .checkpoints import state
        completed={s['id'] for c in state()['checkpoints'] for s in c['sub_checkpoints'] if s['status']=='completed'}
        for sub in ('6.2','6.3','6.4'):
            if sub in completed:record(sub,'needs_input','Pilot references or analysis changed; refresh the three held-out evaluations before closing this checkpoint.',['data/pilot/registry.json'])
