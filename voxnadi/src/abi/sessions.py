from __future__ import annotations
import concurrent.futures
import threading
import uuid
from pathlib import Path
from .common import location, now, read_json, write_json

LOCK = threading.RLock()
WORKER = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")
ACTIVE: set[str] = set()


def directory(session_id: str) -> Path:
    if len(session_id) != 32 or any(c not in "0123456789abcdef" for c in session_id):
        raise ValueError("Invalid session ID")
    return location("data", "sessions", session_id)


def get(session_id: str, include_deleted=False) -> dict:
    data = read_json(directory(session_id) / "session.json")
    if not data or (data.get("deleted") and not include_deleted):
        raise FileNotFoundError("Session not found")
    return data


def update(session_id: str, **values) -> dict:
    with LOCK:
        data = get(session_id)
        data.update(values, updated_at=now())
        write_json(directory(session_id) / "session.json", data)
        return data


def create(language="en", name="Conversation", source="upload", model_profile="stable") -> dict:
    if language not in {"en", "hi", "gu"} or source not in {"upload", "microphone", "verification"}:
        raise ValueError("Invalid session settings")
    if model_profile != 'stable':
        from .language_models import validate_profile
        validate_profile(model_profile, language)
    session_id = uuid.uuid4().hex
    data = {"id": session_id, "name": str(name)[:160], "language": language, "source": source,
            "status": "empty", "created_at": now(), "updated_at": now(), "deleted": False,
            "model_profile": model_profile}
    write_json(directory(session_id) / "session.json", data)
    return data


def all_sessions():
    with LOCK:
        values = [read_json(p) for p in location("data", "sessions").glob("*/session.json")]
    return sorted([v for v in values if not v.get("deleted")], key=lambda v: v["created_at"], reverse=True)


def recover():
    for data in all_sessions():
        if data["status"] in {"queued", "processing", "recording"} and data["id"] not in ACTIVE:
            audio=directory(data['id'])/'input.wav'
            if data['status']=='recording' and data.get('source') in {'microphone','verification'} and audio.exists():
                import struct
                # Capture writes canonical PCM16 RIFF with the standard 44-byte
                # header. Repair only this known format, never arbitrary uploads.
                with audio.open('r+b') as f:
                    header=f.read(44)
                    if len(header)==44 and header[:4]==b'RIFF' and header[8:16]==b'WAVEfmt ' and header[36:40]==b'data' and struct.unpack('<HHI',header[20:28])==(1,1,16000) and struct.unpack('<H',header[34:36])[0]==16:
                        length=(audio.stat().st_size-44)//2*2
                        f.seek(4);f.write(struct.pack('<I',length+36));f.seek(40);f.write(struct.pack('<I',length))
                        if audio.stat().st_size!=44+length:f.truncate(44+length)
                        update(data['id'],duration_seconds=length/32000,capture_interrupted=True,capture_end_reason='process_interrupted')
            update(data["id"], status="interrupted", error="Application stopped before this session finished. Saved audio can be analysed again.")


def result(session_id):
    get(session_id)
    value = read_json(directory(session_id) / "result.json")
    if not value:
        raise FileNotFoundError("Analysis is not ready")
    return value


def delete(session_id):
    with LOCK:
        update(session_id, deleted=True, status="deleted")
    # Soft deletion prevents an in-flight worker from resurrecting the record.


def queue(session_id: str, *, run_asr=True):
    with LOCK:
        data = get(session_id)
        if session_id in ACTIVE:
            raise ValueError("This session already has active work")
        path = directory(session_id) / "input.wav"
        if not path.exists():
            raise ValueError("Upload or record audio first")
        ACTIVE.add(session_id)
        update(session_id, status="queued", error=None)
    def work():
        try:
            from .pipeline import analyse
            def progress(stage):
                update(session_id, status="processing", stage=stage)
            output = analyse(path, data["language"], canonical_path=directory(session_id)/"analysis.wav",
                             run_asr=run_asr, gaps=data.get("gaps", []), progress=progress,
                             **({'model_profile':data['model_profile']} if data.get('model_profile','stable') != 'stable' else {}))
            if data.get('capture_interrupted'):
                output['warnings'].append({'module':'capture','code':'capture_interrupted','message':'Capture ended unexpectedly. Analysis covers the saved prefix only. '+data.get('capture_end_reason','')})
                output['status']='completed_with_warnings'
            output['session_id']=session_id
            output['upload_metadata']=data.get('upload_metadata')
            output['upload_sha256']=data.get('upload_sha256')
            get(session_id)
            from .figures import session_figures
            import time
            figure_start=time.perf_counter()
            try:
                session_figures(output,location('artifacts/sessions',session_id))
                output['figures']={'timeline':f'sessions/{session_id}/timeline','acoustics':f'sessions/{session_id}/acoustics' if output.get('acoustics') else None}
            except Exception as exc:
                output['warnings'].append({'module':'figures','code':'figure_export_unavailable','message':str(exc)[:300]})
                output['status']='completed_with_warnings'
            output['timing']['figure_export_seconds']=time.perf_counter()-figure_start
            output['timing']['scope']+='; excludes queue wait and figure export'
            with LOCK:
                get(session_id)
                write_json(directory(session_id)/"result.json", output)
                update(session_id, status=output["status"], stage="finished", duration_seconds=output["duration_samples"]/16000)
            from .pilot import refresh_checkpoints
            refresh_checkpoints()
        except FileNotFoundError as exc:
            with LOCK:
                if not get(session_id, True).get("deleted"):
                    update(session_id, status="failed", error=str(exc)[:500])
        except Exception as exc:
            with LOCK:
                if not get(session_id, True).get("deleted"):
                    update(session_id, status="failed", error=str(exc)[:500])
        finally:
            with LOCK: ACTIVE.discard(session_id)
    WORKER.submit(work)
    return get(session_id)
