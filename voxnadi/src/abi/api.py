from __future__ import annotations
import json
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from . import sessions
from .audio import load_audio, write_canonical
from .common import asset_path, location, read_json, sha256, write_json
from . import checkpoints, pilot
from .training import runs
from .language_models import PROFILE as LANGUAGE_PROFILE


@asynccontextmanager
async def lifespan(app):
    sessions.recover()
    yield


app=FastAPI(title='VoxNadi',version='0.1.0',lifespan=lifespan)
EXPERIMENTS = {'hindi-emotion-v1': 'Hindi', 'gujarati-emotion-v1': 'Gujarati'}


def allowed_origin(origin):
    if not origin: return True
    parsed=urlsplit(origin)
    return parsed.scheme in {'http','https'} and parsed.hostname in {'127.0.0.1','localhost','[::1]','::1'}


@app.middleware('http')
async def local_requests(request: Request,call_next):
    if request.url.hostname not in {'127.0.0.1','localhost','::1','testserver'} or not allowed_origin(request.headers.get('origin')):
        return JSONResponse({'detail':'This application accepts local requests only'},status_code=403)
    response=await call_next(request)
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Referrer-Policy']='same-origin'
    response.headers['Cache-Control']='no-store'
    return response


@app.exception_handler(FileNotFoundError)
async def missing(request,exc): return JSONResponse({'detail':str(exc)},status_code=404)


@app.exception_handler(ValueError)
async def invalid(request,exc): return JSONResponse({'detail':str(exc)},status_code=400)


@app.get('/api/health')
def health():
    import resource,sys
    return {'status':'ok','selection_frozen':location('artifacts/selection.json').exists(),
            'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)}


@app.get('/api/overview')
def overview():
    latest=read_json(location('artifacts/evaluations/latest.json'))
    experiments = [
        {'id': identifier, 'language': language}
        for identifier, language in EXPERIMENTS.items()
        if (experiment_root(identifier) / 'artifacts/evaluations/latest.json').is_file()
    ]
    return {'checkpoints':checkpoints.state(),'audit':read_json(location('artifacts/datasets/audit.json')),
            'selection':read_json(location('artifacts/selection.json')),'runs':[{k:v for k,v in r.items() if k!='history'} for r in runs()],
            'evaluation':read_json(location(latest['path'])) if latest else None,'pilot':pilot.initialise(),
            'experiments': experiments,
            'hindi_experiment_available': any(study['id'] == 'hindi-emotion-v1' for study in experiments)}


def experiment_root(experiment: str | None) -> Path:
    if experiment is None:
        return location()
    if experiment not in EXPERIMENTS:
        raise FileNotFoundError('Unknown experiment')
    return location('artifacts/experiments', experiment)


@app.get('/api/experiments/{experiment}')
def experiment_overview(experiment: str):
    root = experiment_root(experiment)
    latest = read_json(root / 'artifacts/evaluations/latest.json')
    if not latest:
        raise FileNotFoundError('Completed experiment results are unavailable')
    evaluation = read_json(root / latest['path'])
    selection = read_json(root / 'artifacts/selection.json')
    selected = root / 'artifacts/runs' / selection['deployment_run_id']
    return {
        'runs': [{k: v for k, v in run.items() if k != 'history'} for run in runs(root)],
        'selection': selection,
        'evaluation': {'aggregate': evaluation['aggregate']},
        'language': EXPERIMENTS[experiment],
        'test_speakers': evaluation['results'][0]['uncertainty']['speakers'],
        'predictions_available': (selected / 'validation_predictions.json').is_file(),
    }


@app.get('/api/runs/{run_id}')
def run_detail(run_id: str, experiment: str | None = None):
    candidates = [r for r in runs(experiment_root(experiment)) if r['run_id'] == run_id]
    if not candidates: raise FileNotFoundError('Run not found')
    return candidates[0]


@app.get('/api/runs/{run_id}/predictions')
def predictions(run_id: str, split: str = 'validation', errors_only: bool = False, experiment: str | None = None):
    run_detail(run_id, experiment)
    root = experiment_root(experiment)
    if split=='validation': path = root / 'artifacts/runs' / run_id / 'validation_predictions.json'
    elif split in {'test','external_test'}:
        latest = read_json(root / 'artifacts/evaluations/latest.json')
        if not latest: raise FileNotFoundError('Sealed tests have not been opened')
        path = (root / latest['path']).parent / run_id / split / 'predictions.json'
    else: raise ValueError('Unknown prediction partition')
    values=read_json(path)
    if values is None: raise FileNotFoundError('Predictions are unavailable')
    return [v for v in values if not errors_only or v['true_label']!=v['predicted_label']]


@app.get('/api/clips/{clip_id}/audio')
def clip_audio(clip_id: str, experiment: str | None = None):
    root = experiment_root(experiment)
    corpus = read_json(root / 'data/manifests/corpus.json', {})
    record=next((r for r in corpus.get('records',[]) if r['clip_id']==clip_id),None)
    if not record: raise FileNotFoundError('Unknown recording')
    path = (root / record['path']).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise FileNotFoundError('Original audio is unavailable in this copy of the experiment')
    return FileResponse(path, media_type='audio/wav')


@app.get('/api/artifacts/{path:path}')
def artifact(path:str):
    parts=Path(path).parts
    if len(parts)>1 and parts[0]=='sessions': sessions.get(parts[1])
    value=asset_path('artifacts/'+path)
    allowed=value.suffix in {'.json','.csv','.svg','.png','.md'} or (value.suffix=='.docx' and value.is_relative_to(location('artifacts/thesis').resolve()))
    if not value.is_relative_to(location('artifacts').resolve()) or not allowed or not value.is_file():
        raise FileNotFoundError('Unknown evidence file')
    return FileResponse(value)


@app.get('/api/sessions')
def list_sessions(): return sessions.all_sessions()


@app.post('/api/sessions')
def create_session(body:dict=Body(...)):
    return sessions.create(body.get('language','en'),body.get('name','Conversation'),body.get('source','upload'),body.get('model_profile',LANGUAGE_PROFILE))


@app.get('/api/sessions/{sid}')
def session(sid:str): return sessions.get(sid)


@app.delete('/api/sessions/{sid}')
def remove_session(sid:str):
    sessions.delete(sid); return {'deleted':True}


@app.put('/api/sessions/{sid}/audio')
async def upload(sid:str,request:Request):
    import asyncio
    session=sessions.get(sid)
    with sessions.LOCK:
        if session['status']!='empty' or sid in sessions.ACTIVE: raise ValueError('Use a new empty session for each recording')
        sessions.ACTIVE.add(sid)
    folder=sessions.directory(sid); temporary=folder/'upload.bin'; size=0
    try:
        with temporary.open('wb') as f:
            async for chunk in request.stream():
                size+=len(chunk)
                if size>250*1024*1024: raise ValueError('Upload exceeds 250 MB')
                f.write(chunk)
        audio,metadata=await asyncio.to_thread(load_audio,temporary,max_seconds=1800)
        if len(audio)>30*60*16000: raise ValueError('Recording exceeds 30 minutes')
        write_canonical(folder/'input.wav',audio)
        return sessions.update(sid,status='uploaded',duration_seconds=len(audio)/16000,original_filename=request.headers.get('x-filename','recording')[:160],
                               upload_sha256=sha256(temporary),upload_metadata=metadata)
    except Exception:
        (folder/'input.wav').unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)
        with sessions.LOCK: sessions.ACTIVE.discard(sid)


@app.post('/api/sessions/{sid}/analyse')
def analyse_session(sid:str,body:dict=Body(default={})):
    return sessions.queue(sid,run_asr=bool(body.get('transcription',True)))


@app.get('/api/sessions/{sid}/result')
def result(sid:str):
    from .reporting import result_with_transcript_rows
    return result_with_transcript_rows(sessions.result(sid))


@app.get('/api/sessions/{sid}/audio')
def session_audio(sid:str):
    sessions.get(sid); path=sessions.directory(sid)/'input.wav'
    if not path.exists(): raise FileNotFoundError('Audio is unavailable')
    return FileResponse(path,media_type='audio/wav')


@app.get('/api/sessions/{sid}/export/{kind}')
def export(sid:str,kind:str):
    from .reporting import result_with_transcript_rows,session_csv,session_html
    session=sessions.get(sid); result=sessions.result(sid)
    if kind=='json': return Response(json.dumps({'session':session,'analysis':result_with_transcript_rows(result)},ensure_ascii=False,allow_nan=False),media_type='application/json',headers={'Content-Disposition':f'attachment; filename="{sid}.json"'})
    if kind=='csv': return Response(session_csv(session,result),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="{sid}.csv"'})
    if kind=='report': return HTMLResponse(session_html(session,result))
    raise FileNotFoundError('Unknown export format')


@app.get('/api/sessions/{sid}/annotation-template')
def annotation_template(sid:str):
    sessions.get(sid)
    return Response(json.dumps(pilot.annotation_template(sid),indent=2),media_type='application/json',headers={'Content-Disposition':f'attachment; filename="annotation_{sid}.json"'})


@app.post('/api/sessions/{sid}/annotations')
def annotation(sid:str,body:dict=Body(...)):
    from .common import fingerprint,now
    session=sessions.get(sid)
    if body.get('session_id')!=sid: raise ValueError('Annotation session ID differs from recording')
    duration=round(session.get('duration_seconds',0)*16000)
    pilot.validate_annotation(body,duration)
    role=body['annotator_id']; folder=sessions.directory(sid)/'annotations'
    write_json(folder/'history'/f'{role}_{fingerprint(body)[:16]}.json',body)
    write_json(folder/f'{role}.json',body)
    pilot.refresh_checkpoints()
    return {'saved':True,'role':role,'segments':len(body['segments']),'words':len(body['words']),'annotation_id':fingerprint(body),'saved_at':now()}


@app.get('/api/pilot')
def pilot_registry(): return pilot.initialise()


@app.post('/api/pilot/register')
def register_pilot(body:dict=Body(...)):
    data=sessions.get(body.get('audio_session_id',''))
    slot=next((s for s in pilot.initialise()['sessions'] if s['session_id']==body.get('session_id')),None)
    if not slot or data['language']!=slot['language']: raise ValueError('Pilot slot must match the recording language')
    if data.get('source')=='verification': raise ValueError('Technical verification fixtures cannot be registered as natural pilot conversations')
    return pilot.register(body['session_id'],body.get('participant_ids',[]),data['id'])


@app.post('/api/pilot/{slot_id}/evaluate')
def pilot_evaluate(slot_id:str):
    # Explicitly invoked; expensive work is serialised outside the HTTP request.
    from .scoring import evaluate_pilot
    slot=next((s for s in pilot.initialise()['sessions'] if s['session_id']==slot_id),None)
    if not slot or not slot.get('audio_session_id'): raise ValueError('Register the pilot recording first')
    sid=slot['audio_session_id']
    with sessions.LOCK:
        if sid in sessions.ACTIVE: raise ValueError('Session already has active work')
        sessions.ACTIVE.add(sid)
    def work():
        try:
            evaluate_pilot(slot_id)
            write_json(location('artifacts/pilot',slot_id,'job.json'),{'status':'completed'})
        except Exception as exc:
            write_json(location('artifacts/pilot',slot_id,'job.json'),{'status':'failed','error':str(exc)[:500]})
        finally:
            with sessions.LOCK: sessions.ACTIVE.discard(sid)
    write_json(location('artifacts/pilot',slot_id,'job.json'),{'status':'queued'})
    sessions.WORKER.submit(work)
    return {'status':'queued','poll':f'/api/artifacts/pilot/{slot_id}/job.json'}


@app.websocket('/api/sessions/{sid}/live')
async def websocket(websocket:WebSocket,sid:str):
    if not allowed_origin(websocket.headers.get('origin')):
        await websocket.close(code=1008); return
    from .live import capture
    await capture(websocket,sid)


@app.post('/api/thesis')
def build_thesis():
    from .reporting import thesis_package
    thesis_package(); return {'path':'/api/artifacts/thesis/Measured_Results.md'}


STATIC=Path(__file__).parent/'web'
app.mount('/static',StaticFiles(directory=STATIC,check_dir=False),name='static')


@app.get('/',response_class=HTMLResponse)
def index(): return (STATIC/'index.html').read_text()
