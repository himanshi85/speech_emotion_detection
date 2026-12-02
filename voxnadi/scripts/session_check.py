"""Measured HTTP/WebSocket verification. Synthetic repetitions are technical fixtures only."""
import argparse
import csv
import io
import json
import struct
import time
from pathlib import Path
import numpy as np
import requests
from websockets.sync.client import connect
from abi.audio import load_audio,RATE
from abi.common import location,now,read_json,write_json

parser=argparse.ArgumentParser()
parser.add_argument('--seconds',type=int,default=5)
parser.add_argument('--realtime',action='store_true')
parser.add_argument('--base',default='http://127.0.0.1:8000')
args=parser.parse_args()
base=args.base
progress_name='endurance_progress.json' if args.seconds==1800 else 'session_progress.json'
def request(method,path,**kwargs):
    response=requests.request(method,base+path,timeout=30,**kwargs);response.raise_for_status();return response

manifest=read_json(location('data/manifests/corpus.json'))
sample=next(r for r in manifest['records'] if r['split']=='validation' and r['duration_seconds']>4)
audio,_=load_audio(location(sample['path']))
cycle=np.concatenate([audio,np.zeros(max(0,12*RATE-len(audio)),dtype=np.float32)])
session=request('POST','/api/sessions',json={'name':f'Verification · synthetic {args.seconds}s endurance','source':'verification','language':'en'}).json()
sid=session['id']; start=time.perf_counter(); latency=[]; updates={}; stats=[];scored_emotions=[]
print(f'Started {sid}; technical repeated-clip fixture; realtime={args.realtime}',flush=True)
with connect(base.replace('http','ws',1)+f'/api/sessions/{sid}/live',origin=base,max_size=4*1024*1024,open_timeout=30) as ws:
    ws.send(json.dumps({'type':'start','sample_rate':RATE})); assert json.loads(ws.recv(timeout=30))['type']=='ready'
    for seq in range(args.seconds):
        offset=seq*RATE; indexes=(np.arange(RATE)+offset)%len(cycle)
        payload=(np.clip(cycle[indexes],-1,1)*32767).astype('<i2').tobytes()
        packet=struct.pack('<IQI',seq,offset,len(payload))+payload
        t=time.perf_counter();ws.send(packet)
        while True:
            result=json.loads(ws.recv(timeout=60));updates[result['type']]=updates.get(result['type'],0)+1
            if result['type']=='emotion' and result.get('score') is not None:scored_emotions.append(result)
            if result['type']=='error':raise RuntimeError(result['message'])
            if result['type']=='ack' and result['seq']==seq:break
        latency.append(time.perf_counter()-t)
        if seq==0:
            ws.send(packet)
            duplicate=json.loads(ws.recv(timeout=30));assert duplicate.get('duplicate')
        if seq%60==0:
            stats.append({'elapsed_seconds':time.perf_counter()-start,**request('GET','/api/health').json()})
            write_json(location('artifacts/verification',progress_name),{'session_id':sid,'status':'recording','audio_seconds':seq+1,'target_seconds':args.seconds,'wall_seconds':time.perf_counter()-start,'realtime':args.realtime})
            print(f'{seq+1}/{args.seconds}s captured; max ack {max(latency):.3f}s',flush=True)
        if args.realtime:
            delay=start+seq+1-time.perf_counter()
            if delay>0:time.sleep(delay)
    ws.send(json.dumps({'type':'stop'}))
    while True:
        message=json.loads(ws.recv(timeout=60))
        if message['type']=='emotion' and message.get('score') is not None:scored_emotions.append(message)
        if message['type']=='saved':break
capture_wall=time.perf_counter()-start
print(f'Capture saved after {capture_wall:.1f}s; waiting for final analysis',flush=True)
deadline=time.perf_counter()+3600
while time.perf_counter()<deadline:
    saved=request('GET',f'/api/sessions/{sid}').json()
    if saved['status'] in {'completed','completed_with_warnings','failed'}:break
    time.sleep(5)
if saved['status']=='failed':raise RuntimeError(saved.get('error'))
result=request('GET',f'/api/sessions/{sid}/result').json()
export=request('GET',f'/api/sessions/{sid}/export/json').json()
csv_text=request('GET',f'/api/sessions/{sid}/export/csv').text
assert result['duration_samples']==args.seconds*RATE
assert export['analysis']['metrics']==result['metrics']
assert result['metrics']['missing_seconds']==0
assert saved['capture_interrupted'] is False
assert result['stage_status'].get('vad')=='completed'
assert all(result['stage_status'].get(stage)=='completed' for stage in ('vad','diarization','emotion','acoustics','transcription')),result['stage_status']
for name in ('speech_seconds','overlap_seconds','duration_seconds'):
    rows=list(csv.DictReader(io.StringIO(csv_text)))
    assert float(next(r['value'] for r in rows if r['section']=='summary' and r['label_or_measure']==name))==result['metrics'][name]
evidence={'created_at':now(),'session_id':sid,'passed':True,'audio_seconds':args.seconds,'capture_wall_seconds':capture_wall,
          'realtime':args.realtime,'fixture':'One validation utterance repeated with silence for technical load only; not natural conversation, not used for scientific temporal or multilingual results.',
          'source_clip':sample['clip_id'],'stage_status':result['stage_status'],'timing':result['timing'],'updates':updates,
          'ack_seconds':{'median':float(np.median(latency)),'p95':float(np.percentile(latency,95)),'max':max(latency)},
          'process_memory':stats,'exports_reconciled':True,'duration_samples':result['duration_samples'],'warnings':result['warnings']}
evidence['scored_provisional_emotion_updates']=scored_emotions
name='endurance.json' if args.seconds==1800 and args.realtime else 'session_smoke.json'
write_json(location('artifacts/verification',name),evidence)
write_json(location('artifacts/verification',progress_name),{'session_id':sid,'status':'completed','audio_seconds':args.seconds,'target_seconds':args.seconds,'wall_seconds':capture_wall,'realtime':args.realtime})
print(json.dumps(evidence,indent=2),flush=True)
