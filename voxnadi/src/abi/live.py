from __future__ import annotations
import asyncio
import hashlib
import json
import struct
import time
import wave
import numpy as np
import soxr
from fastapi import WebSocket, WebSocketDisconnect
from . import sessions
from .audio import RATE
from .common import LABELS, config
from .pipeline import LiveVAD, ser_engine


def decode_packet(packet, expected_seq, expected_offset, seen):
    if len(packet)<16: raise ValueError("Audio packet header is incomplete")
    seq, offset, length=struct.unpack('<IQI',packet[:16]); payload=packet[16:]
    if length!=len(payload) or length%2 or length>192000:
        raise ValueError("Invalid PCM16 audio packet size")
    checksum=hashlib.sha256(packet).hexdigest()
    if seq<expected_seq:
        if seen.get(seq)!=checksum: raise ValueError("Conflicting or expired duplicate audio packet")
        return seq,offset,None,checksum
    if offset<expected_offset: raise ValueError("Audio offsets must increase without overlap")
    return seq,offset,np.frombuffer(payload,dtype='<i2').astype(np.float32)/32768.,checksum


async def capture(websocket: WebSocket, session_id: str):
    await websocket.accept()
    output=None; n=0; gaps=[]; stop_reason='connection_interrupted'; prediction_task=None
    try:
        data=sessions.get(session_id)
        if data['status']!='empty' or session_id in sessions.ACTIVE: raise ValueError("Start a new empty microphone session")
        with sessions.LOCK: sessions.ACTIVE.add(session_id)
        start=await asyncio.wait_for(websocket.receive_json(),15)
        rate=start.get('sample_rate')
        if start.get('type')!='start' or type(rate) is not int or not 8000<=rate<=96000:
            raise ValueError("Start must declare a valid microphone sample rate")
        resampler=soxr.ResampleStream(rate,RATE,1,dtype='float32',quality='HQ')
        vad=await asyncio.to_thread(LiveVAD)
        output=wave.open(str(sessions.directory(session_id)/'input.wav'),'wb')
        output.setnchannels(1); output.setsampwidth(2); output.setframerate(RATE)
        sessions.update(session_id,status='recording',capture_sample_rate=rate)
        await websocket.send_json({'type':'ready','session_id':session_id,'sample_rate':RATE,'speaker_status':'pending_final_analysis','transcription_status':'pending_final_analysis'})
        expected_seq=0; expected_offset=0; seen={}; recent=np.empty(0,dtype=np.float32); last_prediction=0
        async def send_prediction(values,begin,end,regions):
            if data.get('model_profile','stable') != 'stable':
                await websocket.send_json({'type':'emotion','label':'pending_final_analysis','end_sample':end,'provisional':True})
                return
            speech=sum(max(0,min(end,r['end_sample'])-max(begin,r['start_sample'])) for r in regions)
            if speech<config()['inference']['minimum_speech_seconds']*RATE:
                await websocket.send_json({'type':'emotion','label':'insufficient_evidence','end_sample':end,'provisional':True}); return
            probabilities=await asyncio.to_thread(lambda:ser_engine().predict(values))
            score=float(probabilities.max())
            await websocket.send_json({'type':'emotion','label':LABELS[int(probabilities.argmax())] if score>=config()['inference']['score_threshold'] else 'unknown',
                                       'scores':probabilities.tolist(),'score':score,'end_sample':end,'speaker_id':None,'provisional':True})
        while True:
            message=await asyncio.wait_for(websocket.receive(),30)
            if message['type']=='websocket.disconnect': raise WebSocketDisconnect()
            if message.get('text') is not None:
                control=json.loads(message['text'])
                if control.get('type')=='stop': stop_reason='normal'; break
                raise ValueError("Unsupported capture control")
            packet=message.get('bytes')
            if packet is None: raise ValueError("Expected PCM16 audio packet")
            seq,offset,samples,checksum=decode_packet(packet,expected_seq,expected_offset,seen)
            if samples is None:
                await websocket.send_json({'type':'ack','seq':seq,'duplicate':True,'end_sample':n}); continue
            missing=offset-expected_offset
            if len(samples)>2*rate:raise ValueError('Live packets must contain at most two seconds of audio')
            if missing>10*rate: raise ValueError("Capture gap exceeds ten seconds; restart the recording")
            if offset+len(samples)>30*60*rate: stop_reason='duration_limit'; break
            if missing:
                gap_start=int(round(expected_offset*RATE/rate)); gap_end=int(round(offset*RATE/rate))
                gaps.append((gap_start,gap_end)); samples=np.concatenate([np.zeros(missing,dtype=np.float32),samples])
                # Reset VAD at discontinuities. Final VAD will use the explicit missing-audio mask.
                vad=await asyncio.to_thread(LiveVAD)
                vad.frames=n; vad.iterator.current_sample=n
            canonical=resampler.resample_chunk(samples,last=False)
            # Update the WAV header on each packet, so a process interruption
            # retains the full written prefix rather than the first packet only.
            output.writeframes((np.clip(canonical,-1,1)*32767).astype('<i2').tobytes()); n+=len(canonical)
            events=await asyncio.to_thread(vad.feed,canonical)
            recent=np.concatenate([recent,canonical])[-4*RATE:]
            for event in events: await websocket.send_json(event|{'provisional':True})
            ends=[event['sample'] for event in events if event['type']=='speech.end']
            if len(recent)>=int(1.5*RATE) and (ends or n-last_prediction>=config()['inference']['hop_seconds']*RATE) and (prediction_task is None or prediction_task.done()):
                if prediction_task is not None: prediction_task.result()
                end=min(n,max(ends)) if ends else n
                begin=max(n-len(recent),end-3*RATE)
                values=recent[begin-(n-len(recent)):end-(n-len(recent))].copy()
                last_prediction=n;prediction_task=asyncio.create_task(send_prediction(values,begin,end,vad.regions(n)))
            await websocket.send_json({'type':'ack','seq':seq,'end_sample':n,'rms':float(np.sqrt(np.mean(canonical**2))) if len(canonical) else 0.,'provisional':True})
            seen[seq]=checksum
            if len(seen)>256: seen.pop(min(seen))
            expected_seq=seq+1; expected_offset=offset+len(packet[16:])//2
        tail=resampler.resample_chunk(np.empty(0,dtype=np.float32),last=True)
        output.writeframes((np.clip(tail,-1,1)*32767).astype('<i2').tobytes()); n+=len(tail)
        await websocket.send_json({'type':'saved','duration_seconds':n/RATE,'session_id':session_id,'reconciliation':'queued'})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        stop_reason=str(exc)[:300]
        try: await websocket.send_json({'type':'error','message':stop_reason})
        except Exception: pass
    finally:
        if prediction_task:
            if not prediction_task.done(): prediction_task.cancel()
            try: await prediction_task
            except BaseException: pass
        if output: output.close()
        with sessions.LOCK: sessions.ACTIVE.discard(session_id)
        try:
            sessions.update(session_id,status='uploaded' if n else 'interrupted',duration_seconds=n/RATE,gaps=gaps,
                            capture_end_reason=stop_reason,capture_interrupted=stop_reason!='normal')
            if n: sessions.queue(session_id)
        except FileNotFoundError: pass
        try: await websocket.close()
        except Exception: pass
