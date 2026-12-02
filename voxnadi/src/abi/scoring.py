from __future__ import annotations
import re
import time
import unicodedata
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import cohen_kappa_score
from .audio import RATE, load_audio
from .common import LABELS, fingerprint, location, now, read_json, sha256, write_csv, write_json
from .training import metrics
from .analytics import union

FRAME = 320  # 20 ms; zero collar; overlap is scored.


def activity(segments, duration, speaker=False):
    ids = sorted({s["speaker_id"] for s in segments}) if speaker else ["speech"]
    values = np.zeros(((duration+FRAME-1)//FRAME, len(ids)), dtype=bool)
    centers = np.arange(len(values))*FRAME + FRAME/2
    for s in segments:
        mask = (centers >= s["start_sample"]) & (centers < s["end_sample"]) & (centers < duration)
        values[mask, ids.index(s["speaker_id"]) if speaker else 0] = True
    return values, ids


def binary_scores(reference, hypothesis):
    reference, hypothesis = np.asarray(reference, bool), np.asarray(hypothesis, bool)
    tp = int(np.sum(reference & hypothesis)); fp = int(np.sum(~reference & hypothesis)); fn = int(np.sum(reference & ~hypothesis))
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else 0.
    return {"precision":precision,"recall":recall,"f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,"tp_frames":tp,"fp_frames":fp,"fn_frames":fn}


def diarization_error(reference, hypothesis, duration):
    r, rids = activity(reference,duration,True); h, hids = activity(hypothesis,duration,True)
    common = r.astype(np.int64).T @ h.astype(np.int64)
    ri, hi = linear_sum_assignment(-common) if common.size else ([],[])
    correct = np.zeros(len(r), dtype=int)
    mapping = {}
    for a,b in zip(ri,hi):
        correct += r[:,a] & h[:,b]; mapping[hids[b]] = rids[a]
    nr, nh = r.sum(axis=1), h.sum(axis=1)
    missed = np.maximum(nr-nh,0).sum(); false = np.maximum(nh-nr,0).sum()
    confusion = (np.minimum(nr,nh)-correct).sum(); denominator = int(nr.sum())
    return {"der":float((missed+false+confusion)/denominator) if denominator else None,
            "missed_speaker_seconds":float(missed*FRAME/RATE),"false_speaker_seconds":float(false*FRAME/RATE),
            "confused_speaker_seconds":float(confusion*FRAME/RATE),"reference_speaker_seconds":denominator*FRAME/RATE,
            "mapping":mapping,"frame_seconds":.02,"collar_seconds":0.,"overlap_scored":True}


def event_f1(reference, hypothesis, tolerance=.2):
    # Match maximum cardinality first, then prefer closer events.
    if not reference or not hypothesis:
        matches=0
    else:
        distances=np.abs(np.asarray(reference)[:,None]-np.asarray(hypothesis)[None,:])
        cost=np.where(distances<=tolerance,distances,1e6)
        a,b=linear_sum_assignment(cost); matches=int(np.sum(cost[a,b]<=tolerance))
    return {"f1":2*matches/(len(reference)+len(hypothesis)) if reference or hypothesis else 1.,
            "matched":matches,"reference_events":len(reference),"predicted_events":len(hypothesis),"tolerance_seconds":tolerance}


def edit_distance(a,b):
    previous=list(range(len(b)+1))
    for i, x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1): current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous=current
    return previous[-1]


def normalise_text(text):
    text=unicodedata.normalize("NFC",text).casefold()
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split())


def transcript_error(reference,hypothesis):
    r,h=normalise_text(reference),normalise_text(hypothesis)
    rw,hw=r.split(),h.split(); rc,hc="".join(r.split()),"".join(h.split())
    return {"wer":edit_distance(rw,hw)/len(rw) if rw else None,"cer":edit_distance(rc,hc)/len(rc) if rc else None,
            "reference_words":len(rw),"reference_characters":len(rc),"normalisation":"Unicode NFC, casefold, punctuation to spaces; CER excludes whitespace"}


def emotion_truth(segments,duration):
    n=(duration+FRAME-1)//FRAME; values=np.full(n,-1,dtype=int); centers=np.arange(n)*FRAME+FRAME/2
    for i,p in enumerate(centers):
        active=[s for s in segments if s["start_sample"]<=p<s["end_sample"]]
        if len(active)==1 and active[0].get("emotion") in LABELS:
            values[i]=LABELS.index(active[0]["emotion"])
    return values


def score_emotions(reference,windows,duration):
    y=emotion_truth(reference,duration); predicted=np.full(len(y),-1,dtype=int); centers=np.arange(len(y))*FRAME+FRAME/2
    from .common import config
    for i,p in enumerate(centers):
        rows=[w for w in windows if w.get("eligible") and w.get("scores") is not None and w["start_sample"]<=p<w["end_sample"]]
        if rows:
            scores=np.mean([w["scores"] for w in rows],axis=0)
            if scores.max()>=config()["inference"]["score_threshold"]: predicted[i]=int(scores.argmax())
    valid=(y>=0); covered=valid&(predicted>=0)
    result=metrics(y[covered],predicted[covered]) if covered.any() else {"macro_f1":None,"uar":None,"accuracy":None}
    # Score on covered frames AND all labeled frames with abstentions counted as errors.
    all_f1=[]; all_recalls=[]
    for label in range(4):
        tp=np.sum(valid&(y==label)&(predicted==label)); fp=np.sum(valid&(y!=label)&(predicted==label)); fn=np.sum(valid&(y==label)&(predicted!=label))
        all_f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
        all_recalls.append(tp/(tp+fn) if tp+fn else 0.)
    changes=int(np.sum((predicted[1:]!=predicted[:-1])&(predicted[1:]>=0)&(predicted[:-1]>=0)))
    return {"covered_frame_metrics":result,"all_labeled_macro_f1":float(np.mean(all_f1)) if valid.any() else None,
            "all_labeled_uar":float(np.mean(all_recalls)) if valid.any() else None,
            "coverage":float(covered.sum()/valid.sum()) if valid.any() else None,
            "labeled_seconds":int(valid.sum())*.02,"covered_seconds":int(covered.sum())*.02,
            "label_switches_per_minute":changes/(duration/RATE/60),"frame_seconds":.02,
            "score_scope":"single-speaker non-uncertain reference frames; overlapping windows averaged, not independent samples",
            "window_availability_delay_seconds_mean":float(np.mean([(w['end_sample']-w['start_sample'])/RATE for w in windows if w.get('eligible')])) if any(w.get('eligible') for w in windows) else None}


def annotation_agreement(first,second,duration):
    y,z=emotion_truth(first['segments'],duration),emotion_truth(second['segments'],duration)
    common=(y>=0)&(z>=0)
    kappa=float(cohen_kappa_score(y[common],z[common],labels=list(range(4)))) if common.any() and len(set(y[common])|set(z[common]))>1 else None
    return {"emotion_agreement":float(np.mean(y[common]==z[common])) if common.any() else None,"emotion_kappa":kappa,
            "common_labeled_seconds":int(common.sum())*.02,"speaker_activity_der":diarization_error(first['segments'],second['segments'],duration),
            "speech_frame_agreement":binary_scores(activity(first['segments'],duration)[0][:,0],activity(second['segments'],duration)[0][:,0]),
            "scope":"20 ms frames; no overlapping-frame independence or confidence interval assumed"}


def evaluate_pilot(slot_id):
    from . import pilot,sessions
    from .pipeline import emotion_windows
    from .evaluation import validate_selection
    selection=validate_selection(); registry=pilot.initialise()
    slot=next((s for s in registry['sessions'] if s['session_id']==slot_id),None)
    if not slot or not slot['audio_session_id'] or len(slot['participant_ids'])!=2:
        raise ValueError("Register a real continuous pilot recording and its two participant IDs first")
    sid=slot['audio_session_id']; session=sessions.get(sid); result=sessions.result(sid); duration=result['duration_samples']
    if session.get('source')=='verification':raise ValueError('Technical fixtures cannot supply natural-conversation pilot evidence')
    if result.get('gaps'):raise ValueError('Pilot scoring requires a complete recording without missing audio. Upload the complete source recording or collect a new continuous recording.')
    if session['language']!=slot['language']: raise ValueError("Pilot slot and recording languages differ")
    annotations={}
    for role in ('rater_1','rater_2','adjudicated'):
        path=sessions.directory(sid)/'annotations'/f'{role}.json'
        annotation=read_json(path)
        if not annotation: raise ValueError(f"Missing independent/adjudicated annotation: {role}")
        pilot.validate_annotation(annotation,duration)
        if annotation.get('session_id')!=sid or annotation.get('annotator_id')!=role:
            raise ValueError('Annotation identity disagrees with the pilot recording or rater role')
        if annotation.get('complete') is not True:
            raise ValueError('Each rater must declare complete=true after reviewing the entire recording')
        if not annotation['segments'] or not annotation['words']:
            raise ValueError("Pilot speech and transcript labels must be nonempty before evaluation")
        if any(s['speaker_id'] not in slot['participant_ids'] for s in annotation['segments']):
            raise ValueError("Reference speaker IDs must match the anonymous participant registry")
        annotations[role]=annotation
    ref=annotations['adjudicated']; audio,_=load_audio(sessions.directory(sid)/'input.wav')
    hypotheses=result['speakers']; reference=ref['segments']
    r=activity(reference,duration)[0][:,0]; h=activity(result['speech'],duration)[0][:,0]
    r_activity=activity(reference,duration,True)[0]; h_activity=activity(hypotheses,duration,True)[0]
    if (result.get('model_manifest',{}).get('ser_selection') or {}).get('selection_id')!=selection['selection_id']:
        raise ValueError('Saved session analysis belongs to another frozen model selection')
    transcript=' '.join(w['text'] for w in sorted(ref['words'],key=lambda w:(w['start_sample'],w['end_sample'])))
    prediction=' '.join(w['text'] for w in sorted((result.get('transcript') or {}).get('words',[]),key=lambda w:(w['start_sample'],w['end_sample'])))
    from .analytics import conversation_metrics,attribute
    reference_words=[{**w,'speaker_id':w.get('speaker_id') or attribute(w['start_sample'],w['end_sample'],reference)} for w in ref['words']]
    reference_speech=[{'start_sample':a,'end_sample':b} for a,b in union([(s['start_sample'],s['end_sample']) for s in reference])]
    reference_metrics=conversation_metrics(duration,reference_speech,reference,[],words=reference_words)
    ablations=[]
    for policy in ('fixed','vad'):
        for smoothing in (False,True):
            start=time.perf_counter()
            windows=emotion_windows(audio,result['speech'],hypotheses,policy=policy,smooth=smoothing,gaps=[(g['start_sample'],g['end_sample']) for g in result.get('gaps',[])])
            ablations.append({'window_policy':policy,'speaker_smoothing':smoothing,'processing_seconds':time.perf_counter()-start,
                              **score_emotions(reference,windows,duration),'windows':windows})
    result_data={'schema_version':1,'created_at':now(),'pilot_slot':slot,'selection_id':selection['selection_id'],
                 'input_sha256':result['input_sha256'],'annotation_ids':{k:fingerprint(v) for k,v in annotations.items()},
                 'analysis_id':fingerprint(result),
                 'agreement':annotation_agreement(annotations['rater_1'],annotations['rater_2'],duration),
                 'vad':binary_scores(r,h),'der':diarization_error(reference,hypotheses,duration),
                 'overlap':binary_scores(r_activity.sum(axis=1)>=2,h_activity.sum(axis=1)>=2),
                 'speech_onsets':event_f1([a/RATE for a,b in union([(s['start_sample'],s['end_sample']) for s in reference])],[s['start_sample']/RATE for s in result['speech']]),
                 'transcription':transcript_error(transcript,prediction),'ablations':ablations,
                 'reference_behaviour':reference_metrics,'predicted_behaviour':result['metrics'],
                 'transcript_scope':'Chronological word onset order, including overlap; simultaneous speech can make transcript ordering ambiguous.',
                 'uncertainty':{'available':False,'reason':'Single session; no independent-window confidence interval. Aggregate by independent sessions when sufficient sessions exist.'}}
    out=location('artifacts/pilot',slot_id); write_json(out/'evaluation.json',result_data)
    write_csv(out/'ablation.csv',[{k:v for k,v in a.items() if k not in {'windows','covered_frame_metrics'}} for a in ablations])
    pilot.refresh_checkpoints()
    return result_data
