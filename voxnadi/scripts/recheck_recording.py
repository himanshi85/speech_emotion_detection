"""Recheck a saved recording without replacing its original analysis or research results."""
from __future__ import annotations
import argparse
import copy
import numbers
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch
from abi import sessions
from abi.analytics import aggregate_emotions, attribute, emotion_distribution, smooth_emotions
from abi.audio import RATE, load_audio
from abi.common import LABELS, location, now, read_json, relative, sha256, write_csv, write_json
from abi.pipeline import analyse, emotion_windows


def compare(first, second, tolerance=1e-6):
    differences=[]; largest=0.
    def visit(a,b,path):
        nonlocal largest
        if isinstance(a,dict) and isinstance(b,dict):
            if a.keys()!=b.keys():differences.append(path+': keys differ')
            for key in a.keys() & b.keys():visit(a[key],b[key],path+'.'+key)
        elif isinstance(a,list) and isinstance(b,list):
            if len(a)!=len(b):differences.append(path+': lengths differ')
            for i,(x,y) in enumerate(zip(a,b)):visit(x,y,f'{path}[{i}]')
        elif isinstance(a,numbers.Real) and isinstance(b,numbers.Real) and not isinstance(a,bool) and not isinstance(b,bool):
            delta=abs(float(a)-float(b));largest=max(largest,delta)
            if not np.isfinite(delta) or delta>tolerance:differences.append(path+': numerical difference')
        elif type(a) is not type(b) or a!=b:
            differences.append(path+': value differs')
    visit(first,second,'result')
    return {'matches_within_tolerance':not differences,'exactly_equal':first==second,
            'absolute_tolerance':tolerance,'maximum_numeric_difference':largest,
            'difference_count':len(differences),'first_differences':differences[:12]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session-id',required=True)
    args=parser.parse_args();sid=args.session_id
    session=sessions.get(sid);original=sessions.result(sid)
    folder=sessions.directory(sid);audio_path=folder/'input.wav'
    if session.get('gaps') or original.get('gaps'):raise ValueError('Use a complete recording without missing audio for this check')
    torch.set_num_threads(4)
    selection=read_json(location('artifacts/selection.json'))
    protected=[audio_path,folder/'session.json',folder/'result.json',location('artifacts/selection.json'),
               location('configs/research.json'),location('artifacts/runs',selection['deployment_run_id'],'best.pt')]
    before={relative(path):sha256(path) for path in protected}
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=location('artifacts/verification/recording_rechecks',sid,stamp)
    private=location('data/rechecks',sid,stamp)
    print('Re-running the five analysis stages on the unchanged recording.',flush=True)
    with tempfile.TemporaryDirectory(prefix='abi-recheck-') as temporary:
        fresh=analyse(audio_path,session['language'],canonical_path=Path(temporary)/'canonical.wav',
                      run_asr=True,progress=lambda stage:print('Stage: '+stage,flush=True))
    write_json(private/'result.json',fresh)
    keys=('duration_samples','speech','speakers','emotions','emotion_timeline','acoustics','transcript','metrics','waveform','gaps','stage_status','model_manifest')
    comparison={key:compare(original.get(key),fresh.get(key)) for key in keys}
    print('Comparing fixed and VAD-aware windows with independent and causal predictions.',flush=True)
    audio,_=load_audio(audio_path)
    domain=[(r['start_sample'],r['end_sample']) for r in fresh['speech']]
    conditions=[]
    for policy in ('fixed','vad'):
        start=time.perf_counter()
        raw=emotion_windows(audio,fresh['speech'],fresh['speakers'],policy=policy,smooth=False)
        inference_seconds=time.perf_counter()-start
        for smoothing in (False,True):
            start=time.perf_counter()
            windows=smooth_emotions(copy.deepcopy(raw)) if smoothing else raw
            smoothing_seconds=time.perf_counter()-start if smoothing else 0.
            timeline=aggregate_emotions(windows,domain)
            changes=sum(a['end_sample']==b['start_sample'] and a['label'] in LABELS and b['label'] in LABELS and a['label']!=b['label'] for a,b in zip(timeline,timeline[1:]))
            conditions.append({'window_policy':policy,'speaker_smoothing':smoothing,
                'windows':windows,'timeline':timeline,'window_count':len(windows),
                'eligible_windows':sum(w['eligible'] for w in windows),
                'within_speech_label_changes':changes,
                'maximum_window_duration_seconds':max(((w['end_sample']-w['start_sample'])/RATE for w in windows),default=0),
                'feature_inference_seconds':inference_seconds,'smoothing_seconds':smoothing_seconds,
                **emotion_distribution(windows,domain)})
    for path in protected:
        if sha256(path)!=before[relative(path)]:raise ValueError('A protected original changed during the recheck: '+relative(path))
    assignments=[{'start_sample':s['start_sample'],'end_sample':s['end_sample'],
                  'speaker_id':attribute(s['start_sample'],s['end_sample'],fresh['speakers'])} for s in fresh['speech']]
    predicted_ids=sorted({s['speaker_id'] for s in fresh['speakers']})
    spans=sorted(fresh['speakers'],key=lambda s:s['start_sample'])
    longest_gap=max(((b['start_sample']-a['end_sample'])/RATE for a,b in zip(spans,spans[1:])),default=0)
    confirmation=read_json(location('artifacts/verification/microphone_speaker_confirmation.json'),{})
    confirmed_count=confirmation.get('actual_speaker_count_reported') if confirmation.get('audio_session_id')==sid else None
    result={'schema_version':1,'created_at':now(),'session_id':sid,
            'purpose':'Technical repeatability and unlabelled single-recording sensitivity check; not final pilot evaluation.',
            'input_sha256':before[relative(audio_path)],'selection_id':selection['selection_id'],
            'duration_seconds':len(audio)/RATE,'speaker_count_user_confirmed':confirmed_count,
            'speaker_count_predicted':len(predicted_ids),'speaker_ids':predicted_ids,
            'speaker_count_matches_user_report':len(predicted_ids)==confirmed_count if confirmed_count is not None else None,
            'speech_region_assignments':assignments,'speaker_activity_segments':len(spans),
            'longest_gap_between_speaker_segments_seconds':longest_gap,
            'repeatability':comparison,'repeatability_passed':all(v['matches_within_tolerance'] for v in comparison.values()),
            'fresh_stage_status':fresh['stage_status'],'fresh_warnings':fresh['warnings'],'fresh_timing':fresh['timing'],
            'original_input_and_analysis_unchanged':True,'protected_source_hashes':before,
            'private_fresh_analysis':relative(private/'result.json'),
            'conditions':[{k:v for k,v in c.items() if k not in {'windows','timeline'}} for c in conditions],
            'condition_timing_scope':'Warm SER feature extraction and classifier time measured once per window policy; both smoothing conditions reuse the same raw scores. Excludes VAD, diarization, ASR, plotting and queue wait.',
            'stability_definition':'Label changes only between adjacent covered four-class timeline intervals within uninterrupted detected speech. Silence and abstentions break the sequence. Fewer changes do not establish better accuracy.',
            'reference_metrics_available':False,'interpretation':'User confirms one voice. No independently timed speaker, transcript or emotion labels were provided. No DER, WER, emotion accuracy or ablation improvement is claimed. Two-speaker separation and the planned pilot checkpoints remain open.'}
    write_json(out/'summary.json',result)
    write_json(out/'conditions.json',{'session_id':sid,'conditions':conditions})
    write_csv(out/'conditions.csv',[{k:v for k,v in c.items() if k not in {'windows','timeline','seconds_by_label'}}|{f'{k}_seconds':v for k,v in c['seconds_by_label'].items()} for c in conditions])
    colors={'neutral':'#9aaca4','happy':'#cfad62','sad':'#7a9fb1','angry':'#c57d70','unknown':'#b5a3c5','insufficient_evidence':'#d5ddda'}
    fig,axes=plt.subplots(4,1,figsize=(12,5),sharex=True,layout='constrained')
    for axis,c in zip(axes,conditions):
        for row in c['timeline']:
            axis.broken_barh([(row['start_sample']/RATE,(row['end_sample']-row['start_sample'])/RATE)],(.15,.7),facecolors=colors[row['label']])
        axis.set_ylim(0,1);axis.set_yticks([]);axis.set_xlim(0,len(audio)/RATE)
        axis.set_ylabel(c['window_policy'].upper()+'\n'+('causal context' if c['speaker_smoothing'] else 'independent'),rotation=0,ha='right',va='center',fontsize=9)
        axis.spines[['top','right','left']].set_visible(False)
    axes[-1].set_xlabel('Time in original recording (seconds)')
    fig.suptitle('Same single voice and frozen classifier across four prediction conditions\nUnlabelled output comparison; blank intervals are non-speech',fontsize=11)
    fig.legend(handles=[Patch(facecolor=color,label=label.replace('_',' ')) for label,color in colors.items()],loc='outside lower center',ncol=6,fontsize=8)
    for suffix in ('svg','png'):fig.savefig(out/f'condition_timelines.{suffix}',dpi=300)
    plt.close(fig)
    lines=['# Same voice recording recheck','','This technical check reuses the original continuous 41-second microphone recording. It creates no new participant, training example or independent reference label.','',
        f"Full pipeline repeatability within absolute tolerance 0.000001: **{result['repeatability_passed']}**.",
        f"User-confirmed speaker count: {confirmed_count}; fresh detected speaker count: {len(predicted_ids)}.",
        f"The detected speaker label spans {len(spans)} activity segments, including a maximum intervening gap of {longest_gap:.3f} seconds.",
        f"Fresh processing time: {fresh['timing']['total_seconds']:.3f} seconds. Scope: {fresh['timing']['scope']}.",
        'Original recording, session, saved analysis, selected model and frozen settings were unchanged.','',
        '| Windows | Context | Eligible windows | Speech prediction coverage | Within-speech label changes | Neutral seconds | Happy seconds | Sad seconds | Angry seconds |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in conditions:
        lines.append(f"| {c['window_policy']} | {'causal' if c['speaker_smoothing'] else 'independent'} | {c['eligible_windows']}/{c['window_count']} | {c['coverage']:.1%} | {c['within_speech_label_changes']} | "+' | '.join(f"{c['seconds_by_label'][k]:.3f}" for k in LABELS)+' |')
    lines+=['',result['stability_definition'],'',result['interpretation'],'','The four conditions use the identical audio, VAD and speaker activity. Frozen settings and the selected model are preserved. These descriptive output differences do not select or tune a model.','',f"Evidence: `{relative(out/'summary.json')}`, `conditions.json`, `conditions.csv`, and `condition_timelines.svg/png`. The full fresh transcript stays in the local private analysis directory.",'']
    (out/'Report.md').write_text('\n'.join(lines))
    write_json(location('artifacts/verification/same_voice_latest.json'),{'created_at':now(),'session_id':sid,'path':relative(out/'summary.json'),'report':relative(out/'Report.md'),'figure':relative(out/'condition_timelines.png')})
    print({'repeatability_passed':result['repeatability_passed'],'components':len(comparison),'detected_speakers':len(predicted_ids),'report':relative(out/'Report.md')},flush=True)


if __name__=='__main__':main()
