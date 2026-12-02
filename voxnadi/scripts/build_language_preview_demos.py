"""Encode actual Safari screenshots; retain original predictions and audio.

Edits remove browser chrome, file dialogs and idle waits. Playback is at original
speed with source audio aligned to the recorded Play action. No UI is invented.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse
import json
import shutil
import subprocess
import numpy as np
import soundfile as sf
from PIL import Image
from scipy.signal import resample_poly
from abi.common import now, read_json, sha256, write_json
from abi.reporting import result_with_transcript_rows, session_csv, session_html

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/demos/20261201-language-preview'
DELIVERY=BASE/'Delivery'
SESSIONS={'Hindi':'bde7eaaecab9408aafd2973b4f3c0691','Gujarati':'328b213c0f51403bb6bd142093c1305c'}


def ass_time(s):
    n=round(s*100)
    return f'{n//360000}:{n//6000%60:02}:{n//100%60:02}.{n%100:02}'


def build(language):
    folder=BASE/language
    session=read_json(ROOT/'data/sessions'/SESSIONS[language]/'session.json')
    result=read_json(ROOT/'data/sessions'/SESSIONS[language]/'result.json')
    profile=result['model_manifest']['ser_selection']
    assert result['model_profile']=='language-preview-v1' and profile['language']==session['language']
    assert all(v=='completed' for v in result['stage_status'].values())
    assert result['whole_clip_emotion']['label']==('neutral' if language=='Hindi' else 'happy')
    recording=read_json(folder/('recording_results.json' if language=='Hindi' else 'screen_capture.json'))
    recording['frames']=[r for r in recording['frames'] if r['at']<=recording['ended']]
    alignment=read_json(folder/'playback_alignment.json',{'additional_audio_delay_seconds':0})
    chapters=[];lines=['ffconcat version 1.0'];total=0.;audio_offset=None;last=None
    frame_map=[]
    conformed=folder/'frames_normalised';conformed.mkdir(exist_ok=True)

    def conform(path):
        target=conformed/(sha256(path)+'.jpg')
        if not target.exists():
            with Image.open(path) as source:
                image=source.convert('RGB')
                if image.size!=(2900,1662):image=image.resize((2900,1662),Image.Resampling.LANCZOS)
                image.save(target,quality=95,subsampling=0)
        return target

    def append(frames,title,caption, *, limit=7, playback_start=None):
        nonlocal total,audio_offset,last
        assert frames,title
        frames=sorted(frames,key=lambda r:r['at'])
        durations=[max(.034,(frames[i+1]['at']-row['at'])/1000) if i+1<len(frames) else .3 for i,row in enumerate(frames)]
        if playback_start is None:
            durations=[min(x,.6) for x in durations]
            scale=min(1.,limit/sum(durations))
            durations=[x*scale for x in durations]
        begin=total
        if playback_start is not None:
            audio_offset=total+(playback_start-frames[0]['at'])/1000+alignment['additional_audio_delay_seconds']
        for row,duration in zip(frames,durations):
            assert row['path'].exists()
            last=conform(row['path'])
            lines.extend([f"file '{last}'",f'duration {duration:.6f}'])
            frame_map.append({'video_seconds':total,'source_at':row['at'],'source':str(last.relative_to(ROOT)),
                              'source_sha256':sha256(last),'duration_seconds':duration,'playback':playback_start is not None})
            total+=duration
        chapters.append({'title':title,'caption':caption,'start_seconds':begin,'end_seconds':total,'source_frames':len(frames)})

    if language=='Hindi':
        initial=read_json(folder/'recovered_capture.json')['frames']
        for row in initial:row['path']=folder/'frames'/row['file']
        created=datetime.fromisoformat(session['created_at']).timestamp()*1000
        completed=datetime.fromisoformat(session['updated_at']).timestamp()*1000
        append([r for r in initial if r['at']<created], 'Select Hindi and its model preview',
               'Existing human-recorded Hindi audio; optional preview preserves the current default.',limit=6)
        append([r for r in initial if created<=r['at']<=completed+1500], 'Run the five-stage analysis',
               'Processing wait shortened. Measured processing: 13.79 seconds.',limit=7)
    for row in recording['frames']:row['path']=folder/'frames_results'/row['file']
    events=[e for s in recording['segments'] for e in s.get('events',[]) if e['name'] in ['Play requested','Play click completed']]
    assert len(events)==2
    play_at=sum(e['at'] for e in events)/2
    clip_seconds=result['duration_samples']/16000
    playback_segment=next(s for s in recording['segments'] if 'playback' in s['title'].lower())
    play_frames=[r for r in recording['frames'] if r['segment']==playback_segment['id'] and play_at-350<=r['at']<=play_at+(clip_seconds+.8)*1000]
    retake_path=folder/'playback_take2/screen_capture.json'
    if retake_path.exists():
        retake=read_json(retake_path)
        events=[e for s in retake['segments'] for e in s.get('events',[]) if e['name'] in ['Play requested','Play click completed']]
        assert len(events)==2
        play_at=sum(e['at'] for e in events)/2
        play_frames=[dict(r,path=folder/'playback_take2/frames_results'/r['file']) for r in retake['frames']]
    assert play_frames[-1]['at']>=play_at+clip_seconds*1000, 'Playback capture must cover the complete source recording'
    # Includes the native Play command and initial accessibility snapshot.
    assert max((b['at']-a['at'])/1000 for a,b in zip(play_frames,play_frames[1:]))<1., 'Playback capture contains a visible interruption'
    for segment in recording['segments']:
        if segment['started']>=recording['ended']:continue
        frames=[r for r in recording['frames'] if r['segment']==segment['id']]
        title=segment['title']
        if not frames:continue
        if 'playback' in title.lower():
            append(play_frames,f'{language} playback and synchronised analysis',
                   'Original audio at original speed. Frequency spectrum, timeline and model output are recorded live.',playback_start=play_at)
        elif 'validation scope' in title or 'model output' in title:
            append(frames,f'{language} vocal expression and validation results',
                   'Model score is not accuracy. Saved validation metrics are shown separately.',limit=7)
        elif 'transcript' in title.lower() and not title.startswith('Run '):
            append(frames,f'{language} transcript and acoustic measurements',
                   'ASR output is unedited; Gujarati script and word errors require further work.' if language=='Gujarati' else 'Generated transcript is unedited. Pitch and energy are signal measurements, not emotion truth.',limit=6)
        elif 'report' in title.lower():
            append(frames,f'{language} saved report and exports',
                   'Results, timelines, model provenance and quality limits remain available for review.',limit=5)
        elif language=='Gujarati':
            append(frames,'Choose Gujarati and analyse the existing recording',
                   'Processing wait shortened. Measured processing: 7.37 seconds.' if 'Run ' in title else 'Existing labelled Gujarati validation clip; illustration, not an independent accuracy estimate.',limit=7)
    assert audio_offset is not None
    playback_chapter=next(c for c in chapters if 'playback' in c['title'])
    assert playback_chapter['end_seconds']>=audio_offset+clip_seconds
    if alignment.get('observations'):
        residuals=[abs(o['video_seconds']-o['displayed_audio_seconds']-audio_offset) for o in alignment['observations']]
        assert max(residuals)<.25, residuals
        alignment['maximum_residual_seconds']=max(residuals)
    lines.append(f"file '{last}'")
    (folder/'frames.ffconcat').write_text('\n'.join(lines)+'\n')
    write_json(folder/'edited_timeline.json',{'duration_seconds':total,'audio_offset_seconds':audio_offset,'chapters':chapters,'frames':frame_map})
    ass=['[Script Info]','ScriptType: v4.00+','PlayResX: 1920','PlayResY: 1080','WrapStyle: 2','',
         '[V4+ Styles]','Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
         'Style: Header,Arial,24,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,7,24,24,9,1',
         'Style: Footer,Arial,20,&H00714B2A,&H00714B2A,&H00FFFFFF,&H00FFFFFF,0,0,0,0,100,100,0,0,1,0,0,1,24,24,10,1','',
         '[Events]','Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text']
    metadata=[';FFMETADATA1',f'title=VoxNadi {language} Model Preview Demo',
              'comment=Edited actual Safari screen capture. Source audio aligned to real playback. Illustrative existing audio; no independent live accuracy claim.']
    for n,c in enumerate(chapters,1):
        begin,end=ass_time(c['start_seconds']),ass_time(c['end_seconds'])
        ass.append(f"Dialogue: 0,{begin},{end},Header,,0,0,0,,VOXNADI  |  {n:02}  {c['title']}")
        ass.append(f"Dialogue: 0,{begin},{end},Footer,,0,0,0,,{c['caption']}")
        metadata += ['[CHAPTER]','TIMEBASE=1/1000',f"START={round(c['start_seconds']*1000)}",f"END={round(c['end_seconds']*1000)}",'title='+c['title']]
    (folder/'captions.ass').write_text('\n'.join(ass)+'\n')
    (folder/'chapters.ffmeta').write_text('\n'.join(metadata)+'\n')
    width,height=2900,1662
    video=DELIVERY/f'VoxNadi_{language}_Live_Demo.mp4'
    source=folder/f'Existing_{language}_Recording.wav'
    graph=(f'[0:v]crop={width}:{height-180}:0:180,scale=1920:982:flags=lanczos,pad=1920:1080:0:44:color=white,'
           f'drawbox=x=0:y=0:w=iw:h=44:color=0x153d73:t=fill,ass=filename={folder/"captions.ass"}[video];'
           f'[1:a]aresample=48000,adelay={round(audio_offset*1000)}:all=1,apad[audio]')
    command=['ffmpeg','-y','-hide_banner','-loglevel','warning','-threads','2','-filter_complex_threads','1',
             '-safe','0','-f','concat','-i',str(folder/'frames.ffconcat'),'-i',str(source),'-i',str(folder/'chapters.ffmeta'),
             '-filter_complex',graph,'-map','[video]','-map','[audio]','-map_metadata','2','-map_chapters','2',
             '-t',f'{total:.6f}','-r','30','-fps_mode','cfr','-c:v','libx264','-preset','veryfast','-crf','18',
             '-threads','2','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-movflags','+faststart',str(video)]
    write_json(folder/'encoding_command.json',command)
    with (folder/'encoding.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=log)
    outputs=DELIVERY/f'{language}_Outputs';outputs.mkdir(exist_ok=True)
    (outputs/'results.json').write_text(json.dumps({'session':session,'analysis':result_with_transcript_rows(result)},indent=2,ensure_ascii=False)+'\n')
    (outputs/'results.csv').write_text(session_csv(session,result))
    (outputs/'report.html').write_text(session_html(session,result))
    for name in ['timeline.svg','timeline.png','acoustics.svg','acoustics.png']:
        shutil.copy2(ROOT/'artifacts/sessions'/session['id']/name,outputs/name)
    for path in folder.glob('*_Screenshot.png'):
        original=Image.open(path)
        original.crop((0,180,original.width,original.height)).save(DELIVERY/path.name)
    # Decode the complete stream and verify the audible section against source.
    subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True,capture_output=True)
    decoded=subprocess.run(['ffmpeg','-v','error','-i',str(video),'-map','0:a:0','-ar','48000','-ac','1','-f','f32le','-'],check=True,capture_output=True)
    samples=np.frombuffer(decoded.stdout,dtype='<f4')
    expected=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(source),'-ar','48000','-ac','1','-f','f32le','-']),dtype='<f4')
    # Match the exact integer-millisecond adelay and FFmpeg resampler above.
    offset=round(audio_offset*1000)*48
    actual=samples[offset:offset+len(expected)]
    correlation=float(np.corrcoef(actual,expected[:len(actual)])[0,1])
    assert correlation>.99,(language,correlation)
    outside=np.concatenate([samples[:max(0,offset-100)],samples[offset+len(expected)+100:]])
    assert float(abs(outside).max(initial=0))<.03
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-show_chapters','-of','json',str(video)]))
    check={'created_at':now(),'session_id':session['id'],'language':session['language'],
           'video':str(video.relative_to(ROOT)),'sha256':sha256(video),'bytes':video.stat().st_size,
           'duration_seconds':float(probe['format']['duration']),'audio_offset_seconds':audio_offset,
           'playhead_alignment':alignment,
           'original_audio_correlation':correlation,'complete_stream_decode':'passed',
           'dimensions':[probe['streams'][0]['width'],probe['streams'][0]['height']],
           'stage_status':result['stage_status'],'whole_clip_prediction':result['whole_clip_emotion'],
           'window_label_counts':dict(Counter(r['label'] for r in result['emotions'])),
           'validation_summary':profile['validation_summary'],'validation_clips':profile['validation_clips'],
           'processing_seconds':result['timing']['total_seconds'],
           'accuracy_scope':'Exploratory saved validation; this demonstration is not an independent accuracy estimate',
           'asr_limit':'Generated transcript retained; Gujarati output has script/word errors and no independent WER/CER reference'}
    write_json(folder/'video_verification.json',check)
    print(json.dumps({k:check[k] for k in ['language','duration_seconds','original_audio_correlation','processing_seconds','window_label_counts']}),flush=True)
    return check


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--language',choices=list(SESSIONS));args=parser.parse_args()
    DELIVERY.mkdir(parents=True,exist_ok=True)
    for language in ([args.language] if args.language else SESSIONS):build(language)
    checks=[read_json(BASE/language/'video_verification.json') for language in SESSIONS]
    assert all(sha256(ROOT/check['video'])==check['sha256'] for check in checks)
    write_json(BASE/'demo_verification.json',{'created_at':now(),'videos':checks,'default_model_replaced':False,
                                            'validation_replay':str((BASE/'preview_verification.json').relative_to(ROOT)),
                                            'visual_and_playhead_sync_review':'pending'})
    (DELIVERY/'Readme.txt').write_text('VoxNadi Hindi and Gujarati preview demonstrations\nRecorded in Safari, 1 December 2026.\n\n'
        'These are edited recordings of the real local application: language/model selection, existing audio upload, fresh analysis, playback, frequency spectrum, timeline, transcript, acoustics and saved report. Browser chrome/file dialogs and idle waits are omitted; shortened processing is labelled. Original source audio is aligned to recorded playback only. No screen, graph, prediction or transcript has been invented.\n\n'
        'Hindi uses the same 13.784625-second Rasa training-partition human reading as the earlier demo. The new Hindi preview predicts neutral, matching its source label, where the earlier English model predicted angry. Gujarati uses a 9.4526875-second labelled validation recording, with a happy whole-clip estimate; the last short window can differ. Source and partition provenance are retained separately. These are illustrations, not fresh-speaker accuracy tests.\n\n'
        'Measured three-seed validation: Hindi accuracy 77.2% and Macro F1 77.0% on 400 clips; Gujarati accuracy 85.5% and Macro F1 66.8% on 76 clips. Gujarati has only four validation clips per minority emotion, and Hindi only two validation source speaker IDs. Model scores near 1.0 are uncalibrated outputs, not 100% accuracy.\n\n'
        'Whisper transcripts are preserved as generated. The Gujarati example has script and word errors; transcript accuracy has not been established. No WER/CER or live conversational emotion accuracy is claimed. The default application model is preserved; language-specific models are an explicit preview.\n')


if __name__=='__main__':main()
