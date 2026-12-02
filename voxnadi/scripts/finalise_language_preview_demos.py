"""Verify exports and archive the approved Hindi/Gujarati preview demos."""
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import urllib.request
from PIL import Image
from abi.common import now, read_json, sha256, write_json
from abi.reporting import result_with_transcript_rows, session_csv, session_html
from build_language_preview_demos import ROOT, BASE, DELIVERY, SESSIONS


def main():
    checks=read_json(BASE/'demo_verification.json')
    export_checks=[]
    for language,sid in SESSIONS.items():
        session=read_json(ROOT/'data/sessions'/sid/'session.json')
        result=read_json(ROOT/'data/sessions'/sid/'result.json')
        expected={'json':json.dumps({'session':session,'analysis':result_with_transcript_rows(result)},ensure_ascii=False,allow_nan=False),
                  'csv':session_csv(session,result),'report':session_html(session,result)}
        for kind,content in expected.items():
            actual=urllib.request.urlopen(f'http://127.0.0.1:8000/api/sessions/{sid}/export/{kind}',timeout=15).read().decode()
            assert actual==content,(language,kind)
            export_checks.append({'language':language,'kind':kind,'matches_saved_result':True})
        # Screenshot from the uninterrupted take at about four seconds.
        take=BASE/language/'playback_take2'
        metadata=read_json(take/'screen_capture.json')
        events=[e['at'] for s in metadata['segments'] for e in s['events'] if e['name'] in ['Play requested','Play click completed']]
        start=sum(events)/len(events)
        frame=min(metadata['frames'],key=lambda r:abs(r['at']-start-4000))
        with Image.open(take/'frames_results'/frame['file']) as image:
            image.crop((0,180,image.width,image.height)).save(DELIVERY/f'{language}_Playback_Output_Screenshot.png')
    protection=read_json(BASE/'preservation.json')
    assert sha256(ROOT/'artifacts/selection.json')==protection['default_selection_sha256']
    assert sha256(ROOT/'artifacts/experiments/generalisation-improvement-v3/selection/frozen_training.json')==protection['frozen_training_sha256']
    for name,digest in protection['source_files'].items():
        assert sha256(BASE/'source_before'/name)==digest
    report_manifest=read_json(ROOT/'artifacts/thesis/v3/Output_manifest.json')
    for path,digest in report_manifest['outputs'].items():
        if Path(path).name in ['MTech_Thesis_Report.docx','MTech_Thesis_Report.pdf']:
            assert sha256(Path(path))==digest
    verification={'completed_at':now(),'profile':'language-preview-v1','approved_by_user':True,
                  'default_selection_unchanged':True,'frozen_training_unchanged':True,
                  'source_before_changes_preserved':True,'export_checks':export_checks,
                  'software_checks':{'preview_science_tests_passed':19,'session_recovery_and_preview_tests_passed':23,
                                     'junit':'artifacts/demos/20261201-language-preview/software_checks.xml',
                                     'frontend_javascript_syntax':'passed'},
                  'validation_replay':read_json(BASE/'preview_verification.json')['checks'],
                  'raw_audio_spot_check':{'matching_source_labels':6,'clips':8,'scope':'Fixed four-emotion validation examples in each language; all failures retained'},
                  'demos':checks['videos'],
                  'visual_review':'Screenshots and decoded video frames reviewed; final playhead alignment checked against three visible timestamps per language',
                  'microphone_hardware_retested':False,'independent_conversation_accuracy_measured':False,
                  'next_action':'Independently qualify continuous conversations and fresh speakers. Review SraVaani versus Whisper with checked Gujarati/Hindi transcript references before any ASR replacement.'}
    for item in verification['demos']:
        assert sha256(ROOT/item['video'])==item['sha256']
        assert item['playhead_alignment']['maximum_residual_seconds']<.25
        assert item['original_audio_correlation']>.99
    write_json(BASE/'final_verification.json',verification)
    checks['visual_and_playhead_sync_review']='passed; source captions, plots, UI values, playback timing and transcript limitations retained'
    write_json(BASE/'demo_verification.json',checks)
    files={str(p.relative_to(ROOT)):sha256(p) for p in sorted(DELIVERY.rglob('*')) if p.is_file()}
    package=BASE/'VoxNadi_Hindi_Gujarati_Demos_20261201.zip'
    with ZipFile(package,'w',ZIP_DEFLATED) as archive:
        for path in sorted(DELIVERY.rglob('*')):
            if path.is_file():archive.write(path,path.relative_to(DELIVERY))
    with ZipFile(package) as archive:assert archive.testzip() is None
    manifest={'created_at':now(),'outputs':files,'package':str(package.relative_to(ROOT)),
              'package_sha256':sha256(package),'verification':str((BASE/'final_verification.json').relative_to(ROOT)),
              'scope':'Approved opt-in candidate preview and demonstrations on existing audio; no default model replacement or independent live accuracy claim'}
    write_json(BASE/'Output_manifest.json',manifest)
    evidence=ROOT/'artifacts/thesis/Multilingual_Preview_Demo_Evidence_20261201.json'
    write_json(evidence,{'created_at':now(),'release':str((BASE/'Output_manifest.json').relative_to(ROOT)),
                         'verification':str((BASE/'final_verification.json').relative_to(ROOT)),
                         'model_registry':'configs/language_preview.json',
                         'report_v3_unchanged':True,'application_preview_only':True,
                         'findings':{'Hindi':'Whole-clip and all eligible windows neutral on the same earlier Rasa example; source label neutral. Illustration uses training-partition audio.',
                                     'Gujarati':'Whole-clip happy on the preselected validation example; timeline includes a short neutral tail. Generated Whisper transcript has script and word errors.'},
                         'accuracy_scope':'The UI quality card shows saved three-seed validation results. Two displayed examples do not estimate live-system accuracy.',
                         'next_action':verification['next_action']})
    cp=read_json(ROOT/'artifacts/checkpoints.json')
    def checkpoint(identifier,finding,evidence_paths,next_action):
        return {'id':identifier,'status':'completed','updated_at':now(),'finding':finding,
                'evidence':evidence_paths,'next_action':next_action}
    prefix='artifacts/demos/20261201-language-preview/'
    cp['research_extensions']['language-preview-demo-v1']={
        'title':'Approved Hindi/Gujarati model preview and working screen demonstrations','status':'completed','updated_at':now(),
        'sub_checkpoints':[
            checkpoint('PV1.1','Preserved prior application sources and default model selection. Added an explicit session-level Hindi/Gujarati preview using pinned seed-42 XLS-R heads, saved training normalisation and learned layer pooling. Shared CPU encoder; no retraining or default promotion.',[prefix+'preservation.json','configs/language_preview.json','src/abi/preview.py'],'Verify numerical equivalence and failure isolation.'),
            checkpoint('PV1.2','Replayed all 476 validation clips against saved seed-42 probabilities and checked raw-audio features for eight fixed examples. Six source labels match; two Hindi errors are retained. Preview, scientific, session and recovery checks pass; unavailable candidates never silently use the English model.',[prefix+'preview_verification.json',prefix+'software_checks.xml','tests/test_language_preview.py'],'Record real UI demonstrations and retain source/partition provenance.'),
            checkpoint('PV1.3','Captured actual Safari upload/analysis, whole-clip output, validation scope, original-speed playback, frequency/timeline displays, transcript/acoustics and saved reports. Hindi example is neutral; Gujarati example is happy with a short neutral timeline tail. Gujarati ASR errors are preserved.',[prefix+'demo_inputs.json',prefix+'Hindi/video_verification.json',prefix+'Gujarati/video_verification.json'],'Verify decoded video, playhead/audio alignment and exported values.'),
            checkpoint('PV1.4','Both 1080p H.264/AAC videos decode completely; source-audio correlation exceeds 0.99 and visible playhead alignment residual is under 0.25 seconds. Six API exports match saved results. Screenshots, scientific validation figures and result exports are packaged; the existing thesis release is unchanged.',[prefix+'final_verification.json',prefix+'Output_manifest.json',str(evidence.relative_to(ROOT))],verification['next_action'])]}
    cp['updated_at']=now();write_json(ROOT/'artifacts/checkpoints.json',cp)
    chapter=read_json(ROOT/'artifacts/thesis/chapter_evidence.json')
    for item in chapter['chapters']:
        if item['chapter'].startswith(('4 ','5 ')):
            item['evidence']=list(dict.fromkeys(item['evidence']+[str(evidence.relative_to(ROOT))]))
    chapter['application_preview_demo_20261201']={'evidence':str(evidence.relative_to(ROOT)),'release':prefix+'Output_manifest.json',
                                                 'note':'Post-v3-report optional application preview; default selection and prior report preserved. Does not close PS2/CP4.2 or independent multilingual confirmation.'}
    chapter['updated_at']=now();write_json(ROOT/'artifacts/thesis/chapter_evidence.json',chapter)
    progress=ROOT/'docs/Project_Progress.md';heading='### 1 December 2026 — Hindi and Gujarati preview demonstrations'
    if heading not in progress.read_text():
        with progress.open('a') as stream:
            stream.write('\n\n'+heading+'\n\nCompleted PV1.1–PV1.4 after explicit approval for a separate model preview. The default English model remains available and unchanged. Hindi/Gujarati preview sessions use pinned trained XLS-R heads and preserve model provenance, short-clip estimates and distinct windowed timelines. Preview microphone expression waits for final analysis; no new microphone hardware check was performed.\n\nAll 476 seed-42 validation probabilities reconcile. Raw features match for eight predetermined examples, with six source-label matches and two Hindi errors retained. The displayed Hindi Rasa recording is neutral (previous English-model demo: angry). The displayed Gujarati validation recording is happy, with a small neutral tail in the timeline. Gujarati Whisper transcription remains erroneous; no WER/CER or live emotion accuracy is claimed.\n\n[Demo package and outputs](../artifacts/demos/20261201-language-preview/Output_manifest.json) · [Verification](../artifacts/demos/20261201-language-preview/final_verification.json) · [Thesis evidence](../artifacts/thesis/Multilingual_Preview_Demo_Evidence_20261201.json)\n\nNext: independent continuous/fresh-speaker qualification and checked ASR references before stronger claims or default model replacement. The main PS2 / CP4.2 gate remains open.\n')
    print(json.dumps({'package':str(package),'videos':[d['video'] for d in checks['videos']],
                      'screenshots':len(list(DELIVERY.glob('*_Screenshot.png'))),'export_checks':len(export_checks),
                      'verification_passed':True},indent=2))


if __name__=='__main__':main()
