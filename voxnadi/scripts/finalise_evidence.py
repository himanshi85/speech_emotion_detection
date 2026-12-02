"""Collect measured checks and update checkpoint findings without inventing pilot results."""
import csv
import io
import subprocess
import xml.etree.ElementTree as ET
from abi.common import location,now,read_json,write_json,sha256
from abi.checkpoints import record,state
from abi.reporting import thesis_package,session_csv,session_html
from abi.sessions import get,result
from abi.verification import verify

integrity=verify()
xml=ET.parse(location('artifacts/verification/pytest.xml')).getroot()
suites=list(xml.iter('testsuite'))
tests=sum(int(s.get('tests',0)) for s in suites)
failed=sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in suites)
assert tests>=30 and failed==0
node=subprocess.run(['node','--check','src/abi/web/app.js'],cwd=location(),capture_output=True,text=True)
assert node.returncode==0,node.stderr
features=read_json(location('artifacts/verification/features.json'));assert features['passed']
reproduction=read_json(location('artifacts/verification/reproduced_training.json'));assert reproduction['passed']
endurance=read_json(location('artifacts/verification/endurance.json'))
assert endurance['passed'] and endurance['audio_seconds']==1800 and endurance['capture_wall_seconds']>=1800
assert all(endurance['stage_status'].get(stage)=='completed' for stage in ('vad','diarization','emotion','acoustics','transcription'))
live=read_json(location('artifacts/verification/session_smoke.json'))
assert live['passed'] and live['scored_provisional_emotion_updates']
sid=read_json(location('artifacts/verification/browser_analysis.json'))['session_id']
session=get(sid);analysis=result(sid)
rows=list(csv.DictReader(io.StringIO(session_csv(session,analysis))))
for key in ('duration_seconds','speech_seconds','overlap_seconds'):
    exported=float(next(r['value'] for r in rows if r['section']=='summary' and r['label_or_measure']==key))
    assert exported==analysis['metrics'][key]
assert float(next(r['value'] for r in rows if r['section']=='emotion_summary' and r['label_or_measure']=='coverage'))==analysis['metrics']['emotion']['coverage']
report=session_html(session,analysis)
assert '<svg' in report and '/api/artifacts/' not in report
microphone=read_json(location('artifacts/verification/microphone_acceptance.json'),{})
microphone_passed=microphone.get('recording_path_passed') is True
if microphone_passed:
    for source in microphone['source_hashes']:
        assert sha256(location(source['path']))==source['sha256'],source['path']
    assert microphone['audio_recorded'] and microphone['csv_values_reconciled']
    assert microphone['safari_checks']['saved_session_reopened'] and microphone['safari_checks']['session_report_opened']
    assert all(microphone['stage_status'].get(k)=='completed' for k in ('vad','diarization','emotion','acoustics','transcription'))
out=location('artifacts/thesis');out.mkdir(parents=True,exist_ok=True)
(out/'Example_Session_Report.html').write_text(report,encoding='utf-8')
(out/'Example_Session.csv').write_text(session_csv(session,analysis),encoding='utf-8')
checks={'created_at':now(),'passed':True,'automated_tests':tests,'test_failures':failed,'javascript_syntax':'passed',
        'research_integrity':integrity['passed'],'source_recordings_verified':features['original_file_checksums_verified'],
        'six_heads_reproduced':reproduction['passed'],'thirty_minute_realtime_transport':endurance['passed'],
        'current_live_scored_update':True,'exports_reconciled':True,'self_contained_report_figures':True,
        'browser_evidence':['artifacts/verification/browser_analysis.jpg','artifacts/verification/browser_experiments.jpg'],
        'physical_microphone_device_check':('Safari microphone recording, saved-session playback, final processing and report path verified; two-speaker correctness remains unverified.' if microphone_passed else 'manual check remaining; synthetic PCM transport was verified'),
        'physical_microphone_recording_path_passed':microphone_passed,
        'natural_pilot_recordings':'not supplied','independent_pilot_annotations':'not supplied'}
write_json(location('artifacts/verification/checks.json'),checks)
record('4.1','completed','Real pretrained VAD executed; interval and pause rules checked against hand-calculated examples.',['artifacts/verification/browser_analysis.json','artifacts/verification/pytest.xml'])
record('4.2','in_progress','Pinned stateful diarization executes on saved recordings; real two-speaker conversation continuity still awaits pilot audio.',['data/models/diarization_manifest.json','artifacts/verification/browser_analysis.json'])
record('4.3','completed','Selected trained head produces eligible speaker-attributed windows; overlap and attribution guards tested.',['artifacts/verification/browser_analysis.json','artifacts/verification/pytest.xml'])
record('4.4','completed','Actual Whisper transcription and final saved sample-clock reconciliation verified on a real benchmark utterance.',['artifacts/verification/browser_analysis.json','artifacts/verification/session_smoke.json'])
record('5.1','completed','Interval, turn, overlap, pause, pitch and energy calculations pass known-value checks; speaker figures generated.',['artifacts/verification/pytest.xml',f'artifacts/sessions/{sid}/timeline.svg',f'artifacts/sessions/{sid}/acoustics.svg'])
record('5.2','completed','Causality, independent speaker histories and gap/ambiguous-attribution resets tested. Conversational benefit remains an empirical pilot question.',['artifacts/verification/pytest.xml'])
record('5.3','completed',('User-first upload/record modes share a language selector. Safari physical microphone capture, saved-session playback, five-stage final analysis and report verified; two-speaker correctness remains a CP4.2 research check.' if microphone_passed else 'User-first upload/record modes share a language selector; upload preview and final result verified. Live PCM output is verified; physical microphone-device acceptance remains open.'),['artifacts/verification/user_flow_upload.jpg','artifacts/verification/user_flow_record.jpg','artifacts/verification/user_flow_acceptance.json','artifacts/verification/session_smoke.json']+(['artifacts/verification/microphone_acceptance.json','artifacts/verification/safari_microphone_result.png'] if microphone_passed else []))
record('5.4','completed','JSON/CSV values reconcile with saved results; standalone report embeds actual exported SVG figures.',['artifacts/verification/checks.json','artifacts/thesis/Example_Session_Report.html','artifacts/thesis/Example_Session.csv'])
record('7.1','completed','Measured 1800-second real-time technical stream; no missing audio, all analysis stages completed. Repeated-clip fixture is excluded from natural-conversation research.',['artifacts/verification/endurance.json'])
record('7.2','completed','Exported durations and emotion coverage match the final saved result; HTML escaping and CSV-formula handling pass.',['artifacts/verification/checks.json','artifacts/verification/pytest.xml'])
record('7.3','in_progress','Editable MTech chapter report, source, versions and evidence map saved. Final conversation and multilingual findings await real pilot evidence.',['artifacts/thesis/MTech_Thesis_Report.docx','artifacts/thesis/chapter_evidence.json','artifacts/thesis/Measured_Results.md','docs/Thesis_Evidence_Guide.md'])
record('7.4','in_progress','All six heads reproduced exactly; source/feature checks and browser demonstration saved. Final natural-conversation demonstration remains open.',['artifacts/verification/reproduced_training.json','artifacts/verification/features.json','artifacts/verification/browser_analysis.jpg'])
thesis_package()
print({'checks':checks,'main_checkpoints':[(c['id'],c['status']) for c in state()['checkpoints']]})
