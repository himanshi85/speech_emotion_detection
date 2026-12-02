"""Build the editable thesis report from measured artifacts using python-docx.

Run with the bundled document-authoring Python runtime. Existing report files
are copied to a dated version directory before replacement.
"""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'artifacts/thesis';OUT.mkdir(parents=True,exist_ok=True)
read=lambda name:json.loads((BASE/name).read_text())
selection=read('artifacts/selection.json');audit=read('artifacts/datasets/audit.json')
latest=read('artifacts/evaluations/latest.json');evaluation=read(latest['path'])
checkpoints=read('artifacts/checkpoints.json');checks=read('artifacts/verification/checks.json')
endurance=read('artifacts/verification/endurance.json')
microphone=read('artifacts/verification/microphone_acceptance.json')
microphone_passed=microphone.get('recording_path_passed') is True
runs=[json.loads(p.read_text()) for p in sorted((BASE/'artifacts/runs').glob('*/run.json'))]
runs=[r for r in runs if r['purpose']=='research' and r['status']=='completed']
assert len(runs)==6
doc=Document();section=doc.sections[0]
section.page_width=Inches(8.5);section.page_height=Inches(11)
section.top_margin=section.bottom_margin=Inches(.9)
section.left_margin=section.right_margin=Inches(1)
section.footer_distance=Inches(.4)
for name in ('Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption'):
    style=doc.styles[name];style.font.name='Times New Roman';style.font.color.rgb=RGBColor(0,0,0)
    style.element.get_or_add_rPr().rFonts.set(qn('w:ascii'),'Times New Roman')
    style.element.rPr.rFonts.set(qn('w:hAnsi'),'Times New Roman')
normal=doc.styles['Normal'];normal.font.size=Pt(12)
normal.paragraph_format.line_spacing=1.15;normal.paragraph_format.space_after=Pt(6)
for name,size in [('Title',23),('Subtitle',14),('Heading 1',17),('Heading 2',13),('Heading 3',12),('Caption',10.5)]:
    doc.styles[name].font.size=Pt(size)
    doc.styles[name].paragraph_format.space_after=Pt(8)
for name in ('Heading 1','Heading 2','Heading 3'):
    doc.styles[name].font.bold=True;doc.styles[name].paragraph_format.keep_with_next=True
    doc.styles[name].paragraph_format.space_before=Pt(8)
doc.styles['Caption'].font.italic=True
doc.styles['Caption'].font.bold=False;doc.styles['Caption'].paragraph_format.keep_with_next=False
doc.styles['Title'].font.bold=True;doc.styles['Subtitle'].font.italic=False
footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE')
footer._p.append(field)
doc.core_properties.title='Audio Behaviour Intelligence MTech Thesis Report'
doc.core_properties.subject='Speech emotion experiments and conversation analysis'
doc.core_properties.author='';doc.core_properties.last_modified_by=''
md=[];figure_number=0;table_number=0;figure_sources=[]

def paragraph(text):
    doc.add_paragraph(text);md.extend([text,''])

def heading(text,level=1):
    p=doc.add_heading(text,level);md.extend(['#'*(level+1)+' '+text,'']);return p

def page(title):
    p=heading(title);p.paragraph_format.page_break_before=True

def caption(text):
    p=doc.add_paragraph(text,'Caption');p.paragraph_format.keep_together=True
    md.extend([text,''])
    return p

def table(headers,rows,widths,title):
    global table_number
    table_number+=1;caption(f'Table {table_number} {title}').paragraph_format.keep_with_next=True
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for i,width in enumerate(widths):t.columns[i].width=Inches(width)
    for i,h in enumerate(headers):t.rows[0].cells[i].text=str(h)
    repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for record in rows:
        cells=t.add_row().cells
        for i,value in enumerate(record):cells[i].text=str(value)
    for rindex,row in enumerate(t.rows):
        for i,cell in enumerate(row.cells):
            cell.width=Inches(widths[i]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            properties=cell._tc.get_or_add_tcPr()
            shading=OxmlElement('w:shd');shading.set(qn('w:fill'),'E6E6E6' if rindex==0 else 'FFFFFF');properties.append(shading)
            borders=OxmlElement('w:tcBorders')
            for side in ('top','left','bottom','right'):
                border=OxmlElement('w:'+side);border.set(qn('w:val'),'single');border.set(qn('w:sz'),'4');border.set(qn('w:color'),'D9D9D9');borders.append(border)
            properties.append(borders)
            margins=OxmlElement('w:tcMar')
            for side,value in [('top',80),('bottom',80),('left',95),('right',95)]:
                margin=OxmlElement('w:'+side);margin.set(qn('w:w'),str(value));margin.set(qn('w:type'),'dxa');margins.append(margin)
            properties.append(margins)
            for p in cell.paragraphs:
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if i==0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.05
                for run in p.runs:run.font.name='Times New Roman';run.font.size=Pt(10.5);run.font.bold=rindex==0
        prevent=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(prevent)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)
    md.append('| '+' | '.join(headers)+' |');md.append('|'+'|'.join('---' for _ in headers)+'|')
    md.extend('| '+' | '.join(str(v) for v in row)+' |' for row in rows);md.append('')

def figure(path,text,width=6.35):
    global figure_number
    figure_number+=1
    figure_sources.append(path)
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
    run=p.add_run();run.add_picture(str(BASE/path),width=Inches(width))
    props=run._r.xpath('.//wp:docPr')
    if props:props[0].set('descr',text)
    caption(f'Figure {figure_number} {text}')
    md.extend([f'![{text}]({path})',''])

title=doc.add_paragraph('Audio Behaviour Intelligence','Title')
doc.add_paragraph('MTech Thesis Report','Subtitle')
md.extend(['# Audio Behaviour Intelligence','','MTech Thesis Report',''])
paragraph('English speech emotion experiments and an integrated conversation analysis application')
heading('Abstract',2)
paragraph('This project compares two trained speech emotion classifiers and integrates the selected classifier with pretrained speech activity detection, speaker diarization and transcription. The four supervised classes are neutral, happy, sad and angry. A compact MFCC classifier is compared with a classification head trained on frozen WavLM representations. Each architecture is trained with three seeds using one actor-disjoint CREMA-D split. RAVDESS is reserved for external English evaluation.')
paragraph('The frozen WavLM head achieves a mean macro F1 of 0.7795 on the CREMA-D test partition and 0.2199 on RAVDESS. The MFCC baseline achieves 0.5942 and 0.3297 respectively. The results support a within-corpus benefit for WavLM and expose a substantial transfer limitation. The application accepts uploaded or microphone audio and provides aligned transcripts, anonymous speakers, vocal-expression windows, acoustic measurements and session exports. Continuous and cross-language conclusions require the planned independently annotated pilot.')
heading('Chapter 1 Introduction',1)
paragraph('The study examines observable vocal expression and conversational timing. It does not infer personality or psychological condition. Its trained contribution is the pair of emotion classification heads; pretrained encoders and speech-processing models retain their original provenance.')
paragraph('The research questions concern representation quality on unseen actors and another corpus, the effects of segmentation and causal speaker context on continuous speech, and the behaviour of English-trained classifiers on English, Hindi and Gujarati conversations. CREMA-D and RAVDESS provide acted benchmark speech [1, 2]; WavLM supplies a pretrained representation [3].')

page('Chapter 2 Datasets and study design')
paragraph('CREMA-D supplies training, validation and test examples. Actors are sorted and shuffled with seed 42, then assigned 64 to training, 13 to validation and 14 to test. Every recording from an actor remains in one partition. RAVDESS uses only audio speech from the same four classes; songs, calm and the other classes are excluded. It does not influence architecture or threshold selection.')
rows=[]
for split in ('train','validation','test','external_test'):
    counts=[next(r['clips'] for r in audit['counts'] if r['split']==split and r['label']==label) for label in ('neutral','happy','sad','angry')]
    rows.append([{'train':'CREMA train','validation':'CREMA validation','test':'CREMA test','external_test':'RAVDESS test'}[split],*counts,sum(counts),audit['actors'].get(split,24)])
table(['Partition','Neutral','Happy','Sad','Angry','Total','Actors'],rows,[1.75,.75,.75,.65,.7,.8,.85],'Audited four class recordings')
paragraph(f"The audit retained {audit['selected_valid_clips']:,} recordings from {audit['audited_clips']:,} selected audio files. One silent recording and exact duplicate exclusions were logged. The broader exclusion inventory also records classes outside the taxonomy. Original audio, decoded hashes, source revisions and actor assignments are preserved separately from derived analysis audio.")
heading('Conversation pilot',2)
paragraph('The pilot target is two approximately ten-minute conversations per language with different speaker pairs. One pair supports development and the other remains held out. A multilingual participant stays in one partition globally. Two fluent raters independently label evaluation material, followed by a separate adjudicated reference. Uncertain perceived emotion remains uncertain.')
table(['Language','Development target','Evaluation target','Voices target'],[['English','10 minutes','10 minutes','4'],['Hindi','10 minutes','10 minutes','4'],['Gujarati','10 minutes','10 minutes','4']],[1.3,1.85,1.85,1.3],'Pilot collection targets')
paragraph('These are collection targets. No real pilot recordings or independent annotations have been supplied. Hindi and Gujarati remain cross-language evaluation material, rather than emotion training languages.')

page('Chapter 3 Training methodology')
paragraph('Model A concatenates the temporal means and population standard deviations of 40 MFCC coefficients into 80 features. The analysis uses mono 16 kHz audio, a 400-sample FFT, a 160-sample hop and 64 mel filters without centred framing. Model B mean-pools the final hidden representations of microsoft/wavlm-base-plus. The encoder is frozen, and each benchmark utterance is processed separately without padded frames contributing to pooling.')
paragraph('Each head has 128 hidden units, ReLU, dropout 0.3 and four output logits. AdamW uses learning rate 0.001, weight decay 0.0001 and batch size 32. Weighted cross entropy uses class counts from training data only. Feature standardisation also uses training data only. Runs stop after at most 50 epochs or eight epochs without a strictly higher validation macro F1.')
table(['Head','Seed','Best epoch','Validation macro F1','Training s'],[[r['kind'].upper() if r['kind']=='mfcc' else 'WavLM',r['seed'],r['best_epoch'],f"{r['best_validation_macro_f1']:.4f}",f"{r['elapsed_seconds']:.2f}"] for r in runs],[1.2,.65,1.05,2.0,1.3],'Completed training runs')
paragraph('Training duration in Table 3 measures head training and excludes feature extraction. Saved epoch losses and metrics are evaluated with dropout disabled. The six original runs do not contain a separate optimisation-batch-loss curve. Every run preserves its epoch history, validation predictions, classification report, best and last model checkpoints, configuration and optimiser state.')
paragraph(f"Architecture selection used average best-validation macro F1 across seeds 42, 43 and 44. WavLM was selected, and its seed-42 best checkpoint at epoch {next(r['best_epoch'] for r in runs if r['run_id']==selection['deployment_run_id'])} is integrated into the application. The selected checkpoint hash and inference settings were frozen before opening held-out test results.")

page('Chapter 4 English benchmark results')
paragraph('Table 4 reports means and sample standard deviations across three training seeds. These benchmark scores use four-class utterance-level argmax predictions. Application abstentions are assessed separately through evidence coverage.')
rows=[]
for r in evaluation['aggregate']:
    rows.append(['MFCC' if r['kind']=='mfcc' else 'WavLM','CREMA-D' if r['split']=='test' else 'RAVDESS',*[f"{r[k+'_mean']:.4f} ± {r[k+'_std']:.4f}" for k in ('macro_f1','uar','accuracy')]])
table(['Head','Test corpus','Macro F1','UAR','Accuracy'],rows,[.8,1.05,1.55,1.55,1.25],'Held out English results')
paragraph('WavLM improves the CREMA-D result on unseen actors, while the MFCC baseline transfers better to the external RAVDESS corpus in this experiment. The validation winner therefore does not establish universal superiority. The external result is retained as corpus-shift evidence; no model or threshold was reselected using that test.')
figure(f"artifacts/evaluations/{selection['selection_id'][:16]}/{selection['deployment_run_id']}/test/confusion_normalised.png",'CREMA-D test confusion matrix for WavLM seed 42 with normalised rows',width=3.5)
paragraph('Per-class support and raw confusion matrices are retained with recording-linked predictions. Uncertainty estimates resample actors rather than treating multiple recordings from the same actor as independent. The aggregate across seeds and each actor-bootstrap interval answer different uncertainty questions.')

page('Learning curves')
paragraph('The following figures show measured epoch histories for seed 42. The validation selection criterion is macro F1, and the saved best epoch can precede the final completed epoch.')
figure('artifacts/runs/mfcc_seed42_3b00dea207/learning_curves.png','MFCC seed 42 training and validation loss accuracy and macro F1')
figure('artifacts/runs/wavlm_seed42_e8e1944393/learning_curves.png','WavLM head seed 42 training and validation loss accuracy and macro F1')
paragraph('All three seeds per architecture have corresponding CSV histories, SVG figures and 300 dpi PNG exports. Pretrained VAD, diarization and transcription stages receive evaluation evidence, rather than project training curves.')

page('Chapter 5 Application and user interaction')
paragraph('The primary screen begins with a shared English, Hindi or Gujarati selection and an optional conversation name. The user then chooses Upload audio or Record audio. An upload can be previewed before analysis. Microphone capture displays elapsed time, input level, speech activity and provisional vocal-expression updates. Stopping capture initiates final reconciliation. Saved sessions can be reopened for playback and result inspection.')
paragraph('The final view synchronises a transcript, anonymous speaker activity, vocal expression, pitch, relative energy, turns, pauses, overlap and speaking share. Reports and JSON/CSV results use the same saved measurements. Figures export as SVG and publication-quality PNG. Experiment comparison and checkpoint views remain separate from the main analysis path.')
figure('artifacts/sessions/e4286538c573457284d544cc49f93798/timeline.png','Saved result for a single CREMA-D validation utterance showing waveform speaker activity and eligible vocal expression')
paragraph('Silero VAD, Nemotron diarization through NeMo-Speech.cpp and Whisper transcription are pretrained components [4-6]. Diarization retains context within a saved recording; labels are anonymous and local to that session. Live speaker labels and transcription remain pending until final analysis in this version. Neutral is a learned class; unknown and insufficient evidence are separate application outcomes.')
paragraph('English-trained emotion heads are used for all language selections. Language selection configures transcription and does not retrain the classifier. Hindi and Gujarati emotion quality must therefore be established through the pilot. '+('The Safari recording and saved-result path has passed a real microphone check; two-speaker correctness remains unverified.' if microphone_passed else 'The physical microphone permission and device acceptance check remains open.'))

if microphone_passed:
    page('Microphone recording verification')
    paragraph('A real microphone recording was completed and reviewed in Safari on 7 November 2026. The saved session was reopened, playback advanced and the standalone report opened successfully. The canonical audio file and exported summary were checked against the saved analysis. This is functional system verification, with no independent transcript, speaker or emotion reference.')
    table(['Measurement','Observed value'],[
        ['Recorded duration',f"{microphone['observed_duration_seconds']:.3f} s"],
        ['Detected speech',f"{microphone['speech_seconds']:.3f} s"],
        ['Capture and analysis sample rates',f"{microphone['capture_sample_rate']:,} Hz to {microphone['canonical_sample_rate']:,} Hz"],
        ['Missing audio',f"{microphone['missing_seconds']:.3f} s"],
        ['Completed final stages','5 of 5 with no warnings'],
        ['Final processing time',f"{microphone['processing_seconds']:.3f} s"],
        ['Detected speaker labels',str(microphone['speaker_count_predicted'])],
    ],[3.9,2.4],'Safari microphone verification')
    figure(f"artifacts/sessions/{microphone['audio_session_id']}/timeline.png",'Saved microphone test waveform speaker activity and vocal expression')
    paragraph('Capture ended normally without missing samples or clipping. Processing time excludes queue wait and figure export. The classifier produced neutral and happy predictions; prediction coverage does not establish correctness. The detected single speaker does not verify separation of two real voices. This short recording does not fill a ten-minute pilot slot or supply independent evaluation labels.')

page('Chapter 6 Verification and pilot evaluation')
paragraph(f"The saved verification package records {checks['automated_tests']} passing automated checks, source-file checksum verification for 5,569 recordings and exact reproduction of all six trained heads. Representative feature vectors were recomputed from source audio and matched the cached values. Recovery, speaker isolation, missing audio, interval accounting, Unicode scoring and exports are covered by implementation checks.")
table(['Technical endurance measure','Observed value'],[['Audio duration','30 minutes'],['Capture wall time',f"{endurance['capture_wall_seconds']:.2f} s"],['Packet acknowledgement median',f"{endurance['ack_seconds']['median']*1000:.2f} ms"],['Final analysis time',f"{endurance['timing']['total_seconds']:.2f} s"],['Final analysis real time factor',f"{endurance['timing']['real_time_factor']:.4f}"]],[3.9,2.4],'Measured technical stream')
paragraph('The endurance input repeats one validation utterance with silence for technical load. It is not natural conversational context and is excluded from the scientific temporal and multilingual experiments. Packet acknowledgement describes transport processing, rather than final transcript delay.')
table(['Checkpoint','State','Remaining evidence'],[[c['id'],c['status'].replace('_',' '),{'CP0':'Complete','CP1':'Real pilot recordings','CP2':'Complete','CP3':'Complete','CP4':'Two speaker continuity','CP5':('Recording path verified' if microphone_passed else 'Device microphone check noted'),'CP6':'Continuous and multilingual labels','CP7':'Final pilot findings and demonstration'}[c['id']]] for c in checkpoints['checkpoints']],[1.0,1.35,3.95],'Project checkpoint position')
paragraph('Pilot evaluation will score VAD on 20 ms frames, zero-collar overlap-inclusive diarization error with speaker permutation matching, overlap and onset detection, WER/CER, independent-rater agreement and the fixed/VAD by independent/causal-context comparison. Complete references and gap-free recordings are required. Coverage and abstentions are reported with classification metrics; overlapping windows are not independent samples.')

page('Chapter 7 Discussion and next steps')
heading('Interpretation',2)
paragraph('The representation question has a conditional answer: frozen WavLM features benefit the unseen-actor CREMA-D benchmark, while the external English corpus result is substantially weaker than the MFCC baseline. This pattern is consistent with a transfer limitation, but the present experiment does not isolate the causal contribution of recording conditions, vocal style or corpus composition. Those explanations remain hypotheses rather than demonstrated causes.')
paragraph('The conversational segmentation and context questions cannot be answered from unrelated acted clips. The application implements eligible windows and causal speaker-aware smoothing, but improved natural-conversation accuracy or stability has not yet been measured. Likewise, accepting Hindi or Gujarati input does not establish validated multilingual emotion recognition.')
heading('Limitations',2)
paragraph('Limitations include acted versus conversational speech, corpus shift, perceived-expression ambiguity, uncalibrated model scores, a small planned pilot, diarization errors, transcript-dependent speaking rates and reduced emotion coverage during overlap or short speech. Pitch and dBFS are signal measurements affected by the recording and should not be treated as psychological judgments. Cached-feature head timing must remain distinct from end-to-end analysis timing.')
heading('Next checkpoint sequence',2)
paragraph(('The Safari microphone recording and result path is verified. Begin CP1.4' if microphone_passed else 'First verify the physical microphone and the language-upload-record-result user journey. Then begin CP1.4')+' with an approximately ten-minute English development conversation between two consenting participants. Use that recording for CP4.2 speaker-continuity and alignment checks. Complete the Hindi and Gujarati development recordings and the separate held-out pairs, preserving participant partitions across languages.')
paragraph('After independent annotation and adjudication, run CP6 continuous and cross-language experiments. Add observed results and failure analysis to the report, reconcile values against the saved artifacts, and complete the natural-conversation demonstration under CP7. Disappointing scores remain findings; absent measurements remain unavailable.')
heading('Current conclusion',2)
paragraph('The project provides reproducible emotion-head training, measured English benchmark comparisons and an integrated analysis application. Final conclusions about continuous conversation, temporal context and cross-language performance depend on the remaining real pilot evidence.')

page('References and evidence inventory')
references=[
('[1] Cao H et al. (2014). CREMA-D. IEEE Transactions on Affective Computing 5(4), 377-390. doi:10.1109/TAFFC.2014.2336244.','https://github.com/CheyneyComputerScience/CREMA-D'),
('[2] Livingstone SR and Russo FA (2018). RAVDESS. PLoS ONE 13(5), e0196391. doi:10.1371/journal.pone.0196391.','https://zenodo.org/records/1188976'),
('[3] Microsoft. WavLM Base Plus model card and linked original research.','https://huggingface.co/microsoft/wavlm-base-plus'),
('[4] Silero Team. Silero VAD official repository.','https://github.com/snakers4/silero-vad'),
('[5] NVIDIA. NeMo-Speech.cpp official repository.','https://github.com/NVIDIA/NeMo-Speech.cpp'),
('[6] SYSTRAN. Faster Whisper official repository.','https://github.com/SYSTRAN/faster-whisper')]
for text,url in references:
    p=doc.add_paragraph(text)
    link=OxmlElement('w:hyperlink');relationship=doc.part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True);link.set(qn('r:id'),relationship)
    run=OxmlElement('w:r');props=OxmlElement('w:rPr');size=OxmlElement('w:sz');size.set(qn('w:val'),'21');props.append(size);run.append(props);t=OxmlElement('w:t');t.set(qn('xml:space'),'preserve');t.text=' [Official source]';run.append(t);link.append(run);p._p.append(link)
    md.extend([text+' '+url,''])
paragraph('Official project sources were checked on 7 November 2026. Exact dataset and model revisions used in the experiments are preserved in the project manifests.')
table(['Evidence','Saved location'],[['Research protocol','docs/Research_Protocol.md'],['Data inventory and exclusions','artifacts/datasets/'],['Actor and corpus assignments','data/manifests/'],['Six runs and model checkpoints','artifacts/runs/'],['Held out English predictions','artifacts/evaluations/'],['Checks and timing','artifacts/verification/'],['Pilot registry and future scores','data/pilot/ and artifacts/pilot/'],['Chapter evidence map','artifacts/thesis/chapter_evidence.json']],[2.25,4.05],'Report evidence locations')
paragraph('Saved report versions, source histories and machine-readable evidence remain separate from the final narrative. Each new completed checkpoint should add its finding and links before the corresponding report chapter is updated.')

stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
# Remove template theme font overrides and paragraph border residue. Keep the
# requested black academic typography and retain the explicit table borders.
for root in (doc.styles.element,doc.element):
    for border in root.xpath('.//w:pBdr'):border.getparent().remove(border)
    for fonts in root.xpath('.//w:rFonts'):
        for attr in list(fonts.attrib):
            if 'Theme' in attr:del fonts.attrib[attr]
        for attr in ('ascii','hAnsi','eastAsia','cs'):fonts.set(qn('w:'+attr),'Times New Roman')
versions=OUT/'versions';versions.mkdir(exist_ok=True)
for name in ('MTech_Thesis_Report.docx','MTech_Thesis_Report.md','chapter_evidence.json','report_build.json'):
    old=OUT/name
    if old.exists():shutil.copy2(old,versions/f'{old.stem}_before_{stamp}{old.suffix}')
target=OUT/'MTech_Thesis_Report.docx';doc.save(target)
source=OUT/'MTech_Thesis_Report.md';source.write_text('\n'.join(md),encoding='utf-8')
shutil.copy2(target,versions/f'MTech_Thesis_Report_{stamp}.docx')
mapping=[
{'chapter':'Introduction and related methods','evidence':['docs/Research_Protocol.md','docs/Thesis_Outline.md'],'state':'written from fixed scope'},
{'chapter':'Datasets and study design','evidence':['artifacts/datasets/audit.json','data/manifests/actor_split.json','data/manifests/corpus.json','docs/Pilot_Annotation_Guide.md','docs/Pilot_Recording_Pack.md'],'state':'benchmark audit complete; pilot collection open'},
{'chapter':'Training methodology','evidence':['configs/research.json','artifacts/selection.json','artifacts/runs/'],'state':'six measured runs complete'},
{'chapter':'English benchmark results','evidence':[latest['path'],'artifacts/runs/','artifacts/verification/reproduced_training.json'],'state':'measured results preserved'},
{'chapter':'Application and user interaction','evidence':['docs/Project_Requirements.md','artifacts/verification/user_flow_upload.jpg','artifacts/verification/user_flow_record.jpg','artifacts/verification/browser_analysis.json','artifacts/verification/user_flow_acceptance.json','artifacts/verification/microphone_acceptance.json','artifacts/verification/safari_microphone_result.png'],'state':('upload and Safari microphone recording path verified; two-speaker correctness remains open' if microphone_passed else 'interface and upload verified; physical microphone acceptance open')},
{'chapter':'Verification and pilot evaluation','evidence':['artifacts/checkpoints.json','artifacts/verification/checks.json','artifacts/verification/endurance.json','data/pilot/registry.json'],'state':'software checks complete; natural pilot scoring open'},
{'chapter':'Discussion and next steps','evidence':['artifacts/thesis/Measured_Results.md','docs/Next_Checkpoints.md','docs/Project_Status.md','artifacts/project_status.json','docs/Pilot_Recording_Pack.md'],'state':'English findings discussed; continuous and multilingual conclusions open'}]
(OUT/'chapter_evidence.json').write_text(json.dumps({'created_at':datetime.now(timezone.utc).isoformat(),'report':target.name,'selection_id':selection['selection_id'],'chapters':mapping},indent=2))
sources=['configs/research.json','artifacts/selection.json','artifacts/datasets/audit.json',latest['path'],'artifacts/checkpoints.json','artifacts/verification/checks.json','artifacts/verification/endurance.json','artifacts/verification/microphone_acceptance.json','docs/Project_Requirements.md','docs/Next_Checkpoints.md','src/abi/web/app.js','src/abi/pipeline.py','src/abi/analytics.py']+figure_sources+[f"artifacts/runs/{r['run_id']}/run.json" for r in runs]
(OUT/'report_build.json').write_text(json.dumps({'created_at':datetime.now(timezone.utc).isoformat(),'report':target.name,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'sources':[{'path':p,'sha256':hashlib.sha256((BASE/p).read_bytes()).hexdigest()} for p in sources],'render_review':'pending'},indent=2))
print(json.dumps({'report':str(target),'markdown':str(source),'chapter_map':str(OUT/'chapter_evidence.json'),'tables':table_number,'figures':figure_number}))
