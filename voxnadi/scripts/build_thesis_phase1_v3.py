"""Continue the reviewed thesis using the supplied final Phase-I format.

Authoring only: scientific figures and reconciled measurements are inputs.
Use the bundled document runtime. Publish only after page-by-page review.
"""
from copy import deepcopy
from datetime import datetime
from io import BytesIO
from pathlib import Path
import csv
import hashlib
import json
import re
from zipfile import ZipFile

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
import build_thesis_v2 as b

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/thesis/report-build-20261201-v3'
OLD=ROOT/'artifacts/thesis/report-build-20261123-v2'
STUDY=ROOT/'artifacts/experiments/generalisation-improvement-v3'
TEMPLATE=OUT/'reference/1_MTech_DS_Batch2025_Project_Phase-I_Final_Report_Format.docx'
TITLE='Multilingual Indian Speech Emotion Recognition and Audio Behavior Intelligence'
PERSON={'student':'Himanshi Patel','roll':'25MDS006','academic':['Dr. Archana Nigam','Dr. Sonam Nahar'],'industrial':'Hit Kalariya'}
LANG={'en':'English','hi':'Hindi','gu':'Gujarati'}
LABELS=['neutral','happy','sad','angry']

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tx(t):return {'type':'text','text':t}
def hd(t):return {'type':'heading','text':t}
def fig(c,f,width=6.15):return {'type':'figure','caption':c,'file':f,'width':width}
def tab(c,rows,widths=None,numeric=False):return {'type':'table','caption':c,'rows':rows,'widths':widths,'numeric':numeric}
def page(title,blocks,chapter=None,front=False,index=False):return {'title':title,'blocks':blocks,'chapter':bool(chapter) and str(title).startswith(('Chapter','Appendix')),'chapter_id':chapter,'front':front,'index':index}
def score(v,k):return f"{float(v[k+'_mean']):.3f} ± {float(v[k+'_sd']):.3f}"

def assemble():
    old=read(OLD/'report_content.json');verified=read(OUT/'verified_validation.json');pdata=read(OUT/'presentation_data.json')
    current=read(STUDY/'selection/screened_recipes.json')
    def oldpage(i,title=None):
        p=deepcopy(old[i]);p['title']=title or p['title'];return p
    def keep(i,types=None):return [deepcopy(x) for x in old[i]['blocks'] if types is None or x['type'] in types]
    abstract=[
        'Speech emotion recognition estimates vocal expression from acoustic patterns, but class imbalance and limited speaker diversity can weaken generalisation across languages. This project develops VoxNadi for English, Hindi and Gujarati, combining four-class emotion recognition with speech activity detection, transcription, speaker diarization and acoustic behaviour analysis. The target categories are neutral, happy, sad and angry.',
        'The audited collection contains 32,442 recordings: 10,964 English, 10,736 Hindi and 10,742 Gujarati. A seven-family comparison trains 63 classifiers across three seeds and reports 147 source-level evaluations. It retains an MFCC benchmark, a CNN–BiLSTM attention model and trained heads over five frozen pretrained representations. Primary-test Macro F1 is 0.958 for the selected English emotion2vec+ head, 0.545 for Hindi XLS-R and 0.372 for Gujarati XLS-R.',
        'A further 43 exploratory fits examine sampling, layer pooling, English layer-weight initialisation and learning rate without adding recordings. On the same validation cohorts, three-seed mean Macro F1 improves from 0.643 to 0.770 in Hindi and from 0.531 to 0.668 in Gujarati. The preserved English candidate remains stronger than the new XLS-R candidate. Fixed equal-weight ensembles do not improve the respective strongest candidates. These validation findings require independent confirmation and cannot replace the earlier test results.',
        'The application supports language selection, upload or microphone recording, synchronised playback, speaker timelines, expression estimates and exports. A short-clip transcription comparison confirms decoding feasibility for SraVaani and Whisper, while reference-based transcription accuracy remains unmeasured. Sparse Gujarati minority examples, concentrated Hindi and Gujarati training voices, possible encoder pretraining exposure and unavailable independent conversational emotion labels limit the conclusions. Phase II will prioritise fresh speakers, balanced annotations, calibration and continuous-conversation evaluation.'
    ]
    assert 250<=sum(len(x.split()) for x in abstract)<=300
    pages=[page('VoxNadi',[{'type':'cover'}],front=True),page("CANDIDATE'S DECLARATION",[{'type':'declaration'}],front=True),page('CERTIFICATE',[{'type':'certificate'}],front=True),page('Acknowledgement',[
        tx('I express my sincere gratitude to my academic supervisors, Dr. Archana Nigam and Dr. Sonam Nahar, for their guidance and constructive feedback throughout this project. I thank my industrial supervisor, Hit Kalariya, for the practical perspective and support provided during the work.'),
        tx('I acknowledge the Department of Computer Science and Engineering, School of Technology, Pandit Deendayal Energy University, Gandhinagar, for the academic environment supporting this study. I also thank the participants who consented to development recordings and the researchers and maintainers who made the cited datasets, software and pretrained models available.'),
        tx('The conclusions in this report follow the measured experiments and their stated limitations. The contribution of the present work is the audited multilingual comparison, the downstream training experiments and the integration of the conversation-analysis prototype.'),
        tx('Himanshi Patel (25MDS006)')],front=True),page('Abstract',[tx(x) for x in abstract],front=True),
        page('Table of Contents',[{'type':'index','kind':'contents','start':0,'limit':28}],front=True),
        page('Table of Contents continued',[{'type':'index','kind':'contents','start':28,'limit':28}],front=True),
        page('List of Figures',[{'type':'index','kind':'figures','start':0,'limit':27}],front=True),
        page('List of Tables',[{'type':'index','kind':'tables','start':0,'limit':27}],front=True),
        page('List of Abbreviations',[tab('',[['Abbreviation','Meaning'],['SER','Speech emotion recognition'],['MFCC','Mel-frequency cepstral coefficients'],['CNN','Convolutional neural network'],['BiLSTM','Bidirectional long short-term memory'],['VAD','Voice activity detection'],['ASR / STT','Automatic speech recognition / speech to text'],['UAR','Unweighted average recall'],['F1','Harmonic mean of precision and recall'],['ROC / AUC','Receiver operating characteristic / area under curve'],['CE','Cross-entropy'],['SD','Sample standard deviation across seeds'],['DER','Diarization error rate'],['WER / CER','Word / character error rate'],['PCM','Pulse-code modulation'],['RMS','Root mean square'],['RTF','Real-time factor']],[.25,.75])],front=True)]
    p=oldpage(11);p['blocks'][-1]=tx('The study includes English, Hindi and Gujarati. Its audited collection exceeds ten thousand recordings per language, including reserved evaluation recordings. The research contribution comprises 63 fits in the seven-family comparison and 43 additional fits studying generalisation. The operational prototype continues to use its existing English WavLM classifier. The newer language-specific candidates remain offline until continuous-speech qualification.');pages.append(p)
    p=oldpage(12,'1.3 Objectives and scope');p['blocks'][1]['rows'][1:]=[
        ['RQ1 Representation','Compare seven families on fixed language-specific partitions and external corpora'],
        ['RQ2 Adaptation','Measure sampling, layer pooling, transferred layer weights and learning-rate effects on validation'],
        ['RQ3 Conversation analysis','Integrate speech, text, anonymous speaker activity and expression; quantify available timing evidence']]
    p['blocks'][2]['text']='1.4 Relevance to Data Science and machine learning';pages.append(p)
    pages.append(oldpage(13))
    p=oldpage(14);p['blocks']=p['blocks'][:3]+[tx('Its pretraining lineage includes established emotion corpora [7], [8], so project-level split separation cannot establish that the encoder never encountered related English evaluation material. Fresh recordings are required for stronger confirmation.')];pages.append(p)
    p=oldpage(15,'2.3 Related studies and research gaps');p['blocks'][0]['rows']=p['blocks'][0]['rows'][:6]+[
        ['Goel et al. 2024 [22]','Co-attention and multitask learning with leave-speaker-out evaluation','Introduces BhavVani and motivates independent-speaker assessment; published scores use a different protocol.'],
        ['Guo et al. 2017 [17]','Confidence calibration','A discriminative score does not establish calibrated emotion probabilities.']]
    p['blocks']=p['blocks'][:2]+[tx('The key gaps are insufficient regional-language emotion coverage, unequal independent-voice support and mismatch between acted clips and conversations. Rasa provides expressive recordings but only two source voices per target language [15]. Basis supplies controlled repeated readings [12]. These source structures motivate grouped partitions, explicit support counts and separate natural-conversation evaluation. The present study addresses these gaps through measured comparisons and controlled adaptation, while retaining the remaining uncertainty.')];pages.append(p)
    p=oldpage(17);p['blocks'][2]=fig('Figure 3.1 Conversation-analysis workflow','presentation_pipeline.png',6.0);pages.append(p)
    pages.append(oldpage(18))
    p=oldpage(19);p['blocks']=p['blocks'][:2]+[tx('The accepted class counts differ strongly across languages. The two most represented training source IDs supply about 23.8% of English clips, 86.4% of Hindi clips and 96.8% of Gujarati clips. Counting recordings alone therefore overstates independent voice diversity. Distinct source IDs are source metadata, not verified cross-corpus identities. Gujarati validation and primary test contain only four clips for each minority emotion.')];pages.append(p)
    pages.append(oldpage(20))
    p=oldpage(22,'3.5 Features and implemented models');pages.append(p)
    p=oldpage(23,'3.6 Training and validation strategy');p['blocks'][-1]=tx('The seven-family comparison contains 63 fits and 147 source evaluations. A separate exploratory study completes 43 additional fits: 15 Hindi, 15 Gujarati and 13 English. It reuses the fixed data assignments and training-only normalisation. These later choices repeatedly inspect validation performance, so they need independent confirmation. Earlier test results remain descriptive results of the original selected families and are never substituted with later validation scores.');pages.append(p)
    pages.append(page('3.7 Sampling and layer adaptation',[
        tx('The additional study freezes HuBERT or XLS-R encoder parameters and trains a small downstream head. Per-layer means are cached without padding frames. Uniform pooling averages the available encoder layers; learned pooling trains softmax weights over those layer means. Hindi and Gujarati transfer only the English learned layer-weight initialisation. Their classifier heads and normalisation remain language-specific.'),
        tab('Table 3.5 Controlled adaptation conditions',[
            ['Factor','Conditions'],['Sampling','Uniform order; uniform replacement; emotion-balanced replacement; emotion then source then speaker then recording'],['Layer pooling','Last layer; uniform mixture; learned softmax mixture'],['Initialisation','Target-only layer weights or English layer weights'],['Learning rate','0.001, 0.0003, 0.0001'],['Fixed optimisation','AdamW, weight decay 0.0001, batch 32, dropout 0.3, maximum 50 epochs, patience 8'],['Replication','Screen recipes at seed 42, then complete seeds 43 and 44 for each selected recipe']],[.28,.72]),
        tx('The new sampling conditions use unweighted cross-entropy so that a replacement sampler is not combined with inverse-frequency loss weighting. The original weighted-loss classifier provides the preserved reference. Within the new study, comparisons change one factor at a time where possible. The initial reference-to-new transition changes both sampling and the loss objective and is interpreted as a recipe comparison.'),
        tx('For per-layer means hₗ and trainable weights aₗ, pooled features satisfy z = Σₗ softmax(a)ₗ hₗ. The classifier computes p = softmax(W₂ dropout(ReLU(W₁ z + b₁)) + b₂). The encoders remain frozen throughout these fits.')],3))
    p=oldpage(24,'3.8 Evaluation measures and software');p['blocks'][0]=tx('Accuracy = correct predictions / N. Precision = TP / (TP + FP), recall = TP / (TP + FN), and F1 = 2PR / (P + R). Macro F1 is the mean of the four class F1 values; UAR is the mean of the four recalls. Zero denominators contribute zero. Confusion matrices retain counts and row percentages. One-vs-rest ROC curves use saved class scores and are descriptive, without threshold selection.');p['blocks'][1]=tx('Mean ± sample SD describes seeds 42, 43 and 44 on one fixed split. It measures fitting variability rather than population uncertainty. Speaker-bootstrap intervals are reported only when every reference class has at least eight source speaker IDs. The Hindi and Gujarati minority cohorts do not meet this requirement. Accuracy, Macro F1, UAR and class support must be read together.');pages.append(p)
    pages.append(oldpage(25))
    p=oldpage(26,'4.3 Language selection recording and playback');p['blocks'].extend(keep(28,['text']));pages.append(p)
    p=oldpage(27);p['blocks'].append(tx('For a live session, incoming windows are provisional. Final processing can reconcile speaker assignments and timing after recording ends. Neutral is a learned category, unknown represents an uncertain decision, and insufficient evidence marks ineligible audio. Predicted class scores and the display animation do not constitute independent correctness checks.'));pages.append(p)
    p=oldpage(29,'4.5 Timelines acoustic analysis and verification');p['blocks']=p['blocks'][:1]+keep(30,['table'])+[tx('The waveform, pitch and relative energy are signal measurements. Speaker activity and expression are model estimates. A 600-second SBC006 excerpt supplies public speaker/overlap timing references. A separate 30-minute repeated-utterance stream measures technical endurance only. The consented 5:14 English development take contains two speakers, but no independent emotion annotation. These recordings do not establish live conversational emotion accuracy.')];pages.append(p)
    # Original reserved results remain clearly labelled and numerically intact.
    fixed=[]
    for l,name in LANG.items():
        primary={'en':'cremad','hi':'vishlb_hindi_v1','gu':'basis_gu_in'}[l]
        family={'en':'emotion2vec','hi':'xls-r','gu':'xls-r'}[l]
        r=next(r for r in pdata['old_summary'] if (r['language'],r['corpus'],r['model'])==(l,primary,family))
        fixed.append([name,b.MODEL_NAMES[family],score(r,'accuracy'),score(r,'macro_f1'),score(r,'uar')])
    pages.append(page('Chapter 5: Results and Analysis',[
        hd('5.1 Original reserved evaluation'),
        tx('The original family selection uses mean validation Macro F1 across three seeds. The selected families are emotion2vec+ Base for English and XLS-R 300M for Hindi and Gujarati. Table 5.1 retains their earlier reserved primary-test results. These are separate from the later exploratory validation findings.'),
        tab('Table 5.1 Selected-family primary-test performance',[['Language','Family','Accuracy','Macro F1','UAR']]+fixed,[.15,.23,.206,.207,.207],True),
        fig('Figure 5.1 Seven-family primary-test comparison','model_language_overview.png'),
        tx('The Gujarati test contains 78 neutral clips and four clips for each other class. A neutral-only reference reaches 86.7% accuracy but only 0.232 Macro F1. Hindi has 399 test clips from two source IDs. English has 754 primary-test clips from 14 actors. Strong English emotion2vec+ results remain qualified by possible encoder pretraining exposure.')],5,index=True))
    p=oldpage(35,'5.2 Model and corpus performance comparison');pages.append(p)
    p=oldpage(37,'5.3 Primary-test confusion matrices');pages.append(p)
    valrows=[['Language and condition','Accuracy','Macro F1','UAR']]
    for l,name in LANG.items():
        for cond,label in [('preserved selected family','Preserved'),('new trained candidate','New XLS-R'),('fixed 50:50 ensemble','50:50 ensemble')]:
            r=next(r for r in pdata['validation_summary'] if r['language']==l and r['condition']==cond)
            valrows.append([name+' / '+label,*[score(r,k) for k in ['accuracy','macro_f1','uar']]])
    pages.append(page('5.4 Updated validation comparison',[
        tx('The same validation cohorts contain 702 English, 400 Hindi and 76 Gujarati recordings. All scores in this section are exploratory validation measurements. The Hindi and Gujarati changes are compared with the preserved family on these identical cohorts, rather than with the earlier test values.'),
        tab('Table 5.2 Validation performance across three seeds',valrows,[.34,.22,.22,.22],True),
        fig('Figure 5.2 Validation Macro F1 and seed variation','validation_improvement.png'),
        tx('Hindi improves by 12.65 percentage points in mean Macro F1 and Gujarati by 13.61 points. English retains the stronger preserved emotion2vec+ head. The fixed 50:50 ensemble fails to outperform the strongest respective candidate in every language. No new candidate is promoted to the application solely from these results.')],5))
    erows=[['Language / emotion','Precision','Recall','F1','Clips']]
    for l,name in LANG.items():
        for c in LABELS:
            r=verified['class_results'][l]['new'][c]
            erows.append([name+' / '+c.title(),*[f"{r[k]['mean']:.3f} ± {r[k]['sd']:.3f}" for k in ['precision','recall','f1-score']],str(int(r['support']))])
    pages.append(page('5.5 Emotion-wise classification performance',[
        tab('Table 5.3 New XLS-R validation performance by emotion',erows,[.29,.19,.19,.19,.14],True),
        fig('Figure 5.3 Emotion F1 before and after adaptation','validation_emotion_f1.png'),
        tx('Each value is a three-seed mean ± sample SD. The new recipe improves Hindi neutral recall from 25.0% to 62.0%, while angry recall falls from 71.7% to 68.7%. Gujarati sad and angry recall improve to 66.7% and 58.3%, while happy recall falls from 91.7% to 83.3%. Improved aggregate performance therefore does not mean that every emotion improves. Gujarati minority results still depend on four clips per class.')],5))
    pages.append(page('5.6 Updated validation confusion matrices',[
        fig('Figure 5.4 Hindi new-candidate validation decisions at seed 42','hi_improved_confusion.png',3.85),
        fig('Figure 5.5 Gujarati new-candidate validation decisions at seed 42','gu_improved_confusion.png',3.85),
        tx('The matrices use the seed-42 best-validation weights, with counts and within-reference percentages. Hindi neutral and angry remain the main confused pair. In Gujarati, one minority prediction changes recall by 25 percentage points. The single-seed views complement the three-seed class table rather than replacing it.')],5))
    p=oldpage(41,'5.7 English learning behaviour');p['blocks'][-1]=tx('The preserved English emotion2vec+ head remains stronger than the new XLS-R candidate on validation. Weighted and unweighted losses have different definitions. Early stopping uses Macro F1 rather than visual convergence. The new English XLS-R history is retained in the appendix.');pages.append(p)
    for l,num in [('hi',8),('gu',9)]:
        r=current[l];h=r['history'];best=next(x for x in h if x['epoch']==r['best_epoch'])
        pages.append(page(f'5.{num} {LANG[l]} updated learning behaviour',[
            fig(f'Figure 5.{num} {LANG[l]} new-candidate measured training history',f'{l}_improved_learning.png'),
            tx(f"The seed-42 recipe retains epoch {r['best_epoch']} of {len(h)} completed epochs. At that epoch, training Macro F1 is {best['train']['macro_f1']:.3f} and validation Macro F1 is {best['validation']['macro_f1']:.3f}. The plotted loss is unweighted cross-entropy measured on each complete partition. Epoch values remain raw, and the dotted line marks the selected epoch."),
            tx('Training and validation curves need not meet. The optimiser fits the training voices, while validation uses different primary source IDs and a different distribution. A confident wrong prediction can raise validation loss even when class decisions improve. Replacement sampling changes update exposure, and sparse minority support causes abrupt changes. Three seeds quantify fitting variation but cannot supply missing speakers.'),
            tx('The improvement study changes sampling, representation pooling, layer-weight initialisation and learning rate. It measures their effect through controlled validation comparisons. Early stopping limits overfitting, while genuinely new participants are still required to assess whether the gains generalise.')],5))
    ablation=read(ROOT/'artifacts/thesis/generalisation-improvement-v3/decision-review-20261129/Decision_Brief.json')
    # Values below are read from the controlled-comparison export, not transcribed.
    with (ROOT/'artifacts/thesis/generalisation-improvement-v3/decision-review-20261129/Ablation_Steps.csv').open() as f:arows=list(csv.DictReader(f))
    write_rows=[['Language','Controlled recipe at seed 42','Macro F1']]
    # Full comparisons appear in the appendix. The selected milestones retain
    # exact identities and are sourced directly from run records.
    for l in ['hi','gu','en']:
        vals=[]
        for p in (STUDY/'runs'/l).glob('*/run.json'):
            r=read(p);i=r['identity']
            if i['seed']!=42 or i['kind']!='xls-r':continue
            if (i['condition']==current[l]['identity']['condition'] and i['pooling'] in ['last','uniform-layers'] and i['initialisation']=='target-only' and i['learning_rate']==.001): vals.append((i['pooling'],r))
        for label,r in sorted(vals):write_rows.append([LANG[l],label.replace('-',' ')+' / target only',f"{r['metrics']['macro_f1']:.3f}"])
        write_rows.append([LANG[l],'Final selected recipe',f"{current[l]['metrics']['macro_f1']:.3f}"])
    pages.append(page('5.10 Ablation analysis and model selection',[
        tab('Table 5.4 Selected adaptation milestones at seed 42',write_rows,[.16,.64,.20],True),
        tx('Hindi selects class-balanced sampling, a learned layer mixture initialised from English, and learning rate 0.0003. Gujarati selects uniform replacement, the transferred learned mixture, and learning rate 0.001. The new English XLS-R recipe selects speaker/source balancing and uniform layer pooling at 0.001. These choices are screened at seed 42 and then replicated at seeds 43 and 44.'),
        tx('Adaptation does not produce a monotonic improvement at every step. For Hindi, target-only learned pooling performs worse than uniform pooling before English initialisation improves it. The Gujarati uniform-replacement last-layer run initially has zero angry recall at seed 42. That failure is retained, and the final pooled recipe changes the outcome. Equal-weight ensembling is also retained as a measured negative result.'),
        tx('Speaker and class imbalance remain distinct. Hierarchical speaker/source sampling reduces exposure to the original dominant source IDs, but cannot add independent voices. The best Gujarati validation recipe uses uniform replacement, illustrating that the most balanced sampler need not win on a sparse validation cohort. Repeated recipe selection can overfit that cohort.')],5))
    pages.append(page('5.11 Transcription feasibility and external candidates',[
        tx('SraVaani-1.0 is a released FastConformer ASR model with approximately 430 million parameters and an FP16 asset of about 900 MB [23]. It supports Hindi, Gujarati and English. It performs transcription, so its inclusion does not directly improve the acoustic emotion classifier.'),
        tab('Table 5.5 Short-clip ASR feasibility comparison',[
            ['Measure','SraVaani','Whisper'],['Development clips','15 (5 per language)','Same 15 clips'],['Non-empty decodes','15 / 15','15 / 15'],['Warm median inference','0.244 s','3.042 s'],['Peak process RSS','2.87 GiB','1.15 GiB'],['Checked references','0','0'],['WER / CER','Not measured','Not measured']],[.40,.30,.30]),
        tx('Both comparisons use identical 16 kHz mono PCM inputs, CPU batch size one and two threads. Warm median inference excludes each model’s first call and does not include model loading or the complete application pipeline. SraVaani uses automatic language behaviour while Whisper receives the selected language. These short-clip timings establish local feasibility, with different process memory use; they do not establish ASR accuracy or long-session performance.'),
        tx('Five additional native emotion systems have authorised model assets prepared: emotion2vec+ Base and Large, SpeechBrain wav2vec2-IEMOCAP, WhissleAI Gujlish and SenseVoiceSmall. Their model-specific inference comparison has not run, so they contribute no scores, confusion matrices or claims of superiority in this report. Any later benchmark must preserve native extra classes and abstentions rather than relabelling them as neutral.')],5))
    pages.append(page('5.12 Discussion and validity',[
        hd('5.12.1 What improved'),tx('The additional study improves Hindi and Gujarati validation Macro F1 on identical partitions while leaving the underlying collection unchanged. The evidence supports useful changes to training exposure and representation aggregation. English keeps its stronger preserved candidate. The final three-seed comparisons, per-emotion tables and single-seed confusion matrices show both improvements and remaining failures.'),
        hd('5.12.2 Threats to generalisation'),tx('Hindi validation and primary test each contain only two source speaker IDs. Gujarati validation contains 64 neutral clips and only four examples of each minority emotion, with two source IDs per minority class. Most training recordings in both languages come from two Rasa source voices. These constraints can favour speaker-specific or source-specific patterns. Source-level identifiers also cannot prove that every identity is disjoint across all external collections.'),
        tx('Many recipes repeatedly inspect the same validation cohorts. The reported gains are exploratory selection results, not an independent final test of the new candidates. Earlier held-out material also had prior feasibility exposure, so genuinely fresh-speaker confirmation is the strongest next evaluation. English emotion2vec+ additionally has possible related-corpus exposure during encoder adaptation.'),
        hd('5.12.3 Operational limits'),tx('Continuous speech introduces overlap, language changes, uncertain expression and segmentation errors. Available transcript references support speaker timing checks, but do not provide independent conversational emotion labels. Speaker-aware smoothing and segmentation ablations, checked WER/CER, calibration and full multilingual pilot evaluation remain future research. Signal animations and confident model scores cannot establish correctness.')],5))
    pages.append(page('Chapter 6: Conclusion',[
        hd('6.1 Phase-I contributions'),
        tx('VoxNadi combines a working recording-to-analysis application with a measured English, Hindi and Gujarati emotion study. The accepted collection contains 32,442 recordings from eight source corpora and ten language-specific source groups. The study retains seven model families, 63 original fits and 147 source evaluations, followed by 43 exploratory adaptation fits.'),
        tx('The original selected-family primary-test Macro F1 is 0.958 for English, 0.545 for Hindi and 0.372 for Gujarati. On fixed validation cohorts, the new study improves Hindi from 0.643 to 0.770 and Gujarati from 0.531 to 0.668. The preserved English emotion2vec+ head remains stronger than the new English XLS-R head. The 50:50 ensembles do not improve the strongest candidates. These conclusions retain the distinction between earlier reserved tests and later model-selection evidence.'),
        tab('Table 6.1 Achievement of the Phase-I objectives',[
            ['Objective','Outcome'],['Comparative SER','Seven families and source-wise model/emotion performance'],['Training improvement','Sampling, pooling, transfer and learning-rate experiments with three-seed replication'],['User workflow','Language selection, upload/record, playback, timelines and exports'],['ASR feasibility','15 development clips decoded by SraVaani and Whisper'],['Independent generalisation','Still requires new speakers and annotated continuous conversations']],[.31,.69]),
        tx('The main contribution is the controlled downstream experiments, source-aware analysis and integrated prototype. Pretrained encoders and speech stages remain attributed to their publishers. Concentrated training voices, sparse minority support and possible encoder exposure limit the results. Further progress depends on stronger independent evaluation as well as model adaptation.')],6,index=True))
    pages.append(page('Chapter 7: Future Scope and Phase-II Plan',[
        hd('7.1 Final Dissertation objectives'),
        tx('During January–May 2027, the priority is independent evaluation in all three languages. New speakers should remain in a single global partition across languages. Two fluent annotators should label speech, speaker activity, overlap, transcript and perceived expression independently, with uncertain emotion retained and disagreements adjudicated. The work will then qualify the new language-specific candidates for continuous speech and assess calibration, abstention, delay and robustness.'),
        tab('Table 7.1 Proposed month-wise work plan',[
            ['Month','Planned work and expected outcome'],['January 2027','Recruit diverse voices and freeze new confirmation partitions; prioritise Hindi/Gujarati minority coverage'],['February 2027','Complete independent annotation and adjudication; measure agreement and checked ASR references'],['March 2027','Run prespecified candidate, calibration and segmentation/context comparisons on separated data'],['April 2027','Integrate qualified language-specific models; evaluate continuous-session timing, coverage and errors'],['May 2027','Complete independent confirmation, Final Dissertation and demonstration; prepare a manuscript if supported']],[.23,.77]),
        hd('7.2 Expected outcomes and applications'),
        tx('Expected outcomes are stronger speaker coverage, independently checked conversational results and a qualified three-language analysis application. Longer-term extensions may examine additional languages or multimodal signals after the acoustic system is validated. Audio-review and interaction-analysis tools are potential applications. Publication and deployment depend on the final evidence and are not assumed outcomes.')],7,index=True))
    refs=[x for p in old if p['title'].startswith('References') for x in keep(old.index(p),['reference'])]
    refs += [{'type':'reference','text':'[22] A. Goel, M. Hira and A. Gupta, “Exploring Multilingual Unseen Speaker Emotion Recognition: Leveraging Co-Attention Cues in Multitask Learning,” Proc. Interspeech, pp. 2340–2344, 2024, doi: 10.21437/Interspeech.2024-1820. https://www.isca-archive.org/interspeech_2024/goel24_interspeech.html'},
             {'type':'reference','text':'[23] ARTPARK-IISc, “SraVaani-1.0,” model card and released inference assets. Accessed: Dec. 1, 2026. https://huggingface.co/ARTPARK-IISc/SraVaani-1.0'}]
    for i in range(0,len(refs),8):pages.append(page('References' if i==0 else 'References continued',refs[i:i+8],index=i==0))
    # Preserve detailed seven-family comparisons and diagnostics in appendices.
    for j,i in enumerate([32,33,34,36,38,39,40,42,43,61,66,68]):
        p=oldpage(i);p.update(title='Appendix A Extended Original Study Results' if j==0 else 'Source-wise emotion counts' if i==66 else re.sub(r'^\d+\.\d+\s*','',p['title']),chapter=j==0,chapter_id='A',index=j==0)
        if i in [32,33,34]:p['blocks'][0]['text']=p['blocks'][0]['text'].replace('The primary','The original primary')
        pages.append(p)
    for j,i in enumerate(range(52,58)):
        language=['English','Hindi','Gujarati'][j//2]
        p=oldpage(i,f'{language} detailed emotion performance, part {j%2+1}')
        p.update(chapter=False,chapter_id='A',index=False)
        pages.append(p)
    pages.append(page('Appendix B Additional Adaptation Results',[
        fig('Figure B.1 New English XLS-R learning history','en_improved_learning.png'),
        fig('Figure B.2 New English validation confusion matrix at seed 42','en_improved_confusion.png',3.25),
        tx('The new English XLS-R candidate reaches validation Macro F1 0.898 ± 0.006 across three seeds, below the preserved emotion2vec+ candidate at 0.958 ± 0.002. The exploratory result is retained despite failing to improve the strongest English model.')],'B',index=True))
    pages.append(page('Adapted-candidate ROC analysis',[
        fig('Figure B.3 New XLS-R validation ROC curves at seed 42','improved_validation_roc.png'),
        tab('Table B.1 Descriptive adapted-candidate validation AUC', [['Language','Neutral','Happy','Sad','Angry']]+[[LANG[l],*[f"{read(OUT/'validation_roc.json')[l][c]:.3f}" for c in LABELS]] for l in LANG],[.24,.19,.19,.19,.19],True),
        tx('ROC curves describe score ranking on validation material used for model selection. They do not establish confidence calibration or independent confirmation. Gujarati minority curves contain four positive recordings per emotion, so their apparent smoothness cannot compensate for limited support.')],'B'))
    for l,name in LANG.items():
        runs=[]
        for runfile in (STUDY/'runs'/l).glob('*/run.json'):
            r=read(runfile);i=r['identity'];runs.append((i,r))
        runs.sort(key=lambda v:(v[0]['kind'],v[0]['condition'],v[0]['pooling'],v[0]['initialisation'],v[0]['learning_rate'],v[0]['seed']))
        codes={'uniform':'UO','uniform-replacement':'UR','class-balanced':'CB','speaker-source-balanced':'SS'}
        pools={'last':'L','uniform-layers':'UM','learned-layers':'LM'}
        rr=[['Encoder','Sample','Pool','Init','LR','Seed','Epoch','F1']]
        for i,r in runs:rr.append([i['kind'],codes.get(i['condition'],i['condition']),pools[i['pooling']],'E' if i['initialisation']=='english-layer-weights' else 'T',f"{i['learning_rate']:.4f}",str(i['seed']),str(r['best_epoch']),f"{r['metrics']['macro_f1']:.3f}"])
        pages.append(page(name+' exploratory recipe results',[
            tab('Table B.2 '+name+' additional training fits',rr,[.16,.12,.10,.09,.15,.10,.12,.16],True),
            tx('F1 is validation Macro F1 at the retained epoch. Sampling codes: UO uniform order, UR uniform replacement, CB class-balanced replacement, SS emotion/source/speaker hierarchy. Pooling codes: L last layer, UM uniform mixture, LM learned mixture. Initialisation: T target-only, E English layer weights. Each row is one additional fit; the preserved reference and arithmetic ensemble are not additional fits.'),
            tx('Recipe selection repeatedly inspects the same validation cohort. These exploratory measurements do not constitute an independent comparison on new speakers.')],'B'))
    playback=keep(28,['figure'])[0];playback['width']=4.6
    acoustics=keep(29,['figure'])[1]
    pages.append(page('Appendix C Application Output Examples',[
        playback,
        tx('The saved application capture shows synchronised playback and the measured frequency display for the 30-second SBC006 demonstration. It contains 22.3 seconds of detected speech, two estimated speakers and 0.59 seconds of estimated overlap. These are prototype outputs rather than independent reference annotations.'),
        tx('The visible expression estimate comes from the established English WavLM classifier. The new language-specific offline candidates have not yet replaced that classifier. Playback and exports allow the source audio to be reviewed alongside the reconciled intervals.')],'C',index=True))
    pages.append(page('Acoustic behaviour example',[
        acoustics,
        tx('Pitch and relative signal energy describe acoustic variation in the same source recording. Pitch depends on the valid voiced frames and may be unavailable for non-voiced intervals. Signal energy is relative to the digital waveform rather than a calibrated sound-pressure measurement.'),
        tx('These measurements support inspection of pauses, activity and vocal changes. They do not independently establish an emotion category. The emotion classifier uses its learned representation, while reference annotations are required to measure whether the resulting labels are correct.')],'C'))
    # Re-number every float by its actual chapter and add adjacent prose references.
    count={}
    for p in pages:
        for block in p['blocks']:
            if block['type'] not in ['figure','table'] or not block['caption']:continue
            key=(p['chapter_id'],block['type']);count[key]=count.get(key,0)+1
            kind='Figure' if block['type']=='figure' else 'Table'
            block['caption']=re.sub(r'^(?:Table|Figure)\s+[A-Z0-9]+\.\d+',f'{kind} {p["chapter_id"]}.{count[key]}',block['caption'])
        # Strip stale old references and replace with actual floats on this page.
        for block in p['blocks']:
            if block['type']=='text':block['text']=re.sub(r'\s*\((?:Tables?|Figures?) [A-Z0-9][^)]*\)','',block['text'])
        floats=[re.match(r'(?:Figure|Table) [A-Z0-9]+\.\d+',x['caption']).group() for x in p['blocks'] if x['type'] in ['figure','table'] and x['caption']]
        first=next((x for x in p['blocks'] if x['type']=='text'),None)
        if floats and first:first['text']=first['text'].rstrip('.')+' ('+'; '.join(floats)+').'
    # Keep indexes concise: chapters, major body section pages, and appendices.
    for p in pages:
        if not p['front'] and p.get('chapter_id') in range(1,8):p['index']=True
    # Two list pages only if the actual content needs them. They are generated,
    # never silently clipped at the last listed entry.
    for kind,title in [('figures','List of Figures'),('tables','List of Tables')]:
        total=sum(bool(x.get('caption')) for p in pages for x in p['blocks'] if x['type']==('figure' if kind=='figures' else 'table'))
        slot=next(i for i,p in enumerate(pages) if p['title']==title)
        for offset,start in enumerate(range(27,total,27),1):pages.insert(slot+offset,page(title+' continued',[{'type':'index','kind':kind,'start':start,'limit':27}],front=True))
    return pages

def render(pages):
    b.OUT=OUT;b.FIG=OUT/'figures';b.WIDTH=6.24
    doc=Document(TEMPLATE)
    for child in list(doc._element.body):
        if child.tag!=qn('w:sectPr'):doc._element.body.remove(child)
    doc.core_properties.title=TITLE;doc.core_properties.author=PERSON['student'];doc.core_properties.last_modified_by=PERSON['student'];doc.core_properties.subject='PRDS651T Project Phase-I, M.Tech Data Science, PDEU';doc.core_properties.comments=''
    doc.settings.element.append(b.xml('updateFields',val='true'))
    b.setup_section(doc.sections[0],front=True)
    entries={'contents':[],'figures':[],'tables':[]};anchors=set();front=sum(p['front'] for p in pages)
    # Actual labels are reconciled after the first PDF render.
    for i,p in enumerate(pages):
        label=str(i-front+1)
        if p['index']:entries['contents'].append((p['title'],label,b.anchor(p['title'])))
        for x in p['blocks']:
            if x['type']=='heading' and re.match(r'^\d+\.\d+\s',x['text']):entries['contents'].append((x['text'],label,b.anchor(x['text'])))
            if x['type'] in ['figure','table'] and x['caption']:entries['figures' if x['type']=='figure' else 'tables'].append((x['caption'],label,b.anchor(x['caption'])))
    nav=[];source=[]
    for i,p in enumerate(pages):
        if i==front:b.setup_section(doc.add_section(WD_SECTION_START.NEW_PAGE),front=False)
        title=p['title'].upper() if p['chapter'] else p['title']
        h=b.paragraph(doc,title,18 if i==0 else 16 if p['chapter'] or p['front'] else 14,after=12,bold=True,style='Title' if i==0 else 'Heading 1' if p['chapter'] or p['front'] else 'Heading 2',align=WD_ALIGN_PARAGRAPH.CENTER if p['chapter'] or p['front'] else WD_ALIGN_PARAGRAPH.LEFT,keep=True,line=1.1)
        if i not in [0,front]:h.paragraph_format.page_break_before=True
        if p['index']:b.bookmark(h,b.anchor(p['title']),anchors)
        source.append(f'<!-- PAGE {i+1} -->\n# {p["title"]}\n')
        for x in p['blocks']:
            kind=x['type']
            if kind=='text':b.paragraph(doc,x['text']);source.append(x['text']+'\n')
            elif kind=='heading':
                pp=b.paragraph(doc,x['text'],12 if re.match(r'^\d+\.\d+\.\d+\s',x['text']) else 14,bold=True,before=5,after=5,align=WD_ALIGN_PARAGRAPH.LEFT,style='Heading 3',keep=True)
                if re.match(r'^\d+\.\d+\s',x['text']):b.bookmark(pp,b.anchor(x['text']),anchors)
            elif kind=='table':
                if x['caption']:
                    pp=b.paragraph(doc,x['caption'],12,after=4,align=WD_ALIGN_PARAGRAPH.CENTER,keep=True,line=1.05);b.bookmark(pp,b.anchor(x['caption']),anchors)
                    with (OUT/'tables'/(re.sub(r'[^A-Za-z0-9]+','_',x['caption'])+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:csv.writer(f).writerows(x['rows'])
                b.table(doc,x['rows'],x['widths'],x['numeric']);source.append(x['caption']+'\n'+'\n'.join('| '+' | '.join(row)+' |' for row in x['rows'])+'\n')
            elif kind=='figure':
                path=OUT/'figures'/x['file'];pp=b.paragraph(doc,'',align=WD_ALIGN_PARAGRAPH.CENTER,keep=True,line=1,after=2)
                pic=pp.add_run().add_picture(str(path),width=Inches(x['width']));pic._inline.docPr.set('descr',x['caption'])
                pp=b.paragraph(doc,x['caption'],12,after=6,align=WD_ALIGN_PARAGRAPH.CENTER,line=1.05);b.bookmark(pp,b.anchor(x['caption']),anchors);source.append(f'![{x["caption"]}]({path})\n')
            elif kind=='reference':
                pp=b.paragraph(doc,x['text'],12,after=10,align=WD_ALIGN_PARAGRAPH.LEFT,line=1.5);pp.paragraph_format.keep_together=True;pp.paragraph_format.left_indent=Inches(.27);pp.paragraph_format.first_line_indent=Inches(-.27);source.append(x['text']+'\n')
            elif kind=='code':
                pp=b.paragraph(doc,x['text'],12,line=1.05,align=WD_ALIGN_PARAGRAPH.LEFT);pp.paragraph_format.keep_together=True
                for r in pp.runs:r.font.name='Courier New'
            elif kind=='index':
                for title,label,target in entries[x['kind']][x['start']:x['start']+x['limit']]:
                    pp=b.paragraph(doc,'',after=5,align=WD_ALIGN_PARAGRAPH.LEFT,line=1.05);pp.paragraph_format.tab_stops.add_tab_stop(Inches(6.24),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS)
                    link=b.xml('hyperlink',anchor=target);link.append(b.run_style(pp.add_run(title),12)._r);pp._p.append(link);b.run_style(pp.add_run('\t'+label),12)
                    nav.append({'title':title,'anchor':target,'planned_page_label':label})
            elif kind=='cover':
                for text,size,space,bold in [(TITLE,18,8,True),('PRDS651T Project Phase-I\nEnd-Semester Final Report',14,16,True),('Submitted by\nHimanshi Patel\nRoll Number: 25MDS006',12,18,False),('M.Tech Data Science (Batch 2025)',12,10,True),('Academic Supervisors\nDr. Archana Nigam\nDr. Sonam Nahar',12,14,False),('Industrial Supervisor\nHit Kalariya',12,10,False),('Department of Computer Science and Engineering\nSchool of Technology\nPandit Deendayal Energy University (PDEU)\nGandhinagar',12,16,False),('Semester III\nAcademic Year 2026–27',12,12,False)]:b.paragraph(doc,text,size,before=space,after=4,bold=bold,line=1.2,align=WD_ALIGN_PARAGRAPH.CENTER)
            elif kind in ['declaration','certificate']:
                # Clone actual institutional components and patch their text
                # without replacing their paragraph/run properties.
                td=Document(TEMPLATE);paras=td.paragraphs
                start=next(j for j,q in enumerate(paras) if q.text.strip()==("CANDIDATE'S DECLARATION" if kind=='declaration' else 'CERTIFICATE'))
                stop=next((j for j in range(start+1,len(paras)) if paras[j].text.strip()=='CERTIFICATE'),len(paras)) if kind=='declaration' else len(paras)
                fields=[]
                for src in paras[start+1:stop]:
                    element=deepcopy(src._p)
                    for sect in list(element.iter(qn('w:sectPr'))):sect.getparent().remove(sect)
                    texts=list(element.iter(qn('w:t')));full=''.join(t.text or '' for t in texts)
                    if not full.strip():continue
                    original=full
                    if full.startswith('I hereby declare'):
                        full=full.replace('________________________________________',TITLE,1)
                        full=full.replace('______________________ (Name and Designation of Supervisor)','Dr. Archana Nigam and Dr. Sonam Nahar (Academic Supervisors)')
                    elif full.startswith('This is to certify'):
                        full=full.replace('________________________________________',TITLE,1).replace('______________________','Himanshi Patel',1).replace('____________','25MDS006',1)
                    elif full.startswith('Name of the Student:'):full='Name of the Student: Himanshi Patel'
                    elif full.startswith('Roll Number:'):full='Roll Number: 25MDS006'
                    elif full.startswith('Name of the Supervisor:'):full='Name of the Supervisor: Dr. Archana Nigam / Dr. Sonam Nahar'
                    elif full.startswith('Place:'):full='Place: Gandhinagar'
                    if full!=original:
                        # Keep each run's original styling. For identity lines,
                        # retain the bold label and put the value into the last
                        # run when available.
                        if ': ' in full and not full.startswith(('I hereby','This is')) and len(texts)>1:
                            label,value=full.split(': ',1);texts[0].text=label+': '
                            for t in texts[1:]:t.text=''
                            texts[-1].text=value
                        else:
                            texts[0].text=full
                            for t in texts[1:]:t.text=''
                    doc._element.body.insert(len(doc._element.body)-1,element);source.append(full+'\n')
    assert len(nav)==sum(len(v) for v in entries.values()),'Index capacity must cover all entries'
    target=OUT/'VoxNadi_MTech_Phase_I_Report_v3.docx';doc.save(target)
    editable={'[Content_Types].xml','word/document.xml','word/_rels/document.xml.rels','word/settings.xml','docProps/core.xml','docProps/app.xml'}
    buf=BytesIO()
    with ZipFile(TEMPLATE) as old,ZipFile(target) as new,ZipFile(buf,'w') as final:
        preserve=set(old.namelist())-editable
        for part in new.infolist():final.writestr(part,old.read(part.filename) if part.filename in preserve else new.read(part.filename))
    target.write_bytes(buf.getvalue())
    (OUT/'VoxNadi_MTech_Phase_I_Report_v3.md').write_text('\n'.join(source))
    (OUT/'navigation.json').write_text(json.dumps({'front_matter_planned_pages':front,'entries':nav},indent=2)+'\n')
    (OUT/'report_content.json').write_text(json.dumps(pages,indent=2)+'\n')
    print(json.dumps({'planned_pages':len(pages),'preliminary_pages':front,'appendix_first_planned_page':next(i+1 for i,p in enumerate(pages) if str(p['title']).startswith('Appendix')),'navigation_entries':len(nav),'docx':str(target)}))

if __name__=='__main__':render(assemble())
