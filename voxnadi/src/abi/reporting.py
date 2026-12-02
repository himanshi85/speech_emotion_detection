from __future__ import annotations
from bisect import bisect_left
import csv
import html
import io
import json
from .common import LABELS, csv_safe, location, now, read_json, write_json


def _split_transcript_row(segment, words):
    text = segment["text"]
    cursor = 0
    previous_end = segment["start_sample"]
    runs = []
    for word in words:
        token = word["text"].strip()
        start, end = word["start_sample"], word["end_sample"]
        if not token or not previous_end <= start < end <= segment["end_sample"]:
            return [segment]
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(token, cursor):
            return [segment]
        text_start = cursor
        cursor += len(token)
        speaker = word.get("speaker_id")
        if runs and runs[-1]["speaker_id"] == speaker:
            runs[-1].update(end_sample=end, text_end=cursor)
        else:
            runs.append({"start_sample": start, "end_sample": end, "speaker_id": speaker,
                         "text_start": text_start, "text_end": cursor})
        previous_end = end
    if text[cursor:].strip():
        return [segment]
    return [
        {"start_sample": run["start_sample"], "end_sample": run["end_sample"],
         "speaker_id": run["speaker_id"], "text": text[run["text_start"]:run["text_end"]]}
        for run in runs
    ]


def transcript_rows(transcript):
    """Show saved word-level labels when the timed words cover the full ASR text."""
    if not transcript:
        return []
    segments = transcript.get("segments", [])
    words = sorted(transcript.get("words") or [], key=lambda word: word["start_sample"])
    starts = [word["start_sample"] for word in words]
    rows = []
    for segment in segments:
        if segment.get("speaker_id") is not None:
            rows.append(segment)
            continue
        first = bisect_left(starts, segment["start_sample"])
        last = bisect_left(starts, segment["end_sample"], lo=first)
        segment_words = words[first:last]
        if any(word.get("speaker_id") is not None for word in segment_words):
            rows.extend(_split_transcript_row(segment, segment_words))
        else:
            rows.append(segment)
    return rows


def result_with_transcript_rows(result):
    transcript = result.get("transcript")
    if not transcript:
        return result
    return {**result, "transcript": {**transcript, "display_segments": transcript_rows(transcript)}}


def session_csv(session, result):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["section", "speaker_id", "start_sample", "end_sample", "label_or_measure", "value", "unit"])
    def row(*values): writer.writerow([csv_safe(x) if isinstance(x, str) else x for x in values])
    row("session", "", "", "", "name", session["name"], "")
    if result.get('model_profile','stable') != 'stable':
        row('model','','','','profile',result['model_profile'],'')
        row('model','','','','checkpoint_sha256',result['model_manifest']['ser_selection'].get('checkpoint_sha256',''),'')
    if result.get('whole_clip_emotion'):
        clip=result['whole_clip_emotion']
        row('whole_clip_emotion','','','',clip['label'],clip['score'],'uncalibrated score; not accuracy')
    for key, value in result["metrics"].items():
        if isinstance(value, (int, float, str)) or value is None:
            row("summary", "", "", "", key, value, "seconds" if key.endswith("seconds") else "")
    for s in result["metrics"].get("speakers", []):
        for key, value in s.items():
            if key != "speaker_id" and isinstance(value, (int, float, str)):
                row("speaker", s["speaker_id"], "", "", key, value, "seconds" if key.endswith("seconds") else "")
    for stage in ("speech", "speakers", "emotions", "emotion_timeline"):
        for s in result.get(stage,[]):
            row(stage, s.get("speaker_id", ""), s["start_sample"], s["end_sample"], s.get("label", stage), s.get("score", ""), "uncalibrated score" if stage == "emotions" else "")
    for s in transcript_rows(result.get("transcript")):
        row("transcript", s.get("speaker_id", ""), s["start_sample"], s["end_sample"], "text", s["text"], "")
    for speaker,summary in [('',result['metrics'])]+[(s['speaker_id'],s) for s in result['metrics'].get('speakers',[])]:
        for label,seconds in summary.get('emotion',{}).get('seconds_by_label',{}).items():
            row('emotion_duration',speaker,'','',label,seconds,'seconds')
        for key,value in summary.get('emotion',{}).items():
            if isinstance(value,(str,int,float)):row('emotion_summary',speaker,'','',key,value,'seconds' if key.endswith('seconds') else '')
        for key,value in summary.get('acoustics',{}).items():
            row('speaker_acoustics',speaker,'','',key,value,'Hz' if key.endswith('hz') else 'dBFS' if key.endswith('dbfs') else '')
    for stage in ('turns','pauses'):
        for s in result['metrics'].get(stage,[]):
            row(stage,s['speaker_id'],s['start_sample'],s['end_sample'],s.get('band',stage),(s['end_sample']-s['start_sample'])/16000,'seconds')
    for s in result['metrics'].get('turn_gaps',[]):
        row('turn_gap',s['from_speaker'],'','',s['to_speaker'],s['seconds'],'seconds')
    for key,value in (result.get('acoustics') or {}).items():
        if key!='trace':row('acoustics','','','',key,value,'Hz' if key.endswith('hz') else '')
    return stream.getvalue()


def session_html(session, result):
    esc = lambda value: html.escape(str(value))
    metrics = result["metrics"]
    rows = "".join(f"<tr><td>{esc(k.replace('_',' '))}</td><td>{esc(round(v,4) if isinstance(v,float) else v)}</td></tr>" for k,v in metrics.items() if isinstance(v,(str,int,float)))
    transcript = "".join(f"<p><small>{s['start_sample']/16000:.2f}s · {esc(s.get('speaker_id') or 'unattributed')}</small><br>{esc(s['text'])}</p>" for s in transcript_rows(result.get('transcript'))) or "<p>No transcript available.</p>"
    warnings = "".join(f"<li>{esc(w['module'])}: {esc(w['message'])}</li>" for w in result["warnings"])
    clip=result.get('whole_clip_emotion')
    clip_html=(f"<h2>Whole short-recording expression</h2><p>{esc(clip['label'].title())} · model score {clip['score']:.3f} (uncalibrated; not accuracy).</p><p>{esc(clip['scope'])}</p>" if clip else '')
    speakers = "".join(f"<h3>{esc(s['speaker_id'])}</h3><pre>{esc(json.dumps(s,indent=2,ensure_ascii=False))}</pre>" for s in metrics.get('speakers',[]))
    figures=''
    for name,stem in result.get('figures',{}).items():
        if not stem:continue
        path=location('artifacts',stem+'.svg')
        if path.exists() and path.resolve().is_relative_to(location('artifacts').resolve()):
            svg=path.read_text();svg=svg[svg.index('<svg'):]
            figures+=f'<h2>{esc(name.title())}</h2><div style="width:100%">{svg}</div>'
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{esc(session['name'])} · VoxNadi</title>
<style>body{{font:15px/1.6 system-ui,sans-serif;max-width:900px;margin:48px auto;padding:0 24px;color:#152631}}h1{{font-size:32px}}small{{color:#546773}}table{{border-collapse:collapse;width:100%}}td{{padding:8px;border-bottom:1px solid #dce4e8}}pre{{white-space:pre-wrap;background:#f2f6f6;padding:18px;overflow-wrap:anywhere}}svg{{width:100%;height:auto}}button{{padding:10px 20px}}@media print{{button{{display:none}}body{{margin:0}}}}</style>
<button onclick="window.print()">Print / save PDF</button><p style="color:#174bb8;font-weight:650">VoxNadi · Saved analysis</p><h1>{esc(session['name'])}</h1>
<p>Language: {esc(session['language'])} · Recorded duration: {result['duration_samples']/16000:.3f}s · Sample clock: 16,000 Hz</p>
<p>Session: {esc(session['id'])}<br>Analysis: {esc(result['created_at'])}<br>Input SHA-256: {esc(result['input_sha256'])}</p>
{clip_html}<h2>Measurements</h2><table>{rows}</table>{figures}{speakers}<h2>Transcript</h2>{transcript}
<h2>Quality and interpretation</h2><ul>{warnings or '<li>No module failure was recorded.</li>'}</ul>
<p>Vocal emotion scores are uncalibrated model outputs. Pitch and energy describe this recording; they do not establish personality or psychological state. Speaker labels are anonymous and local to this recording.</p>
<h2>Processing evidence</h2><pre>{esc(json.dumps({'stage_status':result['stage_status'],'timing':result['timing'],'acoustics_summary':{k:v for k,v in (result.get('acoustics') or {}).items() if k!='trace'}},indent=2))}</pre>
<h2>Model provenance</h2><pre>{esc(json.dumps(result['model_manifest'],indent=2,ensure_ascii=False))}</pre></html>"""


def thesis_package():
    from .training import runs
    from .checkpoints import state
    audit = read_json(location("artifacts/datasets/audit.json"), {})
    selection = read_json(location("artifacts/selection.json"), {})
    latest = read_json(location("artifacts/evaluations/latest.json"), {})
    evaluation = read_json(location(latest["path"]), {}) if latest else {}
    research_runs = [r for r in runs() if r.get("purpose") == "research"]
    text = ["# Measured thesis evidence", "", f"Generated {now()}. This document records observed results and incomplete evidence; it is not a finished thesis.", "", "## Research questions", "", "1. Does frozen WavLM representation learning improve four-class emotion recognition on unseen actors and another English corpus?", "2. How do segmentation and causal speaker context change accuracy, coverage, stability and delay on continuous speech?", "3. How does the English-trained system behave on Hindi and Gujarati pilot recordings?", "", "## Dataset audit", "", "CREMA-D was split by actor (64/13/14), with seed 42. RAVDESS was never used for training, threshold setting or architecture selection. Silent clips and duplicate recordings were logged and excluded. The machine-readable inventory, exclusions and class counts are in artifacts/datasets/.", "", f"Manifest: `{selection.get('manifest_id','pending')}`. Split: `{selection.get('split_id','pending')}`.", "", "## Training and selection", "", "Both heads use Linear → ReLU → Dropout(0.3) → Linear with 128 hidden units, weighted cross entropy, AdamW (0.001, weight decay 0.0001), batch 32, maximum 50 epochs and patience 8. Normalisation and class weights use training data only. WavLM is frozen and pretrained; only its emotion head was trained here.", "", "| Model | Seed | Best epoch | Validation macro F1 | Training seconds |", "|---|---:|---:|---:|---:|"]
    for r in research_runs:
        text.append(f"| {r['kind']} | {r['seed']} | {r.get('best_epoch','')} | {r.get('best_validation_macro_f1',0):.4f} | {r.get('elapsed_seconds',0):.2f} |")
    if audit.get('counts'):
        distribution=['## Audited class and actor counts','','| Partition | Neutral | Happy | Sad | Angry | Total | Actors |','|---|---:|---:|---:|---:|---:|---:|']
        for split in ('train','validation','test','external_test'):
            counts=[next(r['clips'] for r in audit['counts'] if r['split']==split and r['label']==label) for label in LABELS]
            actors=audit['actors'].get(split,24)
            distribution.append(f"| {split} | {' | '.join(map(str,counts))} | {sum(counts)} | {actors} |")
        distribution+=['',f"All benchmark audio is English. {audit['selected_valid_clips']} recordings were retained from {audit['audited_clips']} selected audio files. The broader exclusion log also inventories classes outside the four-class taxonomy. Hindi/Gujarati recordings are separate pilot evaluation material and have not trained these heads.",'']
        index=text.index('## Training and selection');text[index:index]=distribution
    text += ["", f"Frozen selection: **{selection.get('selected_kind','pending')}**, deployment run `{selection.get('deployment_run_id','pending')}`. Architecture selection used mean validation macro F1 over seeds 42, 43 and 44. Test results were subsequently opened and were not used to revise that choice.", "", "## Held-out English results", "", "Mean ± sample standard deviation across the three training seeds. These are utterance-level four-class argmax scores, without abstention.", "", "| Model | Corpus | Macro F1 | UAR | Accuracy |", "|---|---|---:|---:|---:|"]
    for r in evaluation.get("aggregate", []):
        values = [f"{r[m+'_mean']:.4f} ± {r[m+'_std']:.4f}" for m in ("macro_f1","uar","accuracy")]
        text.append(f"| {r['kind']} | {'CREMA-D test' if r['split']=='test' else 'RAVDESS external'} | {' | '.join(values)} |")
    text += ["", "WavLM improved the unseen-actor CREMA-D result but transferred poorly to RAVDESS. The validation winner therefore cannot be described as universally superior. The external corpus result is retained as domain-shift evidence. Per-class support, precision, recall, F1, confusion matrices, recording-linked predictions and actor-cluster bootstrap intervals are saved with each evaluation.", "", "## Continuous and multilingual evidence", "", "Pilot collection and independent annotation are still required wherever the registry has unfilled slots. No Hindi/Gujarati training, conversational ablation benefit, annotation agreement, DER, WER or long-session success is claimed without measured evidence. Unknown and insufficient evidence are separate from the neutral class.", "", "## Figure and table locations", "", "- `artifacts/datasets/`: audit, exclusions, inventory, class distribution (SVG and PNG).", "- `artifacts/runs/<run_id>/`: loss, accuracy and macro F1 curves; validation confusion matrices; history and predictions (CSV); best.pt and last.pt.", "- `artifacts/evaluations/`: sealed corpus results, actor uncertainty, test confusion matrices and predictions.", "- `artifacts/pilot/`: continuous-session metrics and independent windowing/context comparisons when valid annotations are provided.", "- `artifacts/verification/`: software checks, measured pipeline timing and actual endurance evidence when available.", "", "## Limitations", "", "Acted versus conversational speech; corpus and language shift; perceived vocal emotion ambiguity; no encoder fine tuning; small pilot sample; anonymous diarization can split or merge voices; ASR errors affect transcript-derived rates; overlap and short windows reduce emotion coverage. Scores are uncalibrated. Head-only cached-feature timings exclude audio decoding and WavLM extraction and must not be reported as full-system latency.", "", "## Checkpoint findings", ""]
    extra=[]
    pilot_results=[read_json(p) for p in sorted(location('artifacts/pilot').glob('*/evaluation.json'))]
    if pilot_results:
        extra += ['## Measured pilot sessions','','| Language | Partition | DER | WER | CER | Emotion rater agreement |','|---|---|---:|---:|---:|---:|']
        fmt=lambda v:'unavailable' if v is None else f'{v:.4f}'
        for p in pilot_results:
            extra.append(f"| {p['pilot_slot']['language']} | {p['pilot_slot']['partition']} | {fmt(p['der']['der'])} | {fmt(p['transcription']['wer'])} | {fmt(p['transcription']['cer'])} | {fmt(p['agreement']['emotion_agreement'])} |")
        extra += ['','Continuous ablations, agreement scope and reference coverage are saved in each pilot evaluation. Empty or uncertain evidence is reported as unavailable; it does not receive an invented score.','']
    endurance=read_json(location('artifacts/verification/endurance.json'))
    if endurance and endurance.get('passed'):
        extra += ['## Measured technical endurance','',f"A {endurance['audio_seconds']/60:.0f}-minute audio stream was captured over {endurance['capture_wall_seconds']:.2f} seconds of real elapsed time, with {endurance['updates'].get('ack',0)} acknowledged packets. JSON and CSV exports reconciled with the saved analysis.",'',
                  f"Packet acknowledgement median: {endurance['ack_seconds']['median']*1000:.2f} ms; 95th percentile: {endurance['ack_seconds']['p95']*1000:.2f} ms; maximum: {endurance['ack_seconds']['max']*1000:.2f} ms. These describe transport acknowledgement, not final transcript or diarization delay.",'',
                  f"The final pass took {endurance['timing']['total_seconds']:.2f} seconds (real-time factor {endurance['timing']['real_time_factor']:.4f}). All five analysis stages completed. The waveform was one validation utterance repeated with silence solely for technical load; it supplies no natural-conversation, contextual emotion or multilingual accuracy evidence.",'']
    reproduction=read_json(location('artifacts/verification/reproduced_training.json'))
    if reproduction and reproduction.get('passed'):
        extra += ['## Reproducibility evidence','','All six heads were independently retrained from their frozen feature caches in an isolated root. Best model weights, normalisation and complete metric histories matched the saved research runs exactly. Source-file checksums and representative feature recomputations are recorded separately in artifacts/verification/features.json.','']
    text[text.index('## Figure and table locations'):text.index('## Figure and table locations')]=extra
    for cp in state()["checkpoints"]:
        text += [f"### {cp['id']} {cp['title']} — {cp['status']}", ""]
        for sub in cp["sub_checkpoints"]:
            text.append(f"- {sub['id']} **{sub['status']}**: {sub['finding'] or 'Not yet verified.'}")
        text.append("")
    text += ["## Primary sources", "", "- CREMA-D: https://github.com/CheyneyComputerScience/CREMA-D", "- RAVDESS: https://zenodo.org/records/1188976", "- WavLM: https://huggingface.co/microsoft/wavlm-base-plus", "- Silero VAD: https://github.com/snakers4/silero-vad", "- Native diarization: https://github.com/NVIDIA/NeMo-Speech.cpp", "- Whisper inference: https://github.com/SYSTRAN/faster-whisper", "", "Retain source licences and cite the corresponding dataset/model publications in the final thesis."]
    output = location("artifacts/thesis"); output.mkdir(parents=True, exist_ok=True)
    (output/"Measured_Results.md").write_text("\n".join(text), encoding="utf-8")
    write_json(output/"evidence_index.json", {"created_at":now(), "selection":selection, "evaluation":latest, "runs":[r['run_id'] for r in research_runs], "checkpoints":state(), "dataset_audit":audit,
               'working_report':{'word':'artifacts/thesis/MTech_Thesis_Report.docx','markdown':'artifacts/thesis/MTech_Thesis_Report.md','chapter_map':'artifacts/thesis/chapter_evidence.json','versions':'artifacts/thesis/versions/'},
               'pilot_slots_evaluated':[p['pilot_slot']['session_id'] for p in pilot_results], 'technical_endurance':endurance,'head_reproduction':reproduction})
    return output/"Measured_Results.md"
