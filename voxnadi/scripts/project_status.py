"""Save an evidence-based checkpoint snapshot without altering research results."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]


def read(path, default=None):
    target = BASE / path
    return json.loads(target.read_text()) if target.is_file() else default


def snapshot():
    checkpoints = read('artifacts/checkpoints.json')['checkpoints']
    checks = read('artifacts/verification/checks.json', {})
    registry = read('data/pilot/registry.json', {'sessions': []})
    rows = []
    for slot in registry['sessions']:
        sid = slot.get('audio_session_id')
        recording = read(f'data/sessions/{sid}/session.json', {}) if sid else {}
        analysis = read(f'data/sessions/{sid}/result.json', {}) if sid else {}
        valid_audio = bool(sid and recording and not recording.get('deleted')
                           and recording.get('source') != 'verification'
                           and recording.get('language') == slot['language']
                           and (BASE / f'data/sessions/{sid}/input.wav').is_file())
        roles = {}
        for role in ('rater_1', 'rater_2', 'adjudicated'):
            label = read(f'data/sessions/{sid}/annotations/{role}.json', {}) if sid else {}
            roles[role] = bool(label and label.get('session_id') == sid
                               and label.get('annotator_id') == role
                               and label.get('complete') is True
                               and label.get('segments') and label.get('words'))
        evaluation = read(f"artifacts/pilot/{slot['session_id']}/evaluation.json")
        rows.append({'slot': slot['session_id'], 'language': slot['language'],
                     'partition': slot['partition'], 'target_minutes': slot['target_minutes'],
                     'recording_supplied': valid_audio,
                     'duration_seconds': recording.get('duration_seconds', 0) if valid_audio else 0,
                     'collection_duration_met': valid_audio and recording.get('duration_seconds', 0) >= 480,
                     'participants_assigned': len(set(slot.get('participant_ids', []))) == 2,
                     'analysis_saved': bool(valid_audio and analysis),
                     'annotation_files_complete': roles,
                     'evaluation_file_saved': bool(evaluation)})
    complete = sum(c['status'] == 'completed' for c in checkpoints)
    subs = [s for c in checkpoints for s in c['sub_checkpoints']]
    report = read('artifacts/thesis/report_build.json', {})
    report_path = BASE / 'artifacts/thesis/MTech_Thesis_Report.docx'
    report_matches = bool(report_path.is_file() and report.get('sha256') == hashlib.sha256(report_path.read_bytes()).hexdigest())
    return {'created_at': datetime.now(timezone.utc).isoformat(),
            'position': 'Implementation and English benchmark training complete; natural-conversation validation is next.',
            'main_checkpoints_complete': complete, 'main_checkpoints_total': len(checkpoints),
            'sub_checkpoints_complete': sum(s['status'] == 'completed' for s in subs),
            'sub_checkpoints_total': len(subs),
            'count_interpretation': 'Checkpoint counts are not an estimate of time or percentage of the project finished.',
            'checkpoints': [{'id': c['id'], 'title': c['title'], 'status': c['status'],
                             'complete_sub_checkpoints': sum(s['status'] == 'completed' for s in c['sub_checkpoints']),
                             'total_sub_checkpoints': len(c['sub_checkpoints']),
                             'open_work': [{'id': s['id'], 'finding': s['finding']} for s in c['sub_checkpoints'] if s['status'] != 'completed']}
                            for c in checkpoints],
            'pilot': rows,
            'verification': {'saved_checks_timestamp': checks.get('created_at'),
                             'automated_tests_passed': checks.get('automated_tests'),
                             'saved_checks_passed': checks.get('passed'),
                             'physical_microphone': checks.get('physical_microphone_device_check'),
                             'word_report_matches_reviewed_checksum': report_matches,
                             'word_report_render_review': report.get('render_review')},
            'next_actions': ([] if checks.get('physical_microphone_recording_path_passed') else [
                {'checkpoint': 'Device acceptance', 'action': 'Record and reopen a short real two-speaker microphone test.', 'requires': 'Speakers ready and explicit microphone start.'},
            ]) + [
                {'checkpoint': 'CP1.4', 'action': 'Collect and register an approximately ten-minute English development conversation.', 'requires': 'Two consenting speakers and anonymous IDs.'},
                {'checkpoint': 'CP4.2', 'action': 'Verify speaker continuity, overlap and timeline alignment on that development recording.', 'requires': 'The real development audio.'},
                {'checkpoint': 'CP1.4', 'action': 'Complete Hindi/Gujarati development recordings and separate held-out pairs for all three languages.', 'requires': 'Six complete conversations in total; people stay in one partition.'},
                {'checkpoint': 'CP6.2–CP6.4', 'action': 'Run the fixed conversation experiments and language-specific evaluation.', 'requires': 'Two independent fluent raters and a separate adjudicated reference per held-out recording.'},
                {'checkpoint': 'CP7.3–CP7.4', 'action': 'Add measured pilot results, finish the thesis and record the natural-conversation demonstration.', 'requires': 'Final pilot evidence and submission formatting requirements.'}],
            'evidence': ['artifacts/checkpoints.json', 'artifacts/verification/checks.json',
                         'artifacts/thesis/MTech_Thesis_Report.docx', 'artifacts/thesis/chapter_evidence.json',
                         'docs/Pilot_Recording_Pack.md', 'docs/Next_Checkpoints.md',
                         'artifacts/verification/microphone_acceptance.json']}


def save():
    data = snapshot()
    target = BASE / 'artifacts/project_status.json'
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    text = ['# Project status and route to completion', '', f"Snapshot: {data['created_at']}", '', data['position'], '',
            f"**{data['main_checkpoints_complete']} of {data['main_checkpoints_total']} main checkpoints and {data['sub_checkpoints_complete']} of {data['sub_checkpoints_total']} sub-checkpoints are complete.**", '',
            data['count_interpretation'], '', '| Checkpoint | State | Sub-checkpoints complete | Remaining work |', '|---|---|---:|---|']
    for c in data['checkpoints']:
        remaining = '; '.join(f"{s['id']}: {s['finding']}" for s in c['open_work']) or 'Complete'
        text.append(f"| {c['id']} {c['title']} | {c['status'].replace('_', ' ')} | {c['complete_sub_checkpoints']}/{c['total_sub_checkpoints']} | {remaining} |")
    text += ['', '## Next actions in order', '']
    for i, a in enumerate(data['next_actions'], 1):
        text += [f"{i}. **{a['checkpoint']}** — {a['action']} Needed: {a['requires']}"]
    text += ['', '## Recording readiness', '', '| Slot | Real audio | Target duration met | Participants | Complete reference files |', '|---|---|---|---|---|']
    for row in data['pilot']:
        yes = lambda value: 'Yes' if value else 'Pending'
        text.append(f"| {row['slot']} | {yes(row['recording_supplied'])} | {yes(row['collection_duration_met'])} | {yes(row['participants_assigned'])} | {sum(row['annotation_files_complete'].values())}/3 |")
    text += ['', 'Reference-file presence is a readiness indicator; the evaluator must validate their contents before producing final metrics.', '',
             '## Saved verification and thesis evidence', '',
             f"The saved verification package records {data['verification']['automated_tests_passed']} passing automated tests. Its timestamp is {data['verification']['saved_checks_timestamp']}.", '',
             f"The Word report matches its saved reviewed checksum: {data['verification']['word_report_matches_reviewed_checksum']}. Render review: {data['verification']['word_report_render_review']}.", '',
             'Training runs, corpus results and the 30-minute technical stream remain preserved. The technical stream does not replace a natural pilot conversation. No new model score or human annotation is created by this status snapshot.', '',
             'The next recording instructions are in [Pilot recording pack](Pilot_Recording_Pack.md). The editable report and dated versions are in `artifacts/thesis/`. These are local saved copies; an external backup has not been configured.', '',
             'Refresh this snapshot with `.venv311/bin/python scripts/project_status.py` after completing a checkpoint.', '']
    (BASE / 'docs/Project_Status.md').write_text('\n'.join(text))
    print(json.dumps({k: data[k] for k in ('main_checkpoints_complete', 'main_checkpoints_total', 'sub_checkpoints_complete', 'sub_checkpoints_total')}, indent=2))


if __name__ == '__main__':
    save()
