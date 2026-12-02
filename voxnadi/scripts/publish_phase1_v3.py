"""Publish the reviewed manuscript and deck, preserving previous reports."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import shutil
from verify_phase1_v3_release import ROOT, BUILD, STUDY, sha, read


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def copy_verified(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        assert sha(source) == sha(target), f'Refusing to replace a different version: {target}'
    else:
        shutil.copy2(source, target)
    assert sha(source) == sha(target)


def rel(path):
    return str(path.relative_to(ROOT))


def main():
    verification = read(BUILD / 'final_report_verification.json')
    assert verification['passed']
    for name, digest in verification['final_files'].items():
        assert sha(ROOT / name) == digest, name
    now = datetime.now(timezone.utc).isoformat()
    release = ROOT / 'artifacts/thesis/v3'
    archive = ROOT / 'artifacts/thesis/versions/20261201_before_v3'
    transition_path = BUILD / 'canonical_report_transition.json'
    canonical = ROOT / 'artifacts/thesis'
    previous_manifest = ROOT / 'artifacts/thesis/v2/Output_manifest.json'
    if not transition_path.exists():
        prior_manifest = read(previous_manifest)
        copy_verified(previous_manifest, archive / 'V2_Output_manifest_before_v3.json')
        transitions = []
        for extension in ['docx', 'pdf', 'md']:
            source = canonical / f'MTech_Thesis_Report.{extension}'
            expected = prior_manifest['outputs'][str(source)]
            assert sha(source) == expected
            destination = archive / source.name
            copy_verified(source, destination)
            transitions.append({'canonical_path': rel(source), 'preserved_path': rel(destination), 'prior_sha256': expected})
        # Historical output receipts continue to resolve the original bytes.
        revised = deepcopy(prior_manifest)
        for item in transitions:
            old_path = str(ROOT / item['canonical_path'])
            revised['outputs'][str(ROOT / item['preserved_path'])] = revised['outputs'].pop(old_path)
        revised['canonical_paths_archived_on'] = now
        revised['original_manifest'] = rel(archive / 'V2_Output_manifest_before_v3.json')
        write(previous_manifest, revised)
        write(transition_path, {'authorisation': 'Requested final updated report, 1 December 2026; previous canonical report archived before replacement.',
                                'created_at': now, 'transitions': transitions,
                                'frozen_experiment_manifest_modified': False,
                                'protected_report_hash_resolution': 'Resolve historical protected canonical report hashes through preserved_path; original frozen experiment manifests remain unchanged.'})
    transition = read(transition_path)
    for item in transition['transitions']:
        assert sha(ROOT / item['preserved_path']) == item['prior_sha256']
    outputs = {}
    mapping = {
        BUILD / 'VoxNadi_MTech_Phase_I_Report_v3.docx': release / 'VoxNadi_MTech_Phase_I_Report_v3.docx',
        BUILD / 'render-release/VoxNadi_MTech_Phase_I_Report_v3.pdf': release / 'VoxNadi_MTech_Phase_I_Report_v3.pdf',
        BUILD / 'VoxNadi_MTech_Phase_I_Report_v3.md': release / 'VoxNadi_MTech_Phase_I_Report_v3.md',
        BUILD / 'delivery/VoxNadi_Phase_I_Final_Presentation_v3_review3.pptx': release / 'VoxNadi_Phase_I_Final_Presentation_v3.pptx',
    }
    for source, target in mapping.items():
        copy_verified(source, target)
        outputs[str(target)] = sha(target)
    for extension in ['docx', 'pdf', 'md']:
        source = release / f'VoxNadi_MTech_Phase_I_Report_v3.{extension}'
        target = canonical / f'MTech_Thesis_Report.{extension}'
        shutil.copy2(source, target)
        assert sha(source) == sha(target)
        outputs[str(target)] = sha(target)
    for folder in ['figures', 'tables', 'diagrams']:
        for source in sorted((BUILD / folder).iterdir()):
            if source.is_file() and source.suffix in ['.png', '.svg', '.csv', '.drawio']:
                copy_verified(source, release / folder / source.name)
    package_path = release / 'VoxNadi_Phase_I_v3_Package.zip'
    if not package_path.exists():
        with ZipFile(package_path, 'w', ZIP_DEFLATED) as package:
            for path in sorted(release.rglob('*')):
                if path.is_file() and path.suffix in ['.docx', '.pdf', '.pptx', '.png', '.svg', '.csv', '.drawio']:
                    package.write(path, path.relative_to(release))
    with ZipFile(package_path) as package:
        assert package.testzip() is None
    outputs[str(package_path)] = sha(package_path)
    for item in transition['transitions']:
        item['current_sha256'] = sha(ROOT / item['canonical_path'])
    write(transition_path, transition)
    protected = read(STUDY / 'manifest.json')['protected_artifacts']
    for path, digest in protected.items():
        historical = next((x for x in transition['transitions'] if x['canonical_path'] == path), None)
        assert sha(ROOT / (historical['preserved_path'] if historical else path)) == digest
    manifest = {
        'created_at': now, 'release_id': 'phase1-report-presentation-v3-20261201',
        'review_state': 'numerically_reconciled_and_all_rendered_pages_and_slides_reviewed',
        'report_pages': 70, 'pages_before_appendices': 45, 'presentation_slides': 21,
        'figures': 26, 'numbered_tables': 43, 'references': 23,
        'original_reported_training_fits': 63, 'original_reported_source_evaluations': 147,
        'new_exploratory_training_fits': 43,
        'dataset_records': {'English': 10964, 'Hindi': 10736, 'Gujarati': 10742},
        'report_verification': rel(BUILD / 'final_report_verification.json'),
        'visual_verification': rel(BUILD / 'final_visual_review.json'),
        'presentation_verification': rel(BUILD / 'presentation-build/final_validation_review3.json'),
        'source_inventory': rel(BUILD / 'source_inventory.json'),
        'preserved_previous_report': rel(archive), 'canonical_report_transition': rel(transition_path),
        'outputs': outputs,
        'unprovided_fields_left_blank': ['Signatures', 'Signing dates', 'Formal academic ranks/designations', 'Head of Department name'],
        'scope': 'Seven-family original test study plus separate 43-fit development-validation study; no new dataset, independent test claim, model retraining or application promotion.',
        'next_action': 'PS2 / CP4.2 continuous speaker/overlap verification and independent fresh-speaker confirmation; complete native emotion comparisons and checked ASR references before stronger claims.'}
    write(release / 'Output_manifest.json', manifest)
    cp = read(ROOT / 'artifacts/checkpoints.json')
    sub = [
        {'id': 'R8.T1', 'finding': 'Audited all three supplied references, retained the seven-chapter institutional format and original presentation flow, and filled only source-supported personal/supervisor details.',
         'evidence': [rel(BUILD / 'source_inventory.json'), rel(BUILD / 'artifact.md')], 'next_action': 'Reconcile original test evidence and new development comparisons.'},
        {'id': 'R8.T2', 'finding': 'Recomputed all 43 new validation prediction metrics and verified both saved checkpoint hashes for every fit. Added three-seed comparisons, emotion-wise P/R/F1/support, confusion matrices, raw curves, ablations and measured ASR feasibility. Earlier test metrics remain separate.',
         'evidence': [rel(BUILD / 'final_report_verification.json'), rel(BUILD / 'verified_validation.json')], 'next_action': 'Complete document/deck layout and visual verification.'},
        {'id': 'R8.T3', 'finding': 'Completed the 70-page manuscript, 45 pages before appendices, and 21-slide source-flow presentation. All rendered pages/slides reviewed; 44 tables and 115 Word navigation references reconcile. Twelve presentation charts retain editable source workbooks. Architecture is retained as editable draw.io.',
         'evidence': [rel(BUILD / 'final_visual_review.json'), rel(BUILD / 'navigation_verified.json'), rel(BUILD / 'presentation-build/final_validation_review3.json'), rel(BUILD / 'diagrams/conversation_pipeline.drawio')], 'next_action': 'Archive the prior canonical version and release the reviewed files.'},
        {'id': 'R8.T4', 'finding': 'Preserved the previous canonical DOCX/PDF/content and original output receipt before publishing v3. Original model selections, weights, assignments and frozen experiment manifests are unchanged. Recorded the explicit old-to-new canonical report transition.',
         'evidence': [rel(release / 'Output_manifest.json'), rel(transition_path), rel(archive / 'V2_Output_manifest_before_v3.json')], 'next_action': manifest['next_action']},
    ]
    cp['research_extensions']['phase1-report-presentation-v3'] = {'title': 'Updated institutional Phase-I thesis and completed source-flow presentation',
                                                               'status': 'completed', 'updated_at': now,
                                                               'sub_checkpoints': [{**x, 'status': 'completed', 'updated_at': now} for x in sub]}
    cp['updated_at'] = now
    write(ROOT / 'artifacts/checkpoints.json', cp)
    evidence_path = canonical / 'chapter_evidence.json'
    evidence = read(evidence_path)
    historical = evidence.setdefault('historical_report_releases', [])
    if not any(x.get('release_id') == 'thesis-seven-family-v2' for x in historical):
        historical.append({'release_id': 'thesis-seven-family-v2', 'final_thesis_report': deepcopy(evidence['final_thesis_report']),
                           'chapters': deepcopy(evidence['chapters']), 'current_study': deepcopy(evidence['current_study'])})
    evidence['report'] = rel(canonical / 'MTech_Thesis_Report.docx')
    evidence['final_thesis_report'] = {'word': rel(release / 'VoxNadi_MTech_Phase_I_Report_v3.docx'),
                                      'pdf': rel(release / 'VoxNadi_MTech_Phase_I_Report_v3.pdf'),
                                      'presentation': rel(release / 'VoxNadi_Phase_I_Final_Presentation_v3.pptx'),
                                      'verification': rel(BUILD / 'final_report_verification.json'),
                                      'package': rel(package_path), 'format': read(BUILD / 'source_inventory.json')[1]['path'], 'pages': 70}
    additions = {
        '1 Introduction': ['report_content.json'],
        '2 Literature Review': ['source_inventory.json', 'VoxNadi_MTech_Phase_I_Report_v3.md'],
        '3 Methodology': ['report_content.json', 'diagrams/conversation_pipeline.drawio', 'presentation_data.json'],
        '4 Implementation': ['figures/ui_audio_input.png', 'report_content.json'],
        '5 Results and Analysis': ['verified_validation.json', 'validation_roc.json', 'presentation_data.json', 'final_report_verification.json'],
        '6 Conclusion': ['report_content.json', 'final_report_verification.json'],
        '7 Future Scope and Plan for Project Phase II': ['report_content.json'],
    }
    for chapter in evidence['chapters']:
        extra = [rel(BUILD / name) for name in additions[chapter['chapter']]]
        if chapter['chapter'].startswith(('3 ', '5 ')):
            extra += [rel(STUDY / 'selection/frozen_training.json'), rel(STUDY / 'ensemble_summary.csv')]
        chapter['evidence'] = list(dict.fromkeys(chapter['evidence'] + extra))
        chapter['state'] = 'Phase-I v3 reviewed against preserved tests and separate exploratory validation; Phase-II work remains unmeasured' if chapter['chapter'].startswith('7 ') else 'Phase-I v3 reconciled with saved measurements and visually reviewed'
    evidence['current_study']['report_release'] = 'phase1-report-presentation-v3-20261201'
    evidence['current_study']['chapter_evidence'] = {x['chapter']: x['evidence'] for x in evidence['chapters']}
    supplement = evidence['supplementary_studies']['generalisation-improvement-v3']
    supplement['status'] = 'core_43_fits_and_validation_complete_remaining_confirmation_and_external_evaluation_open'
    supplement['evidence'] = list(dict.fromkeys(supplement['evidence'] + [rel(STUDY / 'selection/frozen_training.json'), rel(release / 'Output_manifest.json')]))
    supplement['note'] = 'New development findings are included in the v3 report. The earlier report is archived; original test results and deployed model remain preserved. Native emotion comparison, independent confirmation and continuous qualification remain open.'
    evidence['updated_at'] = evidence['supporting_material_updated_at'] = now
    write(evidence_path, evidence)
    progress = ROOT / 'docs/Project_Progress.md'
    heading = '### 1 December 2026 — Phase-I v3 thesis and presentation release'
    if heading not in progress.read_text():
        with progress.open('a') as stream:
            stream.write(f'\n\n{heading}\n\nCompleted R8.T1–R8.T4: applied the supplied institutional format, source-supported names and presentation flow. Published the 70-page Word/PDF thesis (45 pages before appendices), 21-slide editable deck and supporting figures/tables/draw.io package. The report contains 26 figures, 43 numbered tables, 23 references and 115 verified navigation entries. All final rendered pages and slides were visually reviewed.\n\nRecomputed the 43 new fit metrics from validation predictions and verified all best/last weight hashes. Hindi validation Macro F1 improves from 0.6431 to 0.7696 and Gujarati from 0.5315 to 0.6676 over three seeds on identical cohorts. English retains the stronger preserved candidate. Original test metrics, class/support caveats, raw curves, failed recipes and recall trade-offs remain explicit; no new held-out result or live-model promotion is claimed. SraVaani/Whisper timing is short-clip feasibility only, with WER/CER unmeasured.\n\n[Release](../{rel(release / "Output_manifest.json")}) · [Numerical verification](../{rel(BUILD / "final_report_verification.json")}) · [Visual review](../{rel(BUILD / "final_visual_review.json")}) · [Previous report archive](../{rel(archive)})\n\nNext: PS2 / CP4.2 continuity/overlap verification, independent speakers/annotations, native pretrained-emotion compatibility/comparison and checked ASR references. Existing natural-pilot and fresh-speaker gates remain open. Signatures, dates, unprovided formal ranks and HoD name require completion before formal submission.\n')
    print(json.dumps({'published': True, 'release': str(release), 'pages': 70, 'slides': 21,
                      'archive': str(archive), 'files': [str(p) for p in mapping.values()]}, indent=2))


if __name__ == '__main__':
    main()
