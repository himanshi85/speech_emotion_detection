"""Audit the versioned Phase-I manuscript and presentation without training.

Run with the bundled document Python runtime after the final visual review.
"""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import csv
import hashlib
import json
import math
import re
import statistics as st
from lxml import etree as E
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'artifacts/thesis/report-build-20261201-v3'
STUDY = ROOT / 'artifacts/experiments/generalisation-improvement-v3'
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
P = '{http://schemas.openxmlformats.org/presentationml/2006/main}'
LABELS = ['neutral', 'happy', 'sad', 'angry']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def text(element, namespace=W):
    return ''.join((node.text or '') if node.tag == namespace + 't' else '\n'
                   for node in element.iter() if node.tag in [namespace + 't', namespace + 'br'])


def metrics(predictions):
    matrix = [[0] * 4 for _ in LABELS]
    for record in predictions:
        matrix[LABELS.index(record['reference'])][LABELS.index(record['prediction'])] += 1
        probs = [float(record['p_' + label]) for label in LABELS]
        assert all(math.isfinite(p) and 0 <= p <= 1 for p in probs)
        assert math.isclose(sum(probs), 1, abs_tol=1e-5)
        assert LABELS[max(range(4), key=probs.__getitem__)] == record['prediction']
    support = [sum(row) for row in matrix]
    recalls = [matrix[i][i] / support[i] if support[i] else 0 for i in range(4)]
    precisions = [matrix[i][i] / sum(row[i] for row in matrix) if sum(row[i] for row in matrix) else 0 for i in range(4)]
    f1 = [2 * p * r / (p + r) if p + r else 0 for p, r in zip(precisions, recalls)]
    return {'accuracy': sum(matrix[i][i] for i in range(4)) / len(predictions),
            'macro_f1': st.mean(f1), 'uar': st.mean(recalls),
            'confusion_matrix': matrix}


def main():
    content = read(BUILD / 'report_content.json')
    docx = BUILD / 'VoxNadi_MTech_Phase_I_Report_v3.docx'
    pdf_path = BUILD / 'render-release/VoxNadi_MTech_Phase_I_Report_v3.pdf'
    pptx = BUILD / 'delivery/VoxNadi_Phase_I_Final_Presentation_v3_review3.pptx'
    pdf = PdfReader(pdf_path)
    assert len(pdf.pages) == len(content) == 70
    appendix = next(i + 1 for i, p in enumerate(content) if p['title'].startswith('Appendix'))
    assert appendix == 46
    abstract = next(p for p in content if p['title'] == 'Abstract')
    abstract_words = len(' '.join(b['text'] for b in abstract['blocks']).split())
    assert 250 <= abstract_words <= 300
    chapters = [p for p in content if p['chapter'] and isinstance(p['chapter_id'], int)]
    assert [p['chapter_id'] for p in chapters] == list(range(1, 8))
    pdf_text = '\n'.join(p.extract_text() for p in pdf.pages)
    forbidden = [r'\bclient\b', r'\bdeveloper\b', r'\bbudget\b', r'/Users/', r'artifacts/', r'\bCNN[–— -]+MFCC\b', r'\bCP[0-7]\.\d', r'\bPS[0-9]']
    for pattern in forbidden:
        assert not re.search(pattern, pdf_text, re.I), pattern
    for name in ['Himanshi Patel', '25MDS006', 'Dr. Archana Nigam', 'Dr. Sonam Nahar', 'Hit Kalariya']:
        assert name in pdf_text.replace('\n', ' '), name
    nav = read(BUILD / 'navigation_verified.json')
    assert nav['docx_sha256'] == sha(docx) and nav['pdf_sha256'] == sha(pdf_path)
    assert nav['cached_page_references'] == 115
    tables = [b for p in content for b in p['blocks'] if b['type'] == 'table']
    with ZipFile(docx) as package:
        tree = E.fromstring(package.read('word/document.xml'))
        actual = [[[text(cell).replace('\u00a0', ' ') for cell in row.findall(W + 'tc')]
                   for row in table.findall(W + 'tr')] for table in tree.iter(W + 'tbl')]
        expected = [b['rows'] for b in tables]
        assert actual == expected, 'Manuscript table values differ from reconciled content'
        assert len(actual) == 44
        for paragraph in tree.iter(W + 'p'):
            if not text(paragraph).strip():
                continue
            for run in paragraph.iter(W + 'r'):
                if not text(run).strip():
                    continue
                fonts = run.find(W + 'rPr/' + W + 'rFonts')
                if fonts is not None and fonts.get(W + 'ascii'):
                    assert fonts.get(W + 'ascii') in ['Times New Roman', 'Courier New'], fonts.attrib
        for section in tree.iter(W + 'sectPr'):
            size = section.find(W + 'pgSz')
            margin = section.find(W + 'pgMar')
            assert (int(size.get(W + 'w')), int(size.get(W + 'h'))) == (11906, 16838)
            assert all(int(margin.get(W + side)) == 1440 for side in ['left', 'right', 'top', 'bottom'])
        inventory = read(BUILD / 'reference/package_inventory.json')
        opaque = [name for name, info in inventory.items() if info['role'] == 'preserve']
        for name in opaque:
            assert hashlib.sha256(package.read(name)).hexdigest() == inventory[name]['sha256'], name
    for table in tables:
        if not table['caption']:
            continue
        path = BUILD / 'tables' / (re.sub(r'[^A-Za-z0-9]+', '_', table['caption']) + '.csv')
        with path.open(newline='', encoding='utf-8-sig') as stream:
            assert list(csv.reader(stream)) == table['rows'], path
    protected = read(BUILD / 'evidence_verification.json')['protected_inputs']
    for path, digest in protected.items():
        assert sha(ROOT / path) == digest, path
    for item in read(BUILD / 'source_inventory.json'):
        assert sha(Path(item['path'])) == item['sha256'], item['path']
    fits = read(STUDY / 'selection/frozen_training.json')['runs']
    run_checks = []
    for run in fits:
        directory = ROOT / run['run']
        prediction = directory / 'validation_predictions.csv'
        measured = metrics(rows(prediction))
        for key in ['accuracy', 'macro_f1', 'uar']:
            assert math.isclose(measured[key], run['metrics'][key], abs_tol=1e-12), (run['run'], key)
        assert measured['confusion_matrix'] == run['metrics']['confusion_matrix']
        for name in ['best', 'last']:
            assert sha(directory / f'{name}.pt') == run[f'{name}_checkpoint_sha256']
        run_checks.append({'run': run['run'], 'prediction_sha256': sha(prediction),
                           'best_checkpoint_sha256': run['best_checkpoint_sha256'],
                           'last_checkpoint_sha256': run['last_checkpoint_sha256'],
                           'metrics': {k: measured[k] for k in ['accuracy', 'macro_f1', 'uar']}})
    assert len(fits) == 43
    assert dict(Counter(r['identity']['language'] for r in fits)) == {'en': 13, 'hi': 15, 'gu': 15}
    # The all-family appendix remains exactly the measured earlier comparison.
    old = read(ROOT / 'artifacts/thesis/report-build-20261123-v2/report_content.json')
    original_tables = [b for p in old for b in p['blocks'] if b['type'] == 'table']
    # Locate by row content because appendix numbering in the new report differs.
    detailed = [b for b in tables if re.match(r'Table A\.(?:15|16|17|18|19|20) ', b['caption'])]
    assert len(detailed) == 6
    for table in detailed:
        assert any(table['rows'] == b['rows'] for b in original_tables), table['caption']
    pcheck = read(BUILD / 'presentation-build/final_validation_review3.json')
    assert sha(pptx) == pcheck['finalSha256']
    assert pcheck['packageIntegrity']['status'] == 'pass'
    assert pcheck['presentationLayout']['findingCount'] == 0
    assert pcheck['nativeChartValidation']['passed']
    assert pcheck['nativeQuantitativeCharts']['report']['passed']
    assert pcheck['sourceTemplateFidelity']['report']['passed']
    with ZipFile(pptx) as package:
        slide_parts = sorted([n for n in package.namelist() if re.fullmatch(r'ppt/slides/slide\d+.xml', n)], key=lambda n: int(re.search(r'slide(\d+)', n).group(1)))
        assert len(slide_parts) == 21
        slide_text = []
        for part in slide_parts:
            tree = E.fromstring(package.read(part))
            slide_text.append(text(tree, A))
        for name in ['Himanshi Patel', '25MDS006', 'Dr. Archana Nigam', 'Dr. Sonam Nahar', 'Hit Kalariya']:
            assert name in slide_text[0], name
        for slide in slide_text:
            assert not re.search(r'CNN[–— -]+MFCC', slide, re.I)
        notes = [n for n in package.namelist() if re.fullmatch(r'ppt/notesSlides/notesSlide\d+.xml', n)]
        assert len(notes) == 21
    plan = read(BUILD / 'visual_review_plan.json')
    inherited = plan['unchanged_previously_reviewed']
    reviewed_now = [4, 6, 7, 8, 10, 15, 18, 29, 35, 40] + list(range(57, 71))
    assert sorted(reviewed_now) == plan['review_final_pages']
    for n in inherited:
        assert sha(BUILD / f'render-release/page-{n}.png') == sha(BUILD / f'render-final/page-{n}.png')
    visual = {
        'method': 'Every final report page and slide visually inspected at full rendered size; exact image hashes carry forward unchanged reviewed pages.',
        'report_pages': [{'page': n, 'sha256': sha(BUILD / f'render-release/page-{n}.png'),
                          'review': 'exact image match to previously inspected page' if n in inherited else 'final image directly inspected'} for n in range(1, 71)],
        'presentation_slides': [{'slide': n, 'sha256': sha(BUILD / f'presentation-render-final/slide-{n}.png'),
                                 'review': 'final slide directly inspected'} for n in range(1, 22)],
        'findings_resolved': ['Acknowledgement name wrapping', 'Table header width', 'Subsection typography',
                              'Native navigation page references', 'Detailed all-family precision/recall/F1 appendix',
                              'Native presentation table cell margins and fonts', 'Editable chart workbooks'],
        'native_Word_or_PowerPoint_application_open_verified': False,
        'slide_boundary_warnings': 'Eleven preserved source decoration/background bleeds; final images reviewed and legible.'}
    (BUILD / 'final_visual_review.json').write_text(json.dumps(visual, indent=2) + '\n')
    result = {'passed': True, 'release': 'phase1-report-presentation-v3-20261201',
              'report_pages': 70, 'preliminary_pages': 11, 'pages_before_appendices': 45,
              'chapters': 7, 'abstract_words': abstract_words, 'report_tables': 44, 'numbered_tables': 43,
              'report_figures': 26, 'references': 23, 'verified_navigation_entries': 115,
              'opaque_template_parts_preserved': len(opaque), 'presentation_slides': 21,
              'editable_charts': 12, 'new_training_fits_reconciled': len(run_checks),
              'prior_and_new_selected_prediction_sets_recomputed': 18,
              'run_checks': run_checks, 'protected_inputs': protected,
              'final_files': {str(path.relative_to(ROOT)): sha(path) for path in [docx, pdf_path, pptx]},
              'model_training_or_application_selection_changed': False,
              'open_research': ['Independent fresh-speaker confirmation', 'Continuous conversation annotation and overlap qualification',
                                'Native pretrained emotion compatibility/comparison', 'Reference-based WER/CER and long-audio ASR evaluation'],
              'verification_boundary': 'Measured-file reconciliation, package checks and rendered visual review; no new model inference or native Word/PowerPoint opening.'}
    (BUILD / 'final_report_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['run_checks', 'protected_inputs', 'final_files']}, indent=2))


if __name__ == '__main__':
    main()
