"""Build a reviewable thesis revision from the completed available-data study."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


PROJECT = Path(__file__).resolve().parents[1]
THESIS = PROJECT / "artifacts/thesis"
WORK = PROJECT / "artifacts/experiments/available-ser-v1"
STAGED = THESIS / "handover/available-ser-review"
LANGUAGES = {"en": "English", "hi": "Hindi", "gu": "Gujarati"}
NAMES = {"mfcc": "MFCC", "cnn-mfcc": "CNN MFCC", "cnn-bilstm-attention": "CNN BiLSTM attention",
         "hubert": "HuBERT Base", "xls-r": "wav2vec 2.0 XLS-R", "wavlm": "WavLM Base Plus",
         "beats": "BEATs Iter3", "emotion2vec": "emotion2vec+ Base", "majority": "Training majority"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build():
    summary_path = WORK / "summary/summary.json"
    summary = read(summary_path)
    if not summary["complete"] or summary["completed_primary_runs"] != 72:
        raise SystemExit("Finish verifying all 72 exploratory runs before building the thesis update.")
    base = THESIS / "MTech_Thesis_Report.docx"
    source = THESIS / "MTech_Thesis_Report.md"
    doc = Document(base)
    md = [source.read_text(encoding="utf-8").rstrip(), ""]
    evidence = [summary_path, WORK / "summary/model_comparison.csv", WORK / "summary/dataset_distribution.csv"]
    figures = WORK / "summary"

    def page(title):
        headline = doc.add_heading(title, 1)
        headline.paragraph_format.page_break_before = True
        md.extend([f"## {title}", ""])

    def paragraph(text):
        doc.add_paragraph(text)
        md.extend([text, ""])

    def table(headers, rows):
        result = doc.add_table(rows=1, cols=len(headers))
        result.style = "Table Grid"
        result.alignment = WD_TABLE_ALIGNMENT.CENTER
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            border = OxmlElement(f"w:{side}")
            border.set(qn("w:val"), "single")
            border.set(qn("w:sz"), "4")
            border.set(qn("w:color"), "D9D9D9")
            borders.append(border)
        result._tbl.tblPr.append(borders)
        for row, values, header in [(result.rows[0], headers, True), *[
            (result.add_row(), values, False) for values in rows
        ]]:
            if header:
                row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            for index, (cell, value) in enumerate(zip(row.cells, values)):
                cell.text = str(value)
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if index == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_before = Pt(2)
                    p.paragraph_format.space_after = Pt(2)
                    for run in p.runs:
                        run.font.size = Pt(10)
                        run.bold = header
                properties = cell._tc.get_or_add_tcPr()
                if header:
                    fill = OxmlElement("w:shd")
                    fill.set(qn("w:fill"), "E6EFF8")
                    properties.append(fill)
        gap = doc.add_paragraph()
        gap.paragraph_format.space_after = Pt(2)
        gap.paragraph_format.line_spacing = Pt(4)
        md.extend(["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|",
                   *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""])

    def figure(path, caption, width=6.3):
        evidence.append(path)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Inches(width))
        doc.add_paragraph(caption, "Caption")
        md.extend([f"![{caption}]({path.relative_to(PROJECT).as_posix()})", ""])

    results = {(row["language"], row["split"], row["model"]): row for row in summary["comparisons"]}
    page("Three language emotion classification study")
    paragraph("VoxNadi compared eight vocal emotion model families on the available English, Hindi and Gujarati "
              "corpora using three training seeds per model and language. The 72 runs use the original speaker "
              "assignments. The test partitions have been used in earlier experiments. The results support "
              "exploratory comparisons on those partitions.")
    counts = Counter()
    for item in summary["datasets"]:
        counts[item["language"], item["split"]] += item["clips"]
    table(["Language", "Training", "Validation", "Historical test"],
          [[name, *(counts[name, split] for split in ("train", "validation", "test"))] for name in LANGUAGES.values()])
    figure(figures / "dataset_distribution.png", "Clip counts for the four expression classes by language and partition.")
    figure(figures / "speaker_distribution.png", "Distinct speakers per expression class and partition.")
    paragraph("The MFCC baseline compresses the acoustic sequence into temporal means and standard deviations. "
              "The CNN and attention BiLSTM use the MFCC sequence. HuBERT, XLS-R, WavLM, BEATs and emotion2vec+ "
              "provide frozen speech or audio representations for trained four-class heads. Standardisation "
              "and class weights use the training split. The earliest epoch with the highest validation macro F1 "
              "determines each checkpoint.")

    page("Representation design and related work")
    paragraph("HuBERT learns speech representations by predicting clustered acoustic units in masked regions. "
              "XLS-R scales wav2vec 2.0 to cross-lingual pretraining. WavLM pairs masked speech prediction and "
              "denoising to support a range of speech tasks. BEATs uses acoustic tokens for audio pretraining, "
              "while emotion2vec targets paralinguistic representations and emotion2vec+ Base adds emotion-focused "
              "adaptation. The study uses the pinned checkpoints as frozen feature extractors and trains a "
              "separate four-class head for each language.")
    for citation in (
        "Hsu et al. (2021). HuBERT. arXiv:2106.07447.",
        "Babu et al. (2021). XLS-R. arXiv:2111.09296.",
        "Chen et al. (2022). WavLM. arXiv:2110.13900.",
        "Chen et al. (2022). BEATs. arXiv:2212.09058.",
        "Ma et al. (2023). emotion2vec. arXiv:2312.15185.",
    ):
        paragraph(citation)
    paragraph("The pretrained models differ in their training data and objectives. Published pretraining "
              "descriptions vary in detail, especially around emotion-specific adaptation. The archived comparison "
              "reports their performance as released and the planned fresh-speaker evaluation will provide a "
              "stronger test of generalisation.")
    paragraph("The emotion2vec+ model card traces its seed model to EmoBox, which includes CREMA-D and RAVDESS. "
              "The published information leaves clip-level exposure for the Base checkpoint unresolved. Treat its "
              "English scores as exploratory and confirm on newly recorded speakers. Sources are the "
              "emotion2vec+ Base model card and the EmoBox dataset inventory.")

    page("Exploratory model results")
    cells = []
    for model, name in NAMES.items():
        row = [name]
        for language in LANGUAGES.values():
            metric = results[language, "test", model]
            score = f"{float(metric['macro_f1_mean']):.3f}"
            if metric["macro_f1_sd"]:
                score += f" ± {float(metric['macro_f1_sd']):.3f}"
            row.append(score)
        cells.append(row)
    table(["Model", *LANGUAGES.values()], cells)
    doc.add_paragraph("Macro F1 on the archived test splits. The three-seed runs are shown as mean ± sample SD.", "Caption")
    figure(figures / "model_comparison.png", "Mean test macro F1 by representation and language.")
    paragraph("Each reported confusion matrix reconciles with the saved clip predictions. The accompanying tables "
              "give accuracy, unweighted average recall, precision, recall and F1 by class, support and abstention "
              "coverage. The reporting bundle includes per-model and per-seed figures and source tables.")
    gu_model = results["Gujarati", "test", "emotion2vec"]
    gu_majority = results["Gujarati", "test", "majority"]
    paragraph(f"On the Gujarati archive, emotion2vec+ reached macro F1 {float(gu_model['macro_f1_mean']):.3f} "
              f"with {float(gu_model['accuracy_mean']):.1%} accuracy. The neutral majority rule reached "
              f"{float(gu_majority['accuracy_mean']):.1%} accuracy and macro F1 "
              f"{float(gu_majority['macro_f1_mean']):.3f}. Class imbalance makes macro F1 and individual recall "
              "essential for interpreting this test.")

    page("Validation selection and diagnostic examples")
    for lang, language in LANGUAGES.items():
        selected = read(WORK / "validation" / lang / "archive_seal.json")["runs"]
        model = max((kind for kind in NAMES if kind != "majority"),
                    key=lambda kind: sum(r["validation_macro_f1"] for r in selected if r["kind"] == kind) / 3)
        example = next(r for r in selected if r["kind"] == model and r["seed"] == 42)
        evidence.append(WORK / "validation" / lang / "archive_seal.json")
        paragraph(f"For {language}, {NAMES[model]} led mean validation macro F1. Its seed 42 run selected "
                  f"epoch {example['best_epoch']} with validation macro F1 {example['validation_macro_f1']:.3f}.")
        if lang == "en":
            figure(WORK / example["run"] / "learning_curves.png",
                   "English learning curves with the validation-selected epoch marked.")
        if lang == "gu":
            chart = WORK / "evaluation/gu/test" / example["condition"] / model / "42/confusion_normalised.png"
            figure(chart, "Gujarati row-normalised confusion matrix for the validation-selected family.", width=3.5)

    page("Language transfer and corpus generalisation")
    transfer = WORK / "transfer/transfer.json"
    if transfer.exists():
        evidence.append(transfer)
        conditions = {(r["target"], r["method"]): r["macro_f1_mean"] for r in read(transfer)["comparisons"]}
        table(["Historical test", "Local WavLM", "English only", "Pooled", "English adapted"], [
            [LANGUAGES[lang], *(f"{conditions[lang, method]:.3f}" for method in
                                (f"{lang}-only", "en-only", "pooled", "english-adapted"))]
            for lang in ("hi", "gu")])
        paragraph("Target-language WavLM training led the compared recipes on the archived Hindi and Gujarati "
                  "tests. The English-only model transferred weakly, with the pooled and adapted recipes also "
                  "trailing target-language training.")
        figure(WORK / "transfer/train_test_language.png",
               "Three-seed mean macro F1 by WavLM training language and historical test language.", width=4.25)
    ravdess = results["English", "external_test", "wavlm"]
    cremad = results["English", "test", "wavlm"]
    paragraph(f"WavLM's English mean macro F1 was {float(cremad['macro_f1_mean']):.3f} on CREMA-D and "
              f"{float(ravdess['macro_f1_mean']):.3f} on RAVDESS. This cross-corpus comparison records the "
              "effect of a change in speakers and recording conditions alongside corpus-specific label interpretation.")
    emo = results["English", "external_test", "emotion2vec"]
    beats = results["English", "external_test", "beats"]
    paragraph(f"On the same RAVDESS clips, emotion2vec+ reached {float(emo['macro_f1_mean']):.3f} "
              f"and BEATs reached {float(beats['macro_f1_mean']):.3f} mean macro F1. The possible academic "
              "corpus exposure in the emotion2vec+ training lineage limits interpretation of its result.")
    page("Study limitations and conversation verification")
    paragraph("The Hindi historical test includes two speakers. The Gujarati historical test includes four clips "
              "for each non-neutral class. Fresh speakers and broader minority-class coverage are needed to confirm "
              "the relative ordering of models. The registered three-language dataset checkpoint calls for at least "
              "1,000 accepted clips per language, speaker-disjoint splits and a separate fresh-speaker test.")
    paragraph("The audited Gujarati development pool contains 385 clips. It therefore needs at least 615 additional "
              "eligible clips for the expanded study. Hindi already exceeds the clip floor in development and needs "
              "at least two additional training speakers per class. All three languages require fresh test speakers.")
    paragraph("The next conversation task uses the registered English development recording to review speaker "
              "continuity, short turns and overlap. Independently annotated conversations then allow a paired "
              "comparison of segmentation, speaker context and the shortlisted emotion classifiers. Track emotion "
              "macro F1 and coverage, diarization error, overlap recall, transcription error and processing delay.")
    paragraph("The local evaluation evidence retains each run configuration, checkpoint, training history, "
              "prediction file and timing. The handover contains aggregate tables and figures. The dataset register "
              "links releases and local recovery evidence. The archived Research CheckPoint 1 report remains "
              "available as the first-screening reference.")

    STAGED.mkdir(parents=True, exist_ok=True)
    candidate = STAGED / "MTech_Thesis_Report.docx"
    doc.save(candidate)
    (STAGED / "MTech_Thesis_Report.md").write_text("\n".join(md), encoding="utf-8")
    (STAGED / "report_inputs.json").write_text(json.dumps({
        "report_sha256": sha(candidate), "base_sha256": sha(base), "verified_runs": 72,
        "evidence": {path.relative_to(PROJECT).as_posix(): sha(path) for path in dict.fromkeys(evidence)},
    }, indent=2))
    print(candidate)


if __name__ == "__main__":
    build()
