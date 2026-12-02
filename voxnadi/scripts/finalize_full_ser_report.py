"""Reconcile the reviewed thesis and preserve the final local deliverables.

Run with the bundled document runtime after all-page visual review. This script
verifies numerical inputs and table exports; it cannot perform visual review.
"""

from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import csv
import hashlib
import json
import re
import shutil
import unicodedata

from docx import Document
from pypdf import PdfReader

PROJECT = Path(__file__).resolve().parents[1]
THESIS = PROJECT / "artifacts/thesis"
BUILD = THESIS / "report-build-20261120"
STUDY = PROJECT / "artifacts/experiments/full-ser-32k-v1"
DELIVERY = THESIS / "full-collection-outputs"
RENDER = BUILD / "final-review-render-v2"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def normal(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value))


def main():
    reviewed = read(BUILD / "final_visual_review.json")
    docx = BUILD / "VoxNadi_MTech_Thesis.docx"
    pdf = RENDER / "VoxNadi_MTech_Thesis.pdf"
    assert reviewed["passed"] and reviewed["pages_reviewed"] == list(range(1, 62))
    assert reviewed["docx_sha256"] == digest(docx)
    assert reviewed["pdf_sha256"] == digest(pdf)
    for name, expected in reviewed["page_sha256"].items():
        assert digest(RENDER / name) == expected, name
    verification = read(STUDY / "verification.json")
    assert verification["passed"]
    assert (verification["training_runs"], verification["corpus_evaluations"]) == (
        72,
        168,
    )
    assert digest(STUDY / "selection.json") == verification["selection_sha256"]
    for group in ("summary_files_sha256", "prediction_file_sha256"):
        for name, expected in verification[group].items():
            assert digest(PROJECT / name) == expected, name

    content = read(BUILD / "report_content.json")
    tables = [b for p in content for b in p["blocks"] if b["type"] == "table"]
    document = Document(docx)
    # The two signature cells form an extra unnumbered table.
    actual = [[[c.text for c in r.cells] for r in t.rows] for t in document.tables]
    exported = [
        list(csv.reader(p.open(newline="", encoding="utf-8-sig")))
        for p in (BUILD / "tables").glob("*.csv")
    ]
    checked_cells = 0
    for table in tables:
        assert table["rows"] in actual, table["caption"]
        if table["caption"]:
            assert table["rows"] in exported, table["caption"]
        checked_cells += sum(map(len, table["rows"]))
    reader = PdfReader(pdf)
    assert len(reader.pages) == 61
    text = normal("\n".join(p.extract_text() for p in reader.pages))
    for table in tables:
        for row in table["rows"]:
            for cell in row:
                if re.fullmatch(r"[\d., ±]+", cell) and cell.strip():
                    assert normal(cell) in text, cell
    assert not re.search(
        r"/Users/|artifacts/|\b(?:client|developer|budget)\b",
        "\n".join(p.extract_text() for p in reader.pages),
        re.I,
    )

    timestamp = datetime.now(timezone.utc).isoformat()
    check = {
        "verified_at": timestamp,
        "passed": True,
        "training_runs": 72,
        "source_evaluations": 168,
        "validation_predictions": verification["validation_predictions_checked"],
        "reserved_predictions": verification["evaluation_predictions_checked"],
        "tables_reconciled": len(tables),
        "table_cells_checked": checked_cells,
        "rendered_pages": 61,
        "visual_review_sha256": digest(BUILD / "final_visual_review.json"),
        "study_verification_sha256": digest(STUDY / "verification.json"),
        "docx_sha256": digest(docx),
        "pdf_sha256": digest(pdf),
    }
    write(BUILD / "final_report_verification.json", check)

    # The previous canonical reports and source were preserved before editing.
    previous = THESIS / "versions/20261121_before_final_review"
    assert all(
        (previous / n).exists()
        for n in (
            "MTech_Thesis_Report.docx",
            "MTech_Thesis_Report.pdf",
            "MTech_Thesis_Report.md",
        )
    )
    outputs = []
    for source, name in (
        (docx, "MTech_Thesis_Report.docx"),
        (pdf, "MTech_Thesis_Report.pdf"),
        (BUILD / "VoxNadi_MTech_Thesis.md", "MTech_Thesis_Report.md"),
    ):
        target = THESIS / name
        shutil.copy2(source, target)
        outputs.append(target)
    shutil.copy2(
        BUILD / "VoxNadi_MTech_Thesis.md", THESIS / "VoxNadi_Thesis_Manuscript.md"
    )
    final_docx = DELIVERY / "VoxNadi_MTech_Thesis.docx"
    final_pdf = DELIVERY / "VoxNadi_MTech_Thesis.pdf"
    shutil.copy2(docx, final_docx)
    shutil.copy2(pdf, final_pdf)
    archive = DELIVERY / "VoxNadi_Thesis_Results.zip"
    with ZipFile(DELIVERY / "VoxNadi_Study_Outputs_for_Review.zip") as old, ZipFile(
        archive, "w", ZIP_DEFLATED, compresslevel=5
    ) as new:
        for info in old.infolist():
            if info.filename.startswith(
                ("Figures/", "Tables/", "Diagrams/", "Runs/", "Numerical_summary/")
            ):
                new.writestr(info, old.read(info.filename))
        new.write(final_docx, final_docx.name)
        new.write(final_pdf, final_pdf.name)
        new.write(BUILD / "VoxNadi_MTech_Thesis.md", "VoxNadi_MTech_Thesis.md")
        predictions = list((STUDY / "evaluation").glob("*/*/*/*/predictions.csv"))
        assert len(predictions) == 168
        for path in sorted(predictions):
            new.write(path, "Evaluation/" + str(path.relative_to(STUDY / "evaluation")))
        new.writestr(
            "Read_me.txt",
            "VoxNadi MTech Phase I thesis and measured results\n72 training runs; 168 source-level evaluations; three training seeds per family and language.\nThe report passed all-page render review and numerical reconciliation. Personal and supervisor fields remain blank.\nFigures include SVG and 300 dpi PNG exports; tables are CSV; architecture diagrams are editable draw.io files.\nRun histories and recording-linked predictions are included. Raw recordings and private microphone audio are not redistributed.\nPrimary tests, external English corpora and shared-voice diagnostics have different evaluation roles as explained in the thesis.\nThe newly selected classifiers are offline candidates; continuous-conversation qualification and application integration remain future work.\n",
        )
    with ZipFile(archive) as package:
        assert package.testzip() is None
        assert not any(
            n.lower().endswith((".wav", ".mp3", ".webm", ".m4a"))
            for n in package.namelist()
        )
    outputs += [final_docx, final_pdf, archive]
    manifest = {
        "created_at": timestamp,
        "review_state": "reviewed_final_thesis",
        "training_runs": 72,
        "source_evaluations": 168,
        "pages": 61,
        "report_verification": str(
            (BUILD / "final_report_verification.json").relative_to(PROJECT)
        ),
        "outputs": {str(p): digest(p) for p in outputs},
        "next_action": "PS2 / CP4.2 continuous speaker and overlap verification; candidate qualification before application integration",
    }
    shutil.copy2(
        DELIVERY / "Output_manifest.json",
        previous / "generated_review/Output_manifest.json",
    )
    write(DELIVERY / "Output_manifest.json", manifest)
    progress = read(BUILD / "authoring_progress.json")
    progress.update(
        status="reviewed_final_thesis",
        final_report_status="Reviewed and promoted Word/PDF",
        remaining=[],
        completed_at=timestamp,
    )
    write(BUILD / "authoring_progress.json", progress)
    inputs = read(BUILD / "build_inputs.json")
    inputs.update(
        report_sha256=digest(docx),
        render_review="passed_all_61_pages",
        final_report_verification_sha256=digest(
            BUILD / "final_report_verification.json"
        ),
    )
    write(BUILD / "build_inputs.json", inputs)
    state = read(STUDY / "pipeline_status.json")
    state.update(
        updated_at=timestamp,
        stage="completed",
        outputs=[str(final_docx), str(final_pdf), str(archive)],
        note="Training, evaluation and reviewed current-study thesis completed. Continuous-conversation qualification and application integration remain open.",
    )
    write(STUDY / "pipeline_status.json", state)
    (DELIVERY / "Progress.txt").write_text(
        "VoxNadi training and thesis\nCompleted: 72 of 72 runs and 168 source-level evaluations.\nThe 61-page Word/PDF thesis passed all-page visual review and numerical reconciliation.\nReports and results: "
        + str(DELIVERY)
        + "\nNext: continuous-conversation verification before integrating candidate classifiers.\n"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in check.items()
                if k.endswith("checked")
                or k
                in (
                    "passed",
                    "training_runs",
                    "source_evaluations",
                    "tables_reconciled",
                    "rendered_pages",
                )
            },
            indent=2,
        )
    )
    print(archive)


if __name__ == "__main__":
    main()
