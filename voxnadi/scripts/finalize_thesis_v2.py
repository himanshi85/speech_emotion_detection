"""Verify and publish the seven-family Phase I report after visual review.

Use the bundled document runtime. This script never trains, changes weights,
or changes the sealed study selection. Visual review is a separate human gate.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import unicodedata
from zipfile import ZipFile, ZIP_DEFLATED

from docx import Document
from lxml import etree
from pypdf import PdfReader

PROJECT = Path(__file__).resolve().parents[1]
THESIS = PROJECT / "artifacts/thesis"
BUILD = THESIS / "report-build-20261123-v2"
STUDY = PROJECT / "artifacts/experiments/full-ser-32k-v1"
RENDER = BUILD / "publish-render"
DELIVERY = THESIS / "v2"
MODELS = {"mfcc", "cnn-bilstm-attention", "hubert", "xls-r", "wavlm", "beats", "emotion2vec"}
CLASSES = ["neutral", "happy", "sad", "angry"]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def csvrows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-10), (a, b)


def normal(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value))


def verify():
    source = read(STUDY / "verification.json")
    scope = read(BUILD / "analysis_scope.json")
    assert source["passed"] and source["training_runs"] == 72
    assert digest(STUDY / "verification.json") == scope["source_verification_sha256"]
    assert digest(STUDY / "summary/summary.json") == scope["source_summary_sha256"]
    assert digest(STUDY / "selection.json") == source["selection_sha256"]
    for group in ("summary_files_sha256", "prediction_file_sha256"):
        for name, expected in source[group].items():
            assert digest(PROJECT / name) == expected, name
    selection = read(STUDY / "selection.json")
    runs = [r for r in selection["runs"] if r["kind"] in MODELS]
    assert len(runs) == 63
    assert {(r["language"], r["kind"], r["identity"]["seed"]) for r in runs} == {
        (lang, model, seed) for lang in ("en", "hi", "gu") for model in MODELS for seed in (42, 43, 44)
    }
    validation_count = 0
    for run in runs:
        path = PROJECT / run["run"]
        for kind in ("best", "last"):
            assert digest(path / (kind + ".pt")) == run[kind + "_checkpoint_sha256"]
        validation_count += len(csvrows(path / "validation_predictions.csv"))
    assert validation_count == 24738
    predictions = [p for p in (STUDY / "evaluation").glob("*/*/*/*/predictions.csv") if p.parts[-3] in MODELS]
    assert len(predictions) == 147
    grouped = defaultdict(list)
    reserved_count = 0
    for path in predictions:
        lang, corpus, model, seed, _ = path.relative_to(STUDY / "evaluation").parts
        rows = csvrows(path)
        assert len({r["clip_id"] for r in rows}) == len(rows)
        cm = [[0] * 4 for _ in CLASSES]
        loss = 0.0
        for row in rows:
            i = CLASSES.index(row["reference"])
            j = CLASSES.index(row["prediction"])
            scores = [float(row["p_" + c]) for c in CLASSES]
            assert all(math.isfinite(x) and 0 <= x <= 1 for x in scores)
            assert math.isclose(sum(scores), 1, abs_tol=1e-5)
            assert j == max(range(4), key=scores.__getitem__)
            cm[i][j] += 1
            loss -= math.log(max(scores[i], 1e-12))
        perclass = {}
        for i, label in enumerate(CLASSES):
            support = sum(cm[i])
            predicted = sum(row[i] for row in cm)
            precision = cm[i][i] / predicted if predicted else 0.0
            recall = cm[i][i] / support if support else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            perclass[label] = {"precision": precision, "recall": recall, "f1-score": f1, "support": support}
        grouped[(lang, corpus, model)].append({
            "accuracy": sum(cm[i][i] for i in range(4)) / len(rows),
            "macro_f1": statistics.mean(x["f1-score"] for x in perclass.values()),
            "uar": statistics.mean(x["recall"] for x in perclass.values()),
            "unweighted_loss": loss / len(rows), "perclass": perclass,
            "clips": len(rows), "speakers": len({r["speaker_id"] for r in rows}),
        })
        reserved_count += len(rows)
    assert reserved_count == 100233
    comparisons = csvrows(BUILD / "numerical_summary/model_comparison.csv")
    assert len(comparisons) == 56  # Seven families plus the deterministic majority reference.
    for row in comparisons:
        if row["model"] == "majority":
            continue
        results = grouped[(row["language"], row["corpus"], row["model"])]
        assert len(results) == 3
        # Class decisions support exact metric reconstruction. Loss is retained
        # from the sealed logit-based evaluation: float32 probability exports
        # may underflow and cannot reproduce logit-space cross-entropy exactly.
        for key in ("accuracy", "macro_f1", "uar"):
            close(row[key + "_mean"], statistics.mean(x[key] for x in results))
            close(row[key + "_sd"], statistics.stdev(x[key] for x in results))
        close(row["clips"], results[0]["clips"])
        close(row["speakers"], results[0]["speakers"])
    emotion = csvrows(BUILD / "numerical_summary/emotion_wise_performance.csv")
    assert len(emotion) == 224
    for row in emotion:
        if row["model"] == "majority":
            continue
        results = [x["perclass"][row["emotion"]] for x in grouped[(row["language"], row["corpus"], row["model"])]]
        for key in ("precision", "recall", "f1-score"):
            close(row[key + "_mean"], statistics.mean(x[key] for x in results))
            close(row[key + "_sd"], statistics.stdev(x[key] for x in results))
        close(row["support"], results[0]["support"])
    for result in read(BUILD / "selected_roc.json")["results"]:
        path = STUDY / "evaluation" / result["language"] / result["corpus"] / result["model"] / "42/predictions.csv"
        assert digest(path) == result["prediction_sha256"]
        rows = csvrows(path)
        for label in CLASSES:
            positives = [float(r["p_" + label]) for r in rows if r["reference"] == label]
            negatives = [float(r["p_" + label]) for r in rows if r["reference"] != label]
            auc = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives) / (len(positives) * len(negatives))
            close(auc, result["class_auc"][label])
        close(result["macro_auc"], statistics.mean(result["class_auc"].values()))

    content = read(BUILD / "report_content.json")
    tables = [b for p in content for b in p["blocks"] if b["type"] == "table"]
    docx = BUILD / "VoxNadi_MTech_Thesis.docx"
    pdf = RENDER / "VoxNadi_MTech_Thesis.pdf"
    document = Document(docx)
    actual = [[[c.text for c in r.cells] for r in t.rows] for t in document.tables]
    assert len(actual) == len(tables)
    active_tables = []
    for table in tables:
        assert table["rows"] in actual, table["caption"]
        if table["caption"]:
            path = BUILD / "tables" / (re.sub(r"[^A-Za-z0-9]+", "_", table["caption"]) + ".csv")
            with path.open(newline="", encoding="utf-8-sig") as stream:
                assert list(csv.reader(stream)) == table["rows"]
            active_tables.append(path)
    for p in content:
        for b in p["blocks"]:
            if b["type"] == "figure":
                assert (BUILD / "figures" / b["file"]).is_file()
    reader = PdfReader(pdf)
    assert len(reader.pages) == 71
    rendered_text = "\n".join(p.extract_text() for p in reader.pages)
    assert not re.search(r"/Users/|artifacts/|\b(?:client|developer|budget)\b|cnn[\s–—-]*mfcc|eight model families|72 (?:runs|fits)|168 source", rendered_text, re.I)
    assert "MFCC benchmark" in rendered_text
    abstract = next(p for p in content if p["title"] == "Abstract")
    abstract_words = sum(len(b["text"].split()) for b in abstract["blocks"])
    assert 250 <= abstract_words <= 300
    assert len([p for p in content if p.get("chapter") and str(p.get("chapter_id")).isdigit()]) == 7
    assert all(f"{month} 2027" in re.sub(r"\s+", " ", rendered_text) for month in ("January", "February", "March", "April", "May"))
    for section in document.sections:
        for value in (section.top_margin, section.bottom_margin, section.left_margin, section.right_margin):
            assert abs(value.inches - 1) < 0.005
        assert abs(section.page_width.inches - 8.268) < 0.01
        assert abs(section.page_height.inches - 11.693) < 0.01
    preserved = []
    with ZipFile(docx) as archive:
        for name, part in read(BUILD / "reference/package_inventory.json").items():
            if part["role"] == "preserve" and name != "docProps/app.xml":
                assert hashlib.sha256(archive.read(name)).hexdigest() == part["sha256"], name
                preserved.append(name)
    nav = read(BUILD / "navigation_verified.json")
    assert nav["mode"] == "verified_after_render" and nav["docx_sha256"] == digest(docx)
    assert nav["rendered_pdf_sha256"] == digest(pdf)
    check = {
        "verified_at": datetime.now(timezone.utc).isoformat(), "passed": True,
        "analysis_id": "thesis-seven-family-v2", "training_runs": 63,
        "source_evaluations": 147, "validation_predictions": validation_count,
        "reserved_predictions": reserved_count, "model_summary_rows": len(comparisons),
        "emotion_summary_rows": len(emotion), "tables_reconciled": len(tables),
        "table_cells_checked": sum(sum(map(len, t["rows"])) for t in tables),
        "rendered_pages": 71, "navigation_entries": len(nav["entries"]),
        "abstract_words": abstract_words, "template_parts_preserved": preserved,
        "selected_models_unchanged": True, "mfcc_benchmark_retained": True,
        "excluded_family_absent_from_report": True, "source_archive_preserved": True,
        "study_verification_sha256": digest(STUDY / "verification.json"),
        "docx_sha256": digest(docx), "pdf_sha256": digest(pdf),
        "active_table_files": [str(p.relative_to(BUILD)) for p in active_tables],
    }
    write(BUILD / "final_report_verification.json", check)
    print(json.dumps({k: v for k, v in check.items() if isinstance(v, (int, bool))}, indent=2))
    return check, runs, predictions


def publish(check, runs, predictions):
    visual = read(BUILD / "final_visual_review.json")
    assert visual["passed"] and visual["pages_reviewed"] == list(range(1, 72))
    assert all(visual[k] == check[k] for k in ("docx_sha256", "pdf_sha256"))
    for name, expected in visual["page_sha256"].items():
        assert digest(RENDER / name) == expected
    previous = THESIS / "versions/20261123_before_v2"
    assert all((previous / name).exists() for name in ("MTech_Thesis_Report.docx", "MTech_Thesis_Report.pdf", "MTech_Thesis_Report.md"))
    # Keep the older release manifest valid when the canonical files advance.
    old_path = THESIS / "full-collection-outputs/Output_manifest.json"
    old = read(old_path)
    backup_manifest = previous / "Output_manifest_original.json"
    if not backup_manifest.exists():
        shutil.copy2(old_path, backup_manifest)
    old_outputs = {}
    for filename, expected in old["outputs"].items():
        path = Path(filename)
        replacement = previous / path.name if path.parent == THESIS else path
        assert digest(replacement) == expected, replacement
        old_outputs[str(replacement)] = expected
    old["outputs"] = old_outputs
    old["canonical_report_archived_at"] = str(previous)
    write(old_path, old)
    DELIVERY.mkdir(exist_ok=True)
    outputs = []
    for source, canonical, deliverable in (
        (BUILD / "VoxNadi_MTech_Thesis.docx", "MTech_Thesis_Report.docx", "VoxNadi_MTech_Phase_I_Report_v2.docx"),
        (RENDER / "VoxNadi_MTech_Thesis.pdf", "MTech_Thesis_Report.pdf", "VoxNadi_MTech_Phase_I_Report_v2.pdf"),
        (BUILD / "VoxNadi_MTech_Thesis.md", "MTech_Thesis_Report.md", None),
    ):
        shutil.copy2(source, THESIS / canonical)
        outputs.append(THESIS / canonical)
        if deliverable:
            shutil.copy2(source, DELIVERY / deliverable)
            outputs.append(DELIVERY / deliverable)
    shutil.copy2(BUILD / "VoxNadi_MTech_Thesis.md", THESIS / "VoxNadi_Thesis_Manuscript.md")
    package = DELIVERY / "VoxNadi_Phase_I_Results_v2.zip"
    with ZipFile(package, "w", ZIP_DEFLATED, compresslevel=5) as archive:
        for path in outputs:
            if path.parent == DELIVERY:
                archive.write(path, path.name)
        for folder, extensions, label in (
            ("figures", {".png", ".svg"}, "Figures"),
            ("diagrams", {".drawio", ".svg", ".png"}, "Diagrams"),
            ("numerical_summary", {".csv"}, "Numerical_summary"),
        ):
            for path in sorted((BUILD / folder).iterdir()):
                if path.suffix in extensions:
                    archive.write(path, label + "/" + path.name)
        for filename in check["active_table_files"]:
            path = BUILD / filename
            archive.write(path, "Tables/" + path.name)
        for run in runs:
            path = PROJECT / run["run"]
            prefix = f"Runs/{run['language']}/{run['kind']}/{run['identity']['seed']}/"
            for name in ("history.csv", "validation_predictions.csv"):
                assert (path / name).exists()
                archive.write(path / name, prefix + name)
        for path in sorted(predictions):
            archive.write(path, "Evaluation/" + str(path.relative_to(STUDY / "evaluation")))
        archive.writestr("Read_me.txt", "VoxNadi MTech Phase I report and measured results\nSeven model families, including the MFCC benchmark; 63 training runs; 147 source evaluations.\nEnglish, Hindi and Gujarati; three training seeds per family and language.\nFigures: SVG and 300 dpi PNG. Tables: CSV. Methodology and architecture: editable draw.io.\nTraining histories and recording-linked validation and evaluation predictions are included.\nRaw recordings and private microphone audio are not redistributed.\nPrimary tests, external English corpora and shared-voice diagnostics retain separate roles.\nNewly selected classifiers are offline candidates pending continuous-conversation qualification.\nPersonal and supervisor fields remain blank for completion and signatures.\n")
    with ZipFile(package) as archive:
        assert archive.testzip() is None
        assert not any("cnn-mfcc" in name.lower() or name.lower().endswith((".wav", ".mp3", ".webm", ".m4a")) for name in archive.namelist())
    outputs.append(package)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(), "review_state": "reviewed_final_thesis",
        "analysis_id": "thesis-seven-family-v2", "training_runs": 63,
        "source_evaluations": 147, "pages": 71,
        "report_verification": str((BUILD / "final_report_verification.json").relative_to(PROJECT)),
        "outputs": {str(p): digest(p) for p in outputs},
        "next_action": "PS2 / CP4.2 continuous speaker and overlap verification; candidate qualification before application integration",
    }
    write(DELIVERY / "Output_manifest.json", manifest)
    inputs = read(BUILD / "build_inputs.json")
    inputs.update(report_sha256=check["docx_sha256"], render_review="passed_all_71_pages", final_report_verification_sha256=digest(BUILD / "final_report_verification.json"))
    write(BUILD / "build_inputs.json", inputs)
    state = read(STUDY / "pipeline_status.json")
    state.update(updated_at=manifest["created_at"], stage="completed", outputs=[str(p) for p in outputs if p.parent == DELIVERY], note="Original 72-run training archive preserved. Latest approved Phase I report covers seven families with MFCC as benchmark. Continuous-conversation qualification remains open.")
    write(STUDY / "pipeline_status.json", state)
    print(str(DELIVERY))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    result = verify()
    if args.publish:
        publish(*result)
