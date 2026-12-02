"""Package aggregate results and research source for the available-data study."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from abi.common import now, read_json, sha256, write_json
from expanded_ser_data import EXPERIMENT, PROJECT
from run_expanded_ser import AVAILABLE


def package() -> Path:
    summary = read_json(AVAILABLE / "summary/summary.json")
    if not summary or not summary["complete"]:
        raise ValueError("The 72-run benchmark must pass verification before packaging")
    thesis = PROJECT / "artifacts/thesis"
    output = thesis / "handover/available-ser-review"
    report_files = [thesis / f"MTech_Thesis_Report.{suffix}" for suffix in ("docx", "pdf", "md")]
    receipt = read_json(output / "verified_report.json")
    if not receipt or any(sha256(path) != receipt["sha256"][path.name] for path in report_files):
        raise ValueError("Package only the verified report revision")
    include = set(report_files)
    include.update(PROJECT / name for name in (
        "README.md", "pyproject.toml", "configs/research.json", "configs/assets.json",
        "requirements-lock.txt", "docs/Expanded_SER_Study.md", "docs/Research_Protocol.md",
        "artifacts/thesis/Dataset_Register.csv", "scripts/expanded_ser_data.py", "scripts/expanded_ser_models.py",
        "scripts/run_expanded_ser.py", "scripts/stage_expanded_ser_models.py", "scripts/summarize_available_ser.py",
        "scripts/compare_available_ser_transfer.py", "scripts/build_available_ser_report.py",
        "scripts/prepare_gujarati_emotion.py", "scripts/prepare_hindi_emotion.py", "scripts/package_available_ser.py"))
    include.update(path for path in (PROJECT / "src/abi").glob("*.py"))
    include.update(EXPERIMENT / name for name in ("dataset_audit.json", "class_distribution.csv", "source_counts.csv",
                                                 "archive_replay.json", "artifact_consistency.json", "smoke/verification.json",
                                                 "benchmark_feature_timing.json"))
    include.update(p for p in (AVAILABLE / "validation").rglob("*.json"))
    include.update(p for p in (AVAILABLE / "training_source").glob("*.py"))
    include.update(p for p in (AVAILABLE / "summary").iterdir() if p.is_file())
    include.update(p for p in (AVAILABLE / "transfer").iterdir() if p.is_file())
    for root in (AVAILABLE / "runs", AVAILABLE / "evaluation"):
        include.update(p for p in root.rglob("*") if p.is_file() and p.name in {
            "run.json", "history.csv", "best.pt", "last.pt", "learning_curves.svg", "learning_curves.png",
            "model_comparison.csv", "evaluation.csv", "per_class.csv", "confusion.svg", "confusion.png",
            "confusion_normalised.svg", "confusion_normalised.png", "metrics.json"
        })
    manifest = {"created_at": now(), "scope": "Research source, trained heads, aggregate results and thesis report",
                "verified_primary_runs": summary["completed_primary_runs"],
                "files": {p.relative_to(PROJECT).as_posix(): sha256(p) for p in sorted(include)}}
    manifest_path = output / "package_manifest.json"
    write_json(manifest_path, manifest)
    archive = output / "VoxNadi_Available_Data_Study.zip"
    pending = archive.with_suffix(".tmp")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=5) as bundle:
        for path in sorted(include | {manifest_path}):
            bundle.write(path, arcname=path.relative_to(PROJECT))
    with ZipFile(pending) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Evidence archive failed ZIP integrity verification")
    pending.replace(archive)
    return archive


if __name__ == "__main__":
    print(package())
