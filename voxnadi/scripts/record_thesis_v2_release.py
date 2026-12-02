"""Record the approved report revision without changing research checkpoints."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = "artifacts/thesis/report-build-20261123-v2"
OUT = "artifacts/thesis/v2"


def read(path):
    return json.loads((ROOT / path).read_text())


def write(path, value):
    (ROOT / path).write_text(json.dumps(value, indent=2) + "\n")


def main():
    receipt = read(f"{BUILD}/final_report_verification.json")
    visual = read(f"{BUILD}/final_visual_review.json")
    manifest = read(f"{OUT}/Output_manifest.json")
    assert receipt["passed"] and visual["passed"] and manifest["pages"] == 71
    now = datetime.now(timezone.utc).isoformat()
    next_action = "Resume PS2 / CP4.2 speaker continuity and overlap checks on the consented English development take; retain independent conversation gates and qualify candidates before application integration."
    specifications = [
        ("R2.1", "Audited the supplied Phase I template, formatting guidelines, previous report and presentation. Preserved the prior canonical report before revision.",
         [f"{BUILD}/artifact.md", f"{BUILD}/reference/package_inventory.json", "artifacts/thesis/versions/20261123_before_v2/MTech_Thesis_Report.pdf"], "Apply the approved model scope without changing measured outputs."),
        ("R2.2", "Retained MFCC as the benchmark and excluded CNN–MFCC from the report. The seven-family subset contains 63 runs and 147 source evaluations; original 72-run weights, assignments and selection remain preserved.",
         [f"{BUILD}/analysis_scope.json", "artifacts/experiments/full-ser-32k-v1/selection.json", f"{BUILD}/final_report_verification.json"], "Generate the revised charts and methodology from saved measurements."),
        ("R2.3", "Added actual upload/playback UI, frequency display, speaker/emotion timeline, pitch/energy, four-corpus comparisons, emotion heatmaps, confusion matrices and descriptive ROC. Adapted the presentation methodology to the implemented study and retained editable draw.io diagrams.",
         [f"{BUILD}/figure_inputs.json", f"{BUILD}/selected_roc.json", f"{BUILD}/diagrams/methodology_from_presentation.drawio", "scripts/build_thesis_v2_figures.py", "scripts/build_thesis_v2_roc.py"], "Apply the supplied academic structure and reconcile all navigation."),
        ("R2.4", "Applied seven chapters, template declaration/certificate, a 254-word abstract, January–May 2027 future plan, chapter-numbered visuals, IEEE references, A4 margins and prescribed typography. Personal, supervisor and signature fields remain blank.",
         [f"{BUILD}/format_mapping.json", f"{BUILD}/navigation_verified.json", "scripts/thesis_phase1_format.py"], "Complete numerical checks and inspect every rendered page."),
        ("R2.5", "All 71 pages passed full-size visual review. Reconstructed retained classification metrics from 100,233 reserved predictions; verified 24,738 validation decisions, saved-weight hashes, ROC values, 39 tables with 1,343 cells and 116 navigation targets. Published Word, PDF and results ZIP; retained previous releases.",
         [f"{BUILD}/final_visual_review.json", f"{BUILD}/final_report_verification.json", f"{OUT}/Output_manifest.json", f"{OUT}/VoxNadi_MTech_Phase_I_Report_v2.docx", f"{OUT}/VoxNadi_MTech_Phase_I_Report_v2.pdf", f"{OUT}/VoxNadi_Phase_I_Results_v2.zip"], next_action),
    ]
    checkpoints = read("artifacts/checkpoints.json")
    entries = [{"id": name, "status": "completed", "updated_at": now, "finding": finding, "evidence": evidence, "next_action": action}
               for name, finding, evidence, action in specifications]
    for entry in entries:
        assert all((ROOT / path).exists() for path in entry["evidence"]), entry["id"]
    checkpoints["research_extensions"]["thesis-seven-family-v2"] = {
        "title": "VoxNadi Phase I format and seven-family report revision", "status": "completed",
        "updated_at": now, "sub_checkpoints": entries,
    }
    checkpoints["updated_at"] = now
    write("artifacts/checkpoints.json", checkpoints)

    common = [f"{BUILD}/analysis_scope.json", f"{BUILD}/final_report_verification.json"]
    chapter_sources = [
        ("1 Introduction", ["docs/Research_Protocol.md"]),
        ("2 Literature Review", [f"{BUILD}/academic_narrative.json", f"{BUILD}/VoxNadi_MTech_Thesis.md"]),
        ("3 Methodology", ["artifacts/experiments/language-10k-v1/verified_manifest.json", "artifacts/experiments/full-ser-32k-v1/manifest.json", "artifacts/experiments/full-ser-32k-v1/selection.json", f"{BUILD}/diagrams/methodology_from_presentation.drawio"]),
        ("4 Implementation", ["src/abi/pipeline.py", "artifacts/verification/microphone_acceptance.json", "artifacts/thesis/English_Development_Intake.md", f"{BUILD}/figures/ui_audio_input.png"]),
        ("5 Results and Analysis", [f"{BUILD}/numerical_summary/model_comparison.csv", f"{BUILD}/numerical_summary/emotion_wise_performance.csv", f"{BUILD}/selected_roc.json", "artifacts/experiments/full-ser-32k-v1/verification.json"]),
        ("6 Conclusion", [f"{BUILD}/report_content.json"]),
        ("7 Future Scope and Plan for Project Phase II", ["docs/Post_Screening_Checklist.md", "docs/Pilot_Annotation_Guide.md", f"{BUILD}/report_content.json"]),
    ]
    evidence = read("artifacts/thesis/chapter_evidence.json")
    evidence.update(updated_at=now, supporting_material_updated_at=now,
                    historical_chapter_evidence="artifacts/thesis/versions/20261123_before_v2/chapter_evidence.json")
    evidence["chapters"] = [{"chapter": name, "evidence": common + files,
                            "state": "reviewed Phase I report; proposed Phase II work remains unmeasured" if name.startswith("7 ") else "reviewed and reconciled with saved evidence"}
                           for name, files in chapter_sources]
    for chapter in evidence["chapters"]:
        assert all((ROOT / path).exists() for path in chapter["evidence"]), chapter["chapter"]
    evidence["final_thesis_report"] = {
        "word": f"{OUT}/VoxNadi_MTech_Phase_I_Report_v2.docx", "pdf": f"{OUT}/VoxNadi_MTech_Phase_I_Report_v2.pdf",
        "verification": f"{BUILD}/final_report_verification.json", "package": f"{OUT}/VoxNadi_Phase_I_Results_v2.zip",
        "format": f"{BUILD}/reference/MTech_Phase_I_Final_Report_Format.docx", "pages": 71,
    }
    evidence["current_study"] = {
        "experiment": "full-ser-32k-v1", "report_analysis": "thesis-seven-family-v2",
        "scope": "MFCC benchmark and six additional model families; original eight-family experiment preserved",
        "selection_sha256": read("artifacts/experiments/full-ser-32k-v1/verification.json")["selection_sha256"],
        "chapter_evidence": {c["chapter"]: c["evidence"] for c in evidence["chapters"]},
    }
    write("artifacts/thesis/chapter_evidence.json", evidence)
    progress = ROOT / "docs/Project_Progress.md"
    marker = "## VoxNadi Phase I report v2 completed"
    if marker not in progress.read_text():
        sections = [f"\n{marker}\n\nRecorded {now}. MFCC remains the benchmark; CNN–MFCC is excluded from the revised report. The original experiment archive remains preserved.\n"]
        for entry in entries:
            links = " · ".join(f"[Evidence {i}](../{path})" for i, path in enumerate(entry["evidence"], 1))
            sections.append(f"### {entry['id']} completed\n\n{entry['finding']}\n\n{links}\n\nNext action: {entry['next_action']}\n")
        progress.write_text(progress.read_text() + "\n".join(sections))
    (ROOT / BUILD / "Continuation_State.md").write_text(
        "Completed and published the 71-page seven-family VoxNadi Phase I report in the newly supplied institutional format. MFCC benchmark retained; CNN–MFCC removed from report, charts and delivered results. Canonical Word/PDF/Markdown now point to v2. Final reviewed render is publish-render, all71 page PNG hashes retained. Scripts finalize_thesis_v2.py --publish and record_thesis_v2_release.py completed. Delivery: artifacts/thesis/v2. Original72-run research archive and selection preserved; v1report is preserved in versions/20261123_before_v2 and full-collection-outputs with valid redirected manifest.\n\nNumerical receipt:63runs,147evals,24738val,100233reserved,39tables1343cells,116navigationentries,254wordabstract. New checkpoint extension thesis-seven-family-v2 R2.1–R2.5 completed. No new training or application model integration performed. Next separate research gate remains PS2/CP4.2 and independent annotated conversations.\n"
    )
    print("Recorded R2.1–R2.5, seven-chapter evidence map and project progress.")


if __name__ == "__main__":
    main()
