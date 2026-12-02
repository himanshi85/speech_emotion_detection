from __future__ import annotations
import threading
from .common import location, now, read_json, write_json, sha256

LOCK = threading.RLock()
STAGES = {
    "CP0": ("Research protocol", ["Taxonomy and questions", "Trained and pretrained components", "Partitions metrics and annotation rules"]),
    "CP1": ("Dataset preparation", ["Acquire permitted audio", "Audit audio and duplicates", "Freeze actor partitions", "Pilot recordings and partitions"]),
    "CP2": ("Preprocessing and features", ["Canonical audio", "MFCC feature cache", "Frozen WavLM feature cache", "Leakage and validity checks"]),
    "CP3": ("Emotion training", ["MFCC baseline runs", "WavLM head runs", "Three seeds per model", "Validation selection frozen"]),
    "CP4": ("Integrated speech pipeline", ["VAD and pause events", "Contextual pretrained diarization", "Speaker attributed SER", "Transcription and final reconciliation"]),
    "CP5": ("Behaviour and application", ["Interval and acoustic measures", "Causal speaker smoothing", "Live and recorded views", "Consistent exports"]),
    "CP6": ("Final experiments", ["Sealed corpus evaluation", "Windowing comparison", "Continuous conversation context comparison", "Held-out multilingual evaluation"]),
    "CP7": ("Thesis and verification", ["30 minute measured session", "Export reconciliation", "Measured thesis evidence", "Reproducibility and demonstration"]),
}


def state() -> dict:
    default = {"schema_version": 1, "updated_at": now(), "checkpoints": []}
    for key, (title, items) in STAGES.items():
        default["checkpoints"].append({"id": key, "title": title, "status": "planned", "sub_checkpoints": [
            {"id": f"{key[2:]}.{i+1}", "title": label, "status": "planned", "evidence": [], "finding": ""}
            for i, label in enumerate(items)]})
    return read_json(location("artifacts", "checkpoints.json"), default)


def record(sub_id: str, status: str, finding: str, evidence: list[str] | None = None) -> None:
    if status not in {"planned", "in_progress", "completed", "needs_input", "blocked"}:
        raise ValueError("Invalid checkpoint status")
    with LOCK:
        data = state()
        found = False
        for stage in data["checkpoints"]:
            for sub in stage["sub_checkpoints"]:
                if sub["id"] == sub_id:
                    sub.update(status=status, finding=finding, evidence=evidence or [], updated_at=now())
                    found = True
            statuses = [s["status"] for s in stage["sub_checkpoints"]]
            stage["status"] = "completed" if all(s == "completed" for s in statuses) else (
                "in_progress" if any(s in {"completed", "in_progress"} for s in statuses) else (
                    "needs_input" if "needs_input" in statuses else "planned"))
        if not found:
            raise KeyError(sub_id)
        data["updated_at"] = now()
        write_json(location("artifacts", "checkpoints.json"), data)


def initialise() -> dict:
    frozen={"protocol_sha256":sha256(location('docs/Research_Protocol.md')),
            "config_sha256":sha256(location('configs/research.json'))}
    previous=read_json(location('artifacts/protocol_freeze.json'))
    if previous and any(previous[k]!=v for k,v in frozen.items()):
        raise ValueError('Existing research protocol changed. Preserve the sealed experiment and use a new ABI_ROOT.')
    for sub in ("0.1", "0.2", "0.3"):
        record(sub, "completed", "Research protocol and configuration saved; no empirical results claimed.", [
            "docs/Research_Protocol.md", "configs/research.json", "docs/Pilot_Annotation_Guide.md"])
    if not previous:
        write_json(location('artifacts/protocol_freeze.json'),{'created_at':now(),**frozen})
    return state()
