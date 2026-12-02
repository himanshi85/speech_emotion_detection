from pathlib import Path
import hashlib
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sravaani_benchmark as benchmark


def test_publisher_lfs_and_git_checksums_reject_modified_files(tmp_path):
    path = tmp_path / "asset"
    path.write_bytes(b"genuine")
    digest = hashlib.sha256(b"genuine").hexdigest()
    assert benchmark.verify_file(path, {"bytes": 7, "lfs_sha256": digest}) == digest
    blob = hashlib.sha1(b"blob 7\0genuine").hexdigest()
    assert benchmark.verify_file(path, {"bytes": 7, "git_blob_id": blob}) == digest
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        benchmark.verify_file(path, {"bytes": 7, "lfs_sha256": digest})


def test_missing_or_unchecked_transcript_never_produces_error_rates():
    assert benchmark.error_counts(None, "example")["wer"] is None
    reference = {"reference_text": "example", "independently_checked": "no", "checked_by": "r1", "checked_at": "today"}
    assert benchmark.error_counts(reference, "example")["cer"] is None
    reference["independently_checked"] = "yes"
    reference["checked_by"] = ""
    assert benchmark.error_counts(reference, "example")["wer"] is None


def test_checked_reference_error_counts_and_unicode_are_explicit():
    reference = {"reference_text": "one two", "independently_checked": "yes", "checked_by": "r1", "checked_at": "today"}
    result = benchmark.error_counts(reference, "one three")
    assert result["wer"] == .5 and result["reference_words"] == 2
    reference["reference_text"] = "નમસ્તે"
    assert benchmark.error_counts(reference, "નમસ્તે")["cer"] == 0


def test_word_time_geometry_does_not_claim_alignment_accuracy():
    result = benchmark.timestamp_checks([{"start": 0., "end": 2.}], 2.)
    assert result["non_negative_ordered_bounds"]
    assert "unverified" in result["alignment_accuracy"]
    assert not benchmark.timestamp_checks([{"start": -1., "end": 2.}], 2.)["non_negative_ordered_bounds"]


def test_comparison_requires_exact_recordings_and_identical_audio():
    spec = {"samples": [{"clip_id": "a"}, {"clip_id": "b"}]}
    first = {"complete": True, "results": [{"clip_id": "a", "audio_sha256": "x"}, {"clip_id": "b", "audio_sha256": "y"}]}
    second = {"complete": True, "results": list(reversed(first["results"]))}
    benchmark.verify_paired_outputs(spec, first, second)
    second["results"] = [{"clip_id": "a", "audio_sha256": "changed"}, first["results"][1]]
    with pytest.raises(ValueError, match="different normalised"):
        benchmark.verify_paired_outputs(spec, first, second)
    second["results"] = [first["results"][0]]
    with pytest.raises(ValueError, match="identities"):
        benchmark.verify_paired_outputs(spec, first, second)


def test_waiting_benchmark_never_starts_inference_during_core_training(tmp_path, monkeypatch):
    core, root = tmp_path / "core", tmp_path / "benchmark"
    root.mkdir()
    benchmark.write(core / "status.json", {"status": "running"})
    monkeypatch.setattr(benchmark, "CORE", core)
    monkeypatch.setattr(benchmark, "ROOT", root)
    def end_observation(*args):
        raise KeyboardInterrupt("bounded test observation")
    def forbidden_worker(*args, **kwargs):
        raise AssertionError("inference must not start")
    monkeypatch.setattr(benchmark.time, "sleep", end_observation)
    monkeypatch.setattr(benchmark.subprocess, "Popen", forbidden_worker)
    with pytest.raises(KeyboardInterrupt):
        benchmark.wait_and_run()
    assert benchmark.read(root / "status.json")["status"] == "waiting_for_emotion_queue"


def test_asr_probe_selection_fills_missing_delivery_without_using_test_audio():
    rows = [{"clip_id": str(i), "speaker_id": f"voice_{i}", "language": "gu", "split": "train", "label": "neutral"} for i in range(7)]
    rows += [{**rows[0], "split": "test", "label": "sad", "clip_id": "reserved"}]
    selected = benchmark.select_probes(rows, "gu", lambda r: 3.)
    assert len(selected) == 5 and len({r["speaker_id"] for r in selected}) == 5
    assert all(r["split"] == "train" for r in selected)
    assert selected == benchmark.select_probes(list(reversed(rows)), "gu", lambda r: 3.)
