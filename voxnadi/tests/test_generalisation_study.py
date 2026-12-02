"""Scientific controls and exact interruption/resume for the new isolated study."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import generalisation_study as study
import watch_generalisation as watcher
import run_generalisation_study as controller


def records():
    rows = []
    for label in study.LABELS:
        for source, speaker, n in (("large", "voice_A", 15), ("large", "voice_B", 3), ("small", "voice_C", 2)):
            rows.extend({"split": "train", "label": label, "source_id": source, "speaker_id": speaker} for _ in range(n))
    return rows


def test_hierarchical_sampler_has_equal_class_source_speaker_mass():
    rows = records()
    p = study.sampling_probabilities(rows, "speaker-source-balanced")
    for label in study.LABELS:
        assert sum(w for w, r in zip(p, rows) if r["label"] == label) == pytest.approx(.25)
        for source in ("large", "small"):
            assert sum(w for w, r in zip(p, rows) if r["label"] == label and r["source_id"] == source) == pytest.approx(.125)
        for voice in ("voice_A", "voice_B"):
            assert sum(w for w, r in zip(p, rows) if r["label"] == label and r["speaker_id"] == voice) == pytest.approx(.0625)
    assert np.all(p > 0)


def test_class_balancing_does_not_claim_to_balance_speakers():
    rows = records()
    p = study.sampling_probabilities(rows, "class-balanced")
    mass = lambda voice: sum(w for w, r in zip(p, rows) if r["speaker_id"] == voice)
    assert mass("voice_A") > mass("voice_C") * 5


def test_replacement_control_and_rng_reproducibility():
    rows = records()
    original = study.draw_epoch(rows, "uniform", torch.Generator().manual_seed(42))
    assert sorted(original) == list(range(len(rows)))
    a = study.draw_epoch(rows, "uniform-replacement", torch.Generator().manual_seed(42))
    b = study.draw_epoch(rows, "uniform-replacement", torch.Generator().manual_seed(42))
    assert np.array_equal(a, b)
    assert len(set(a)) < len(rows)
    assert np.allclose(study.sampling_probabilities(rows, "uniform"), study.sampling_probabilities(rows, "uniform-replacement"))


def test_exposure_evidence_reconciles_expected_and_realised_draws():
    rows = records()
    probabilities = study.sampling_probabilities(rows, "speaker-source-balanced")
    expected = study.expected_exposure(rows, probabilities)
    order = study.draw_epoch(rows, "speaker-source-balanced", torch.Generator().manual_seed(42))
    realised = study.exposure_counts(rows, order)
    assert expected["speaker_id"]["voice_C"] == pytest.approx(.5)
    for field in realised:
        assert sum(realised[field].values()) == len(rows)
        assert sum(expected[field].values()) == pytest.approx(1)


def test_sampler_rejects_validation_and_missing_class():
    rows = records()
    rows[0] = {**rows[0], "split": "validation"}
    with pytest.raises(ValueError, match="training records"):
        study.sampling_probabilities(rows, "uniform")
    with pytest.raises(ValueError, match="four training classes"):
        study.sampling_probabilities([r for r in records() if r["label"] != "sad"], "class-balanced")


def test_normalisation_excludes_validation_extremes():
    x = np.arange(8 * 3 * 2, dtype=np.float32).reshape(8, 3, 2)
    y = np.arange(8) % 4
    mask = np.arange(8) < 4
    before = study.normalisation(x, y, mask)
    x[~mask] += 1e8
    after = study.normalisation(x, y, mask)
    assert all(np.array_equal(a, b) for a, b in zip(before, after))


def test_layer_means_equal_frame_mixture_with_mask_and_have_gradients():
    torch.manual_seed(42)
    states = torch.randn(2, 3, 7, 4)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]])
    weight = torch.tensor([.2, .3, .5])
    means = (states * mask[:, None, :, None]).sum(2) / mask.sum(1)[:, None, None]
    from_cache = torch.einsum("nld,l->nd", means, weight)
    mixture = torch.einsum("nltd,l->ntd", states, weight)
    direct = (mixture * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
    assert torch.allclose(from_cache, direct, atol=1e-6)
    model = study.PooledHead(4, 3, "learned-layers")
    model(means).sum().backward()
    assert model.layer_logits.grad is not None and torch.isfinite(model.layer_logits.grad).all()


@pytest.fixture
def tiny_study(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    fake_project = tmp_path / "project"
    fake_project.mkdir()
    config = fake_project / "config.json"
    spec = {"study_id": "unit-fixture", "selection_tie_order": ["uniform", "uniform-replacement", "class-balanced", "speaker-source-balanced"],
            "training": {"max_epochs": 3, "patience": 8, "weight_decay": .0001, "batch_size": 4}}
    study.write_json(config, spec)
    monkeypatch.setattr(study, "PROJECT", fake_project)
    monkeypatch.setattr(study, "CONFIG", config)
    monkeypatch.setattr(study, "event", lambda *args, **kwargs: None)
    monkeypatch.setattr(study, "history_figure", lambda *args, **kwargs: None)
    import abi.figures
    monkeypatch.setattr(abi.figures, "confusion_figure", lambda *args, **kwargs: None)
    rows = [{"clip_id": f"fixture_{i}", "speaker_id": f"train_{i%2}" if i < 8 else "validation_person", "source_id": "fixture", "split": "train" if i < 8 else "validation", "label": study.LABELS[i%4]} for i in range(12)]
    x = np.random.default_rng(11).normal(size=(12, 1, 4)).astype(np.float32)
    monkeypatch.setattr(study, "load_dense", lambda *args: (rows, x, {"fixture": True}))
    return fake_project


def test_interrupted_training_resumes_exact_weights_and_predictions(tiny_study, monkeypatch):
    base = tiny_study
    full = base / "full"
    monkeypatch.setattr(study, "ROOT", full)
    study.write_json(full / "manifest.json", {"implementation": {}})
    expected = study.train_run("hi", "xls-r", "speaker-source-balanced")
    full_weights = torch.load(base / expected["run"] / "best.pt", weights_only=True)
    partial = base / "resumed"
    monkeypatch.setattr(study, "ROOT", partial)
    study.write_json(partial / "manifest.json", {"implementation": {}})
    def interrupt_after_committed_epoch(message, **fields):
        if fields.get("epoch") == 1:
            raise KeyboardInterrupt("unit interruption after commit")
    monkeypatch.setattr(study, "event", interrupt_after_committed_epoch)
    with pytest.raises(KeyboardInterrupt):
        study.train_run("hi", "xls-r", "speaker-source-balanced")
    monkeypatch.setattr(study, "event", lambda *args, **kwargs: None)
    actual = study.train_run("hi", "xls-r", "speaker-source-balanced")
    resumed_weights = torch.load(base / actual["run"] / "best.pt", weights_only=True)
    assert all(torch.equal(v, resumed_weights["model_state"][k]) for k, v in full_weights["model_state"].items())
    assert expected["metrics"]["macro_f1"] == actual["metrics"]["macro_f1"]
    assert expected["metrics"]["confusion_matrix"] == actual["metrics"]["confusion_matrix"]
    assert (base / expected["run"] / "validation_predictions.csv").read_bytes() == (base / actual["run"] / "validation_predictions.csv").read_bytes()


def test_dashboard_marks_dead_process_as_stale(tmp_path, monkeypatch):
    monkeypatch.setattr(watcher, "ROOT", tmp_path)
    study.write_json(tmp_path / "status.json", {"status": "running", "pid": 99999999, "completed_runs": 2, "maximum_runs": 43})
    text = watcher.frame()
    assert "ATTENTION" in text and "2/43" in text
    assert "Background training continues" in text


def test_dashboard_distinguishes_signal_permission_from_dead_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(watcher, "ROOT", tmp_path)
    study.write_json(tmp_path / "status.json", {"status": "running", "pid": 123, "maximum_runs": 43})
    study.write_json(tmp_path / "heartbeat.json", {"updated_at": study.now(), "pid": 123})
    def restricted_signal(*args):
        raise PermissionError("signal probe restricted")
    monkeypatch.setattr(watcher.os, "kill", restricted_signal)
    assert "ATTENTION" not in watcher.frame()


def test_ensemble_reorders_recordings_and_rejects_missing_or_invalid_scores(tmp_path):
    import csv
    path = tmp_path / "probabilities.csv"
    rows = [{"clip_id": "a", "label": "neutral"}, {"clip_id": "b", "label": "sad"}]
    data = [{"clip_id": "b", "reference": "sad", "p_neutral": .1, "p_happy": .1, "p_sad": .7, "p_angry": .1},
            {"clip_id": "a", "reference": "neutral", "p_neutral": .7, "p_happy": .1, "p_sad": .1, "p_angry": .1}]
    study.write_csv(path, data)
    p = controller.read_aligned_probabilities(path, rows)
    assert p[:, 0].tolist() == [.7, .1]
    study.write_csv(path, data[:1])
    with pytest.raises(ValueError, match="identities"):
        controller.read_aligned_probabilities(path, rows)
    data[0]["p_sad"] = 9
    study.write_csv(path, data)
    with pytest.raises(ValueError, match="probabilities"):
        controller.read_aligned_probabilities(path, rows)


def test_stop_request_is_consumed_so_resume_can_continue(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, "ROOT", tmp_path)
    study.write_json(tmp_path / "stop_after_stage.json", {"requested": True})
    assert controller.consume_stop_request()
    assert not controller.consume_stop_request()
    assert len(list((tmp_path / "stop_requests").glob("*.json"))) == 1


def test_declared_matrix_stays_within_approved_fit_ceiling():
    config = study.study_config()
    languages = len(config["languages"])
    sampling = languages * len(config["sampling_conditions"])
    pooling = languages * len(config["pooling_encoders"]) * len(config["pooling_conditions"]) - languages
    transfer = 2 * len(config["pooling_encoders"])
    optimisation = languages * len(config["lower_learning_rates"])
    replication = languages * (len(config["seeds"]) - 1)
    assert sampling + pooling + transfer + optimisation + replication == config["maximum_new_training_runs"] == 43


def test_backend_probe_uses_actual_manifest_schema_and_training_only():
    from generalisation_layers import training_probe
    rows = [{"clip_id": "z", "split": "validation"},
            {"clip_id": "b", "split": "train"}, {"clip_id": "a", "split": "train"}]
    assert training_probe(rows)["clip_id"] == "b"
    assert training_probe(list(reversed(rows))) == training_probe(rows)
    with pytest.raises(ValueError, match="No training"):
        training_probe(rows[:1])
