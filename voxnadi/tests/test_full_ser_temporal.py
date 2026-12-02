"""Check memory-saving temporal operations preserve their mathematical intent."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from expanded_ser_models import build_model
from full_ser_temporal import statistics, bounded_microbatch_count
from full_ser_temporal_model import FusedTemporalHead


def test_fused_bidirectional_execution_preserves_weights_outputs_and_gradients():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    reference = build_model("cnn-bilstm-attention", 40)
    efficient = FusedTemporalHead(40, True)
    efficient.load_state_dict(reference.state_dict())
    for model in (reference, efficient):
        model.train()
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0
    samples = [torch.randn(n, 40) for n in (13, 29, 41)]
    x = pad_sequence(samples, batch_first=True)
    lengths = torch.tensor([len(v) for v in samples])
    y = torch.tensor([0, 1, 2])
    logits = reference(x, lengths)
    fast = efficient(x, lengths)
    torch.testing.assert_close(logits, fast, atol=1e-6, rtol=1e-5)
    nn.functional.cross_entropy(logits, y).backward()
    nn.functional.cross_entropy(fast, y).backward()
    assert list(reference.state_dict()) == list(efficient.state_dict())
    assert len(list(reference.parameters())) == len(list(efficient.parameters()))
    for (name, p), (other, q) in zip(
        reference.named_parameters(), efficient.named_parameters()
    ):
        assert name == other
        torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=2e-4)


@pytest.mark.parametrize("kind", ["cnn-mfcc", "cnn-bilstm-attention"])
def test_padding_does_not_change_valid_clip_prediction(kind):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = build_model(kind, 40).eval()
    samples = [torch.randn(n, 40) for n in (11, 31, 57)]
    with torch.no_grad():
        together = model(
            pad_sequence(samples, batch_first=True),
            torch.tensor([len(v) for v in samples]),
        )
        alone = torch.cat([model(v[None], torch.tensor([len(v)])) for v in samples])
    torch.testing.assert_close(together, alone, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("kind", ["cnn-mfcc", "cnn-bilstm-attention"])
def test_weighted_gradient_accumulation_matches_effective_batch(kind):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = build_model(kind, 40)
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.p = 0
    samples = [torch.randn(n, 40) for n in (11, 19, 27, 35)]
    labels = torch.tensor([0, 1, 2, 3])
    weights = torch.tensor([0.4, 0.8, 1.7, 2.2])
    logits = model(
        pad_sequence(samples, batch_first=True), torch.tensor([len(v) for v in samples])
    )
    nn.functional.cross_entropy(logits, labels, weight=weights).backward()
    expected = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    for start in (0, 2):
        group = samples[start : start + 2]
        logits = model(
            pad_sequence(group, batch_first=True), torch.tensor([len(v) for v in group])
        )
        loss = (
            nn.functional.cross_entropy(
                logits, labels[start : start + 2], weight=weights, reduction="sum"
            )
            / weights[labels].sum()
        )
        loss.backward()
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, expected[name], atol=2e-6, rtol=2e-4)


def test_streaming_statistics_use_only_training_frames(tmp_path, monkeypatch):
    import full_ser_temporal

    monkeypatch.setattr(full_ser_temporal, "PROJECT", tmp_path)
    rows = []
    features = []
    training = []
    rng = np.random.default_rng(42)
    for i, label in enumerate(("neutral", "happy", "sad", "angry", "neutral")):
        array = rng.normal(size=(9 + i, 40)).astype(np.float32) + (
            10000 if i == 4 else 0
        )
        np.save(tmp_path / f"{i}.npy", array)
        rows.append({"split": "validation" if i == 4 else "train", "label": label})
        features.append({"feature_path": f"{i}.npy"})
        if i < 4:
            training.append(array)
    mu, scale, weights = statistics(rows, {"features": features})
    joined = np.concatenate(training).astype(np.float64)
    np.testing.assert_allclose(mu, joined.mean(0), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(scale, joined.std(0), rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(weights, np.ones(4))


@pytest.mark.parametrize(
    "lengths",
    [
        (3300, 1700, 900, 500, 300, 200, 90, 80),
        (400, 500, 600, 700, 800, 900, 1000, 1800),
    ],
)
def test_adaptive_microbatch_stays_within_padded_frame_budget(lengths):
    index = {"features": [{"shape": [n, 40]} for n in lengths]}
    ids = np.arange(len(lengths))
    size = bounded_microbatch_count(index, ids)
    padded = 1 << (max(lengths[:size]) - 1).bit_length()
    assert size * padded <= 8192
    if size < len(lengths):
        next_width = 1 << (max(lengths[: size + 1]) - 1).bit_length()
        assert (size + 1) * next_width > 8192


def test_reordered_microbatch_gradients_match_effective_batch():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = build_model("cnn-bilstm-attention", 40)
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0
    samples = [torch.randn(n, 40) for n in (13, 53, 27, 89)]
    y = torch.tensor([0, 1, 2, 3])
    weights = torch.tensor([0.4, 0.8, 1.7, 2.2])
    nn.functional.cross_entropy(
        model(
            pad_sequence(samples, batch_first=True),
            torch.tensor([len(v) for v in samples]),
        ),
        y,
        weight=weights,
    ).backward()
    expected = {k: p.grad.clone() for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    order = sorted(range(4), key=lambda i: len(samples[i]), reverse=True)
    for start in (0, 2):
        ids = order[start : start + 2]
        values = [samples[i] for i in ids]
        logits = model(
            pad_sequence(values, batch_first=True),
            torch.tensor([len(v) for v in values]),
        )
        (
            nn.functional.cross_entropy(logits, y[ids], weight=weights, reduction="sum")
            / weights[y].sum()
        ).backward()
    for k, p in model.named_parameters():
        torch.testing.assert_close(p.grad, expected[k], atol=2e-6, rtol=2e-4)


def test_research_training_rejects_stale_resume_verification(monkeypatch):
    import full_ser_temporal

    monkeypatch.setattr(
        full_ser_temporal,
        "read_json",
        lambda path: {"passed": True, "training_implementation_sha256": "obsolete"},
    )
    with pytest.raises(ValueError, match="Verify temporal training and resume"):
        full_ser_temporal.train("gu", "cnn-mfcc", 42, [], {}, [])
