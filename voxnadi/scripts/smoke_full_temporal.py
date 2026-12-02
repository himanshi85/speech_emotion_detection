"""Technical synthetic-tensor test of training, checkpoints and resume only."""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(PROJECT / "artifacts/experiments/full-ser-32k-v1/runtime/matplotlib"),
)

import numpy as np
import torch
from abi.common import LABELS, fingerprint, read_json, sha256, write_json, now
from full_ser_common import ROOT
from full_ser_temporal import train


def main():
    torch.set_num_threads(2)
    folder = ROOT / "smoke/synthetic_frames"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)
    rows = []
    features = []
    for i in range(8):
        value = rng.normal(size=(41 + i * 3, 40)).astype(np.float32)
        path = folder / f"{i}.npy"
        np.save(path, value)
        rows.append(
            {
                "clip_id": f"technical_tensor_{i}",
                "speaker_id": f"technical_group_{i}",
                "label": LABELS[i % 4],
                "split": "train" if i < 4 else "validation",
                "source_id": "synthetic_technical_tensor",
            }
        )
        features.append(
            {
                "clip_id": rows[-1]["clip_id"],
                "feature_path": str(path.relative_to(PROJECT)),
                "feature_sha256": sha256(path),
                "shape": list(value.shape),
            }
        )
    index = {
        "feature_index_id": fingerprint(features),
        "features": features,
        "definition": {
            "purpose": "Synthetic tensor transport and optimiser test; no speech recordings"
        },
    }
    checks = []
    sources = [
        Path(__file__),
        PROJECT / "scripts/full_ser_temporal.py",
        PROJECT / "scripts/full_ser_temporal_model.py",
    ]
    for kind in ("cnn-mfcc", "cnn-bilstm-attention"):
        first = train(
            "technical",
            kind,
            42,
            rows,
            index,
            sources,
            epoch_limit=1,
            purpose="technical-resume",
        )
        resumed = train(
            "technical",
            kind,
            42,
            rows,
            index,
            sources,
            epoch_limit=2,
            purpose="technical-resume",
        )
        continuous = train(
            "technical",
            kind,
            42,
            rows,
            index,
            sources,
            epoch_limit=2,
            purpose="technical-continuous",
        )
        a = torch.load(
            PROJECT / resumed["run"] / "last.pt", map_location="cpu", weights_only=True
        )
        b = torch.load(
            PROJECT / continuous["run"] / "last.pt",
            map_location="cpu",
            weights_only=True,
        )
        difference = max(
            float((a["model_state"][key] - b["model_state"][key]).abs().max())
            for key in a["model_state"]
        )
        if difference > 1e-5:
            raise ValueError(
                "Resumed temporal weights differ from continuous execution"
            )
        checks.append(
            {
                "kind": kind,
                "device": resumed["identity"]["execution"]["device"],
                "maximum_parameter_difference": difference,
                "epochs": a["epoch"],
                "passed": True,
            }
        )
    receipt_path = ROOT / "resources/temporal_training_smoke.json"
    if receipt_path.exists():
        archived = (
            ROOT
            / "resources/technical_history"
            / sha256(receipt_path)
            / receipt_path.name
        )
        archived.parent.mkdir(parents=True, exist_ok=True)
        archived.write_bytes(receipt_path.read_bytes())
    write_json(
        receipt_path,
        {
            "checked_at": now(),
            "passed": True,
            "training_implementation_sha256": sha256(
                PROJECT / "scripts/full_ser_temporal.py"
            ),
            "purpose": "Synthetic-tensor technical verification only; these outputs are excluded from research metrics",
            "checks": checks,
        },
    )
    print(checks)


if __name__ == "__main__":
    main()
