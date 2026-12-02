"""Measure equivalent temporal execution on CPU and Mac GPU before selection."""

from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from abi.common import now, sha256, write_json
from expanded_ser_models import build_model
from full_ser_temporal_model import FusedTemporalHead
from full_ser_common import ROOT, PROJECT


def timed(model, values, lengths, targets):
    durations = []
    for repeat in range(3):
        model.zero_grad(set_to_none=True)
        start = time.perf_counter()
        loss = nn.functional.cross_entropy(model(values, lengths), targets)
        loss.backward()
        if values.device.type == "mps":
            torch.mps.synchronize()
        durations.append(time.perf_counter() - start)
    return durations


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(0.2)
    result = {
        "checked_at": now(),
        "purpose": "Synthetic runtime and mathematical equivalence check only",
        "implementation_sha256": sha256(PROJECT / "scripts/full_ser_temporal_model.py"),
        "models": {},
    }
    for kind in ("cnn-mfcc", "cnn-bilstm-attention"):
        torch.manual_seed(42)
        original = build_model(kind, 40).eval()
        efficient = FusedTemporalHead(40, kind == "cnn-bilstm-attention").eval()
        efficient.load_state_dict(original.state_dict())
        assert list(original.state_dict()) == list(efficient.state_dict())
        lengths = torch.tensor([511, 471, 431, 391])
        values = torch.randn(4, 512, 40)
        with torch.no_grad():
            reference = original(values, lengths)
            replayed = efficient(values, lengths)
        agreement = bool(torch.allclose(reference, replayed, atol=1e-5, rtol=1e-4))
        cpu_reference = timed(original, values, lengths, torch.arange(4))
        cpu_fused = timed(efficient, values, lengths, torch.arange(4))
        entry = {
            "cpu_equivalence": agreement,
            "cpu_maximum_absolute_difference": float(
                (reference - replayed).abs().max()
            ),
            "cpu_reference_seconds": cpu_reference,
            "cpu_fused_seconds": cpu_fused,
            "chosen_device": "cpu",
            "mps_supported": False,
        }
        if torch.backends.mps.is_available():
            try:
                efficient.to("mps")
                gpu_values = values.to("mps")
                with torch.no_grad():
                    gpu = efficient(gpu_values, lengths).cpu()
                entry["mps_equivalence"] = bool(
                    torch.allclose(reference, gpu, atol=1e-4, rtol=1e-3)
                )
                entry["mps_maximum_absolute_difference"] = float(
                    (reference - gpu).abs().max()
                )
                gpu_times = timed(
                    efficient, gpu_values, lengths, torch.arange(4, device="mps")
                )
                entry.update(mps_supported=True, mps_seconds=gpu_times)
                if (
                    agreement
                    and entry["mps_equivalence"]
                    and np.mean(gpu_times[1:]) < np.mean(cpu_reference[1:])
                ):
                    entry["chosen_device"] = "mps"
            except (RuntimeError, NotImplementedError) as error:
                entry["mps_error"] = str(error)[:1000]
        result["models"][kind] = entry
        print(kind, entry, flush=True)
        del original, efficient
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    result["passed"] = all(r["cpu_equivalence"] for r in result["models"].values())
    write_json(ROOT / "resources/temporal_execution.json", result)


if __name__ == "__main__":
    main()
