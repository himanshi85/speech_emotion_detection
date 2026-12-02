"""Probe packed LSTM support with a tiny synthetic tensor, without research data."""

from pathlib import Path
import time

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from abi.common import now, write_json
from full_ser_common import ROOT


def main():
    doc = {
        "checked_at": now(),
        "purpose": "Technical backend capability only; not a training result",
        "torch_version": str(torch.__version__),
        "mps_available": torch.backends.mps.is_available(),
        "packed_lstm_mps_supported": False,
    }
    if doc["mps_available"]:
        try:
            torch.mps.set_per_process_memory_fraction(0.2)
            model = nn.LSTM(40, 64, batch_first=True, bidirectional=True).to("mps")
            values = torch.randn(3, 31, 40, device="mps", requires_grad=True)
            lengths = torch.tensor([31, 19, 11])
            started = time.perf_counter()
            packed = pack_padded_sequence(
                values, lengths, batch_first=True, enforce_sorted=False
            )
            output, _ = model(packed)
            padded, _ = pad_packed_sequence(output, batch_first=True)
            padded.square().mean().backward()
            torch.mps.synchronize()
            doc.update(
                packed_lstm_mps_supported=True,
                forward_backward_seconds=time.perf_counter() - started,
            )
        except (RuntimeError, NotImplementedError) as error:
            doc["unsupported_reason"] = str(error)[:1600]
    write_json(ROOT / "resources/temporal_backend_check.json", doc)
    print(doc)


if __name__ == "__main__":
    main()
