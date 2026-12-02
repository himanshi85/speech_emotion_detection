"""Device-aware temporal head with padding-safe fused bidirectional recurrence."""

from __future__ import annotations

import torch
from torch import nn

from expanded_ser_models import TemporalHead


class FusedTemporalHead(TemporalHead):
    """Keep canonical weights while running each recurrent direction densely.

    Reversing only valid frames lets both unidirectional LSTMs use trailing
    padding. Valid outputs therefore have the same semantics as packed BiLSTM
    execution, including the backward direction.
    """

    def __init__(self, size, attention):
        super().__init__(size, attention)
        if attention:
            with torch.random.fork_rng(devices=[]):
                forward = nn.LSTM(128, 64, batch_first=True)
                backward = nn.LSTM(128, 64, batch_first=True)
            # Canonical parameters stay registered under self.sequence. These
            # execution views share those parameters and add no trained weights.
            object.__setattr__(self, "_forward_execution", forward)
            object.__setattr__(self, "_backward_execution", backward)

    def _direction(self, execution, values, reverse=False):
        for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
            setattr(
                execution,
                name,
                getattr(self.sequence, name + ("_reverse" if reverse else "")),
            )
        execution.train(self.training)
        return execution(values)[0]

    def forward(self, values, lengths):
        positions = torch.arange(values.shape[1], device=values.device)[None, :]
        counts = lengths.to(values.device)[:, None]
        mask = positions < counts
        values = values.transpose(1, 2)
        for convolution in self.convolutions:
            values = convolution(values).relu() * mask[:, None, :]
        values = values.transpose(1, 2)
        if self.sequence is not None:
            reverse_positions = (counts - 1 - positions).clamp(min=0)
            indexes = reverse_positions[:, :, None].expand(-1, -1, values.shape[-1])
            reversed_values = values.gather(1, indexes) * mask[:, :, None]
            forward = self._direction(self._forward_execution, values)
            backward = self._direction(self._backward_execution, reversed_values, True)
            reverse_indexes = reverse_positions[:, :, None].expand(
                -1, -1, backward.shape[-1]
            )
            values = torch.cat((forward, backward.gather(1, reverse_indexes)), dim=-1)
            weights = (
                self.attention(values)
                .squeeze(-1)
                .masked_fill(~mask, -torch.inf)
                .softmax(1)
            )
            pooled = (values * weights[:, :, None]).sum(1)
        else:
            pooled = values.sum(1) / counts
        return self.classifier(pooled)
