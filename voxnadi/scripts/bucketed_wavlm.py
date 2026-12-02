"""Bound GPU shape variation while preserving per-utterance WavLM features."""
from __future__ import annotations

import numpy as np
import torch
from local_resource_guard import POLICY


def prepare_projection_on_cpu(encoder):
    # Projection is frame-local. Keeping it on CPU avoids a new GPU graph for
    # every distinct recording length before bucketing the encoder input.
    encoder.model.feature_projection.to('cpu')


@torch.inference_mode()
def cpu_reference(encoder, audio):
    encoder.model.encoder.to('cpu')
    torch.mps.empty_cache()
    # Length-sorted extraction ends with long recordings. Leave the encoder on
    # CPU for that tail instead of repeatedly allocating GPU copies of weights.
    return encoder.reference(audio)[None, :]


@torch.inference_mode()
def encode(encoder, audios):
    if any(len(audio) / 16000 > POLICY['long_audio_seconds'] for audio in audios):
        return np.concatenate([cpu_reference(encoder, audio)
                               if len(audio) / 16000 > POLICY['long_audio_seconds'] else encode(encoder, [audio])
                               for audio in audios])
    if next(encoder.model.encoder.parameters()).device.type != 'mps':
        encoder.model.encoder.to('mps')
    projected = []
    for audio in audios:
        if len(audio) < 400: audio = np.pad(audio, (0, 400-len(audio)))
        prepared = encoder.reference.processor(audio, sampling_rate=16000, return_tensors='pt')['input_values']
        convolved = encoder.model.feature_extractor(prepared).transpose(1, 2)
        projected.append(encoder.model.feature_projection(convolved)[0][0])
    lengths = [len(value) for value in projected]
    width = 1 << (max(lengths) - 1).bit_length()
    padded = torch.zeros(len(projected), width, projected[0].shape[1])
    valid = torch.zeros(len(projected), width, dtype=torch.bool)
    for index, (value, length) in enumerate(zip(projected, lengths)):
        padded[index, :length] = value
        valid[index, :length] = True
    hidden = encoder.model.encoder(padded.to('mps'), attention_mask=valid.to('mps')).last_hidden_state
    return np.stack([hidden[i, :length].mean(0).cpu().numpy() for i, length in enumerate(lengths)])
