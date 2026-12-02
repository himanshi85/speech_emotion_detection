"""Explicit opt-in preview of the frozen Hindi/Gujarati development heads.

This registry never replaces artifacts/selection.json. The encoder is shared,
CPU-only and local; training statistics and learned layer weights come from the
exact saved checkpoints. No evaluation labels enter the prediction path.
"""
from __future__ import annotations

import functools
import threading
import numpy as np
import torch
from torch import nn
from .audio import RATE
from .common import LABELS, asset_path, location, read_json, sha256

PROFILE = 'language-preview-v1'
LOCK = threading.RLock()


def validate_profile(profile, language):
    if profile == 'stable':
        return
    if profile != PROFILE or language not in {'hi', 'gu'}:
        raise ValueError('The language-model preview supports Hindi and Gujarati only')
    registry = read_json(location('configs/language_preview.json'), {})
    if registry.get('profile') != PROFILE or language not in registry.get('languages', {}):
        raise ValueError('The requested language preview is not configured')


class LayerHead(nn.Module):
    def __init__(self, width, layers, hidden):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(layers), requires_grad=False)
        self.head = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(.3), nn.Linear(hidden, 4))

    def forward(self, values):
        return self.head(torch.einsum('nld,l->nd', values, self.layer_logits.softmax(0)))


@functools.lru_cache(maxsize=1)
def encoder():
    from transformers import AutoFeatureExtractor, AutoModel
    pin = read_json(location('configs/language_preview.json'))['encoder']
    directory = asset_path(pin['directory'])
    if sha256(directory / 'pytorch_model.bin') != pin['weights_sha256']:
        raise ValueError('Preview encoder checksum changed')
    torch.set_num_threads(2)
    processor = AutoFeatureExtractor.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True).to('cpu').eval().requires_grad_(False)
    return processor, model


def extract_layers(audio):
    values = np.asarray(audio, dtype=np.float32)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Preview requires finite mono audio')
    if len(values) > 18 * RATE:
        raise ValueError('Preview inference accepts at most 18 seconds per window')
    values = np.pad(values, (0, max(0, 4000 - len(values))))
    with LOCK, torch.inference_mode():
        processor, model = encoder()
        inputs = processor(values, sampling_rate=RATE, return_tensors='pt')
        output = model(**inputs, output_hidden_states=True, return_dict=True)
        return np.stack([h[0].mean(0).float().cpu().numpy()
                         for h in output.hidden_states[-model.config.num_hidden_layers:]])


class PreviewEngine:
    def __init__(self, language):
        validate_profile(PROFILE, language)
        registry = read_json(location('configs/language_preview.json'))
        entry = registry['languages'][language]
        path = asset_path(entry['checkpoint'])
        if sha256(path) != entry['checkpoint_sha256']:
            raise ValueError('Preview classifier checksum changed')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['identity'] != entry['identity'] or tuple(saved['labels']) != LABELS:
            raise ValueError('Preview checkpoint identity or class order differs')
        if saved['identity']['pooling'] != 'learned-layers':
            raise ValueError('Unsupported preview pooling recipe')
        self.mean, self.scale = saved['mean'].float(), saved['scale'].float()
        if self.mean.shape != self.scale.shape or not torch.isfinite(self.mean).all() or not torch.isfinite(self.scale).all() or not (self.scale > 0).all():
            raise ValueError('Invalid saved training normalisation')
        state = saved['model_state']
        self.model = LayerHead(self.mean.shape[1], self.mean.shape[0], state['head.0.weight'].shape[0])
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False)
        self.selection = {'profile': PROFILE, 'language': language, 'family': 'XLS-R 300M',
                          'status': 'candidate_preview', 'seed': saved['identity']['seed'],
                          'checkpoint_sha256': entry['checkpoint_sha256'], 'encoder': registry['encoder'],
                          'pooling': 'learned-layer mixture of per-utterance temporal means',
                          'normalisation': 'saved per-layer training-only mean and scale',
                          'validation_summary': entry['validation_summary'],
                          'validation_clips': entry['validation_clips'], 'quality_note': entry['quality_note'],
                          'scope': 'Exploratory clip validation; continuous-conversation accuracy remains unverified'}

    def predict_features(self, values):
        values = torch.from_numpy(np.array(values, dtype=np.float32, copy=True))
        if values.shape != self.mean.shape or not torch.isfinite(values).all():
            raise ValueError('Invalid preview layer features')
        with LOCK, torch.inference_mode():
            scores = self.model(((values - self.mean) / self.scale).unsqueeze(0)).softmax(1)[0].numpy()
        if not np.isfinite(scores).all() or not np.isclose(scores.sum(), 1, atol=1e-6):
            raise ValueError('Invalid preview probabilities')
        return scores

    def predict(self, audio):
        return self.predict_features(extract_layers(audio))


@functools.lru_cache(maxsize=2)
def preview_engine(language):
    return PreviewEngine(language)
