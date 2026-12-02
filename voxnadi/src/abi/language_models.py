"""Language-routed inference using the preserved, validation-selected heads."""
from __future__ import annotations

import functools
import importlib.util
import sys
import threading

import numpy as np
import torch

from .audio import RATE
from .common import LABELS, asset_path, location, read_json, sha256

PROFILE = 'language-updated-v1'
LOCK = threading.RLock()


def registry():
    value = read_json(location('configs/language_models.json'), {})
    if value.get('profile') != PROFILE or tuple(value.get('labels', ())) != LABELS:
        raise ValueError('Updated language-model registry or class order differs')
    return value


def validate_profile(profile, language):
    if profile == 'stable':
        return
    if profile == 'language-preview-v1':
        from .preview import validate_profile as validate_preview
        return validate_preview(profile, language)
    if profile != PROFILE or language not in {'en', 'hi', 'gu'}:
        raise ValueError('Unsupported language-model profile')
    entry = registry().get('languages', {}).get(language)
    if not entry or entry.get('kind') != ('emotion2vec' if language == 'en' else 'xls-r'):
        raise ValueError('The selected language model is not configured')


@functools.lru_cache(maxsize=1)
def english_encoder():
    pin = registry()['encoders']['emotion2vec']
    directory = asset_path(pin['directory'])
    if sha256(directory / pin['weights_file']) != pin['weights_sha256']:
        raise ValueError('English speech encoder checksum changed')
    # The research workspace has an isolated, previously verified dependency set.
    # Fresh installations use the pinned requirements-language-models.txt packages.
    if importlib.util.find_spec('funasr') is None:
        extra = asset_path(pin['runtime_packages'])
        if (extra / 'funasr').is_dir():
            sys.path.insert(0, str(extra))
    try:
        from funasr import AutoModel
    except ImportError as exc:
        raise RuntimeError('Install requirements-language-models.txt for the English model') from exc
    torch.set_num_threads(2)
    return AutoModel(model=str(directory), device='cpu', disable_update=True,
                     trust_remote_code=False, disable_pbar=True)


class EnglishEngine:
    def __init__(self):
        from .training import EmotionHead
        value = registry()
        entry = value['languages']['en']
        path = asset_path(entry['checkpoint'])
        if sha256(path) != entry['checkpoint_sha256']:
            raise ValueError('English emotion classifier checksum changed')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['identity'] != entry['identity'] or saved['identity']['kind'] != 'emotion2vec':
            raise ValueError('English emotion checkpoint identity differs')
        self.mean, self.scale = saved['mean'].float(), saved['scale'].float()
        if (self.mean.shape != (saved['input_size'],) or self.mean.shape != self.scale.shape
                or not torch.isfinite(self.mean).all() or not torch.isfinite(self.scale).all()
                or not (self.scale > 0).all()):
            raise ValueError('Invalid English training normalisation')
        self.model = EmotionHead(saved['input_size'])
        self.model.load_state_dict(saved['model_state'], strict=True)
        self.model.eval().requires_grad_(False)
        self.selection = {**entry, 'profile': PROFILE, 'language': 'en', 'seed': 42,
                          'encoder': value['encoders']['emotion2vec'], 'status': 'selected_language_model',
                          'scope': 'Clip validation; independent continuous-conversation accuracy remains unverified',
                          'normalisation': 'saved training-only mean and scale', 'pooling': 'publisher utterance embedding'}

    def predict_features(self, features):
        values = torch.from_numpy(np.array(features, dtype=np.float32, copy=True))
        if values.shape != self.mean.shape or not torch.isfinite(values).all():
            raise ValueError('Invalid English speech features')
        with LOCK, torch.inference_mode():
            scores = self.model(((values - self.mean) / self.scale).unsqueeze(0)).softmax(1)[0].numpy()
        if not np.isfinite(scores).all() or not np.isclose(scores.sum(), 1, atol=1e-6):
            raise ValueError('Invalid English model probabilities')
        return scores

    def predict(self, audio):
        values = np.asarray(audio, dtype=np.float32)
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or len(values) > 18 * RATE:
            raise ValueError('English inference requires finite mono audio of at most 18 seconds')
        values = np.pad(values, (0, max(0, 4000 - len(values))))
        with LOCK, torch.inference_mode():
            result = english_encoder().generate(input=values, fs=RATE, granularity='utterance',
                                               extract_embedding=True, disable_pbar=True)
        return self.predict_features(np.asarray(result[0]['feats'], dtype=np.float32).reshape(-1))


class IndicEngine:
    def __init__(self, language):
        from .preview import PreviewEngine
        selected = registry()['languages'][language]
        prior = read_json(location('configs/language_preview.json'))['languages'][language]
        if any(selected[k] != prior[k] for k in ['checkpoint', 'checkpoint_sha256', 'identity']):
            raise ValueError('Updated Indic model differs from its preserved checkpoint')
        self.engine = PreviewEngine(language)
        self.selection = {**self.engine.selection, 'profile': PROFILE, 'status': 'selected_language_model'}
        self.mean, self.scale = self.engine.mean, self.engine.scale

    def predict_features(self, values):
        return self.engine.predict_features(values)

    def predict(self, audio):
        return self.engine.predict(audio)


@functools.lru_cache(maxsize=3)
def language_engine(language):
    validate_profile(PROFILE, language)
    return EnglishEngine() if language == 'en' else IndicEngine(language)
