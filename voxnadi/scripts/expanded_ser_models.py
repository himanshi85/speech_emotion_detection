"""Feature extraction and classifier definitions for expanded-ser-v1."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys

import librosa
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from abi.audio import RATE
from abi.common import config, read_json, sha256
from abi.features import mfcc_features, WavLMFeatures
from abi.training import EmotionHead
from expanded_ser_data import EXPERIMENT, PROJECT


KINDS = ("mfcc", "cnn-mfcc", "cnn-bilstm-attention", "hubert", "xls-r", "wavlm", "beats", "emotion2vec")
SEQUENTIAL = {"cnn-mfcc", "cnn-bilstm-attention"}
HF_MODELS = {
    "hubert": ("facebook/hubert-base-ls960", "dba3bb02fda4248b6e082697eee756de8fe8aa8a",
               "062249fffb353eab67547a2fbc129f7c31a2f459faf641b19e8fb007cc5c48ad"),
    "xls-r": ("facebook/wav2vec2-xls-r-300m", "1a640f32ac3e39899438a2931f9924c02f080a54",
              "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0"),
    "emotion2vec": ("emotion2vec/emotion2vec_plus_base", "b318240bfe67db81a8c572ecb37ce9c3759b81c9",
                   "60710b5aae1dbe69bdac8920028fb05882d4314fd09031922b4b61ee9e7aadbd"),
}
BEATS_REVISION = "732d834db70ee0fc3886b4bcbcfb4ce7fb829be2"


def mfcc_sequence(audio: np.ndarray) -> np.ndarray:
    spec = config()["features"]
    audio = np.pad(audio, (0, max(0, spec["n_fft"] - len(audio))))
    return librosa.feature.mfcc(y=audio, sr=RATE, n_mfcc=40, n_fft=spec["n_fft"],
                               hop_length=spec["hop_length"], n_mels=spec["n_mels"]).T.astype(np.float32)


class FeatureExtractor:
    def __init__(self, kind: str):
        self.kind = kind
        if kind in {"mfcc", *SEQUENTIAL}:
            self.identity = {"definition": "40 MFCC" + (" mean/std" if kind == "mfcc" else " frames"),
                             "config": config()["features"]}
            return
        if kind == "wavlm":
            self.encoder = WavLMFeatures(local_only=True)
            self.identity = read_json(PROJECT / "data/models/wavlm_manifest.json")
            return
        directory = EXPERIMENT / "models" / kind
        if kind == "beats":
            self._load_beats(directory)
            return
        repo, revision, expected = HF_MODELS[kind]
        weights = directory / ("model.pt" if kind == "emotion2vec" else "pytorch_model.bin")
        if not weights.is_file() or sha256(weights) != expected:
            raise FileNotFoundError(f"Stage the verified pinned {repo} weights in {directory}")
        self.identity = {"repo": repo, "revision": revision, "weights_sha256": expected}
        if kind == "emotion2vec":
            from funasr import AutoModel
            self.encoder = AutoModel(model=str(directory), device="cpu", disable_update=True,
                                     trust_remote_code=False, disable_pbar=True)
        else:
            from transformers import AutoFeatureExtractor, AutoModel
            self.processor = AutoFeatureExtractor.from_pretrained(directory, local_files_only=True)
            self.encoder = AutoModel.from_pretrained(directory, local_files_only=True).eval()
            self.encoder.requires_grad_(False)

    def _load_beats(self, directory: Path) -> None:
        manifest = read_json(directory / "assets.json", {})
        if manifest.get("revision") != BEATS_REVISION:
            raise FileNotFoundError(f"Stage Microsoft BEATs Iter3 and pinned source files in {directory}")
        files = ("BEATs.py", "backbone.py", "modules.py", "BEATs_iter3.pt")
        for filename in files:
            if sha256(directory / filename) != manifest["sha256"][filename]:
                raise ValueError(f"BEATs asset changed: {filename}")
        sys.path.insert(0, str(directory))
        try:
            implementation = importlib.import_module("BEATs")
        finally:
            sys.path.remove(str(directory))
        checkpoint = torch.load(directory / "BEATs_iter3.pt", map_location="cpu", weights_only=True)
        if checkpoint["cfg"].get("finetuned_model"):
            raise ValueError("Expected the pretrained BEATs Iter3 encoder")
        self.encoder = implementation.BEATs(implementation.BEATsConfig(checkpoint["cfg"]))
        self.encoder.load_state_dict(checkpoint["model"])
        self.encoder.eval().requires_grad_(False)
        self.identity = manifest

    @torch.inference_mode()
    def __call__(self, audio: np.ndarray) -> np.ndarray:
        if self.kind == "mfcc":
            return mfcc_features(audio)
        if self.kind in SEQUENTIAL:
            return mfcc_sequence(audio)
        if self.kind == "wavlm":
            return self.encoder(audio)
        audio = np.pad(audio, (0, max(0, 4000 - len(audio))))
        if self.kind == "emotion2vec":
            result = self.encoder.generate(input=audio, fs=RATE, granularity="utterance",
                                           extract_embedding=True, disable_pbar=True)
            return np.asarray(result[0]["feats"], dtype=np.float32)
        if self.kind == "beats":
            source = torch.from_numpy(audio).unsqueeze(0)
            hidden = self.encoder.extract_features(source, padding_mask=torch.zeros_like(source, dtype=torch.bool))[0]
        else:
            inputs = self.processor(audio, sampling_rate=RATE, return_tensors="pt")
            hidden = self.encoder(**inputs).last_hidden_state
        return hidden[0].mean(dim=0).cpu().numpy().astype(np.float32)


class TemporalHead(nn.Module):
    def __init__(self, size: int, attention: bool):
        super().__init__()
        self.convolutions = nn.ModuleList((nn.Conv1d(size, 64, 5, padding=2), nn.Conv1d(64, 128, 3, padding=1)))
        self.sequence = nn.LSTM(128, 64, batch_first=True, bidirectional=True) if attention else None
        self.attention = nn.Linear(128, 1) if attention else None
        self.classifier = EmotionHead(128)

    def forward(self, values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        mask = torch.arange(values.shape[1])[None, :] < lengths[:, None]
        values = values.transpose(1, 2)
        for convolution in self.convolutions:
            values = convolution(values).relu() * mask[:, None, :]
        values = values.transpose(1, 2)
        if self.sequence is not None:
            packed = pack_padded_sequence(values, lengths, batch_first=True, enforce_sorted=False)
            outputs, _ = self.sequence(packed)
            values, _ = pad_packed_sequence(outputs, batch_first=True, total_length=mask.shape[1])
            weights = self.attention(values).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(dim=1)
            pooled = (values * weights[:, :, None]).sum(dim=1)
        else:
            pooled = values.sum(dim=1) / lengths[:, None]
        return self.classifier(pooled)


def build_model(kind: str, size: int) -> nn.Module:
    if kind in SEQUENTIAL:
        return TemporalHead(size, kind == "cnn-bilstm-attention")
    return EmotionHead(size)
