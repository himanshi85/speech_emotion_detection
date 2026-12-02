from __future__ import annotations
import hashlib
import math
import os
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 16000


def load_audio(path: Path, max_seconds: float | None = None) -> tuple[np.ndarray, dict]:
    try: info=sf.info(path)
    except Exception: info=None
    if info is not None and max_seconds is not None and info.duration>max_seconds:
        raise ValueError(f'Recording exceeds {max_seconds/60:g} minutes')
    try:
        raw, rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        # MP3 and other supported containers can use the installed FFmpeg decoder.
        import subprocess
        limit=['-t',str(max_seconds+.01),'-ac','1','-ar',str(RATE)] if max_seconds is not None else []
        probe = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), *limit, "-f", "wav", "-acodec", "pcm_f32le", "-"], capture_output=True, timeout=120)
        if probe.returncode:
            raise ValueError("Audio could not be decoded")
        import io
        raw, rate = sf.read(io.BytesIO(probe.stdout), dtype="float32", always_2d=True)
    if max_seconds is not None and len(raw)/rate>max_seconds:
        raise ValueError(f'Recording exceeds {max_seconds/60:g} minutes')
    if not len(raw) or not np.isfinite(raw).all():
        raise ValueError("Empty or non-finite audio")
    source = {"sample_rate": int(rate), "channels": int(raw.shape[1]), "frames": len(raw),
              "duration_seconds": len(raw) / rate, "clipped_fraction": float(np.mean(np.abs(raw) >= .999))}
    mono = raw.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(int(rate), RATE)
        mono = resample_poly(mono, RATE // divisor, int(rate) // divisor)
    return np.asarray(mono, dtype=np.float32), source


def canonical_hash(audio: np.ndarray) -> str:
    return hashlib.sha256(np.round(audio * 32767).clip(-32768, 32767).astype("<i2").tobytes()).hexdigest()


def waveform(audio: np.ndarray, bins: int = 800) -> list[dict]:
    edges = np.linspace(0, len(audio), min(bins, len(audio)) + 1, dtype=int)
    return [{"sample": int(a), "min": float(audio[a:b].min()), "max": float(audio[a:b].max())}
            for a, b in zip(edges[:-1], edges[1:]) if b > a]


def write_canonical(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Floating point WAV preserves the amplitude used for relative-energy measurements.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".wav", delete=False) as f:
        name = f.name
    sf.write(name, audio, RATE, subtype="FLOAT")
    os.replace(name, path)
