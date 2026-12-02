from __future__ import annotations
import functools
import importlib.metadata
import os
import subprocess
import threading
import time
from pathlib import Path
import numpy as np
import torch
from .audio import RATE, load_audio, waveform, write_canonical
from .analytics import acoustics, aggregate_emotions, attribute, conversation_metrics, intersect, measure, overlap_intervals, smooth_emotions, speaker_acoustics, union
from .common import LABELS, config, location, now, read_json, sha256
from .features import WavLMFeatures, mfcc_features
from .training import load_model

VAD_LOCK = threading.RLock()
SER_LOCK = threading.RLock()
ASR_LOCK = threading.RLock()


@functools.lru_cache(maxsize=1)
def vad_model():
    from silero_vad import load_silero_vad
    return load_silero_vad(onnx=True)


def detect_speech(audio: np.ndarray) -> list[dict]:
    from silero_vad import get_speech_timestamps
    with VAD_LOCK:
        regions = get_speech_timestamps(torch.from_numpy(audio), vad_model(), sampling_rate=RATE,
                                       min_speech_duration_ms=250, min_silence_duration_ms=300, speech_pad_ms=0)
    return [{"start_sample": int(s["start"]), "end_sample": int(s["end"])} for s in regions]


class LiveVAD:
    def __init__(self):
        from silero_vad import load_silero_vad, VADIterator
        self.iterator = VADIterator(load_silero_vad(onnx=True), sampling_rate=RATE, min_silence_duration_ms=300, speech_pad_ms=0)
        self.pending = np.empty(0, dtype=np.float32)
        self.active = None
        self.closed = []
        self.frames = 0

    def feed(self, audio):
        self.pending = np.concatenate([self.pending, audio])
        events = []
        while len(self.pending) >= 512:
            chunk, self.pending = self.pending[:512], self.pending[512:]
            self.frames += 512
            result = self.iterator(torch.from_numpy(chunk))
            if result and "start" in result:
                self.active = int(result["start"])
                events.append({"type": "speech.start", "sample": self.active})
            if result and "end" in result:
                end = int(result["end"])
                if self.active is not None:
                    self.closed.append({"start_sample": self.active, "end_sample": end})
                events.append({"type": "speech.end", "sample": end})
                self.active = None
        return events

    def regions(self, end):
        return self.closed + ([{"start_sample": self.active, "end_sample": end}] if self.active is not None else [])


def diarize(path: Path, duration_samples: int) -> list[dict]:
    asset = read_json(location("data", "models", "diarization_manifest.json"))
    if not asset or not asset.get("ready"):
        raise FileNotFoundError("Prepare Nemotron diarization weights with abi models")
    binary, weights = location(asset["binary"]), location(asset["path"])
    env = dict(os.environ, NEMO_SPEECH_MODEL_DIR=str(location("data", "models", "native_cache")))
    command = [str(binary), "diarize", str(path), "--model", str(weights), "--backend", "cpu", "--format", "rttm"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=max(120, duration_samples/RATE*2), env=env)
    if result.returncode:
        raise RuntimeError("Native diarization failed: " + result.stderr[-400:])
    segments = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if not fields or fields[0] != "SPEAKER":
            continue
        if len(fields) < 8:
            raise ValueError("Invalid diarization RTTM output")
        start = max(0, int(round(float(fields[3])*RATE)))
        end = min(duration_samples, start+int(round(float(fields[4])*RATE)))
        if end > start:
            segments.append({"speaker_id": fields[7], "start_sample": start, "end_sample": end})
    # A return with no segments is retained as no attributed activity, not invented Speaker 1.
    return segments


@functools.lru_cache(maxsize=1)
def asr_model():
    from faster_whisper import WhisperModel
    asset = read_json(location("data", "models", "asr_manifest.json"))
    if not asset:
        raise FileNotFoundError("Prepare the pinned Whisper model first")
    return WhisperModel(str(location(asset["path"])), device="cpu", compute_type="int8", cpu_threads=4, num_workers=1)


def transcribe(audio, language, speakers):
    if language not in {"en", "hi", "gu"}:
        raise ValueError("Unsupported language selection")
    with ASR_LOCK:
        segments, info = asr_model().transcribe(audio, language=language, beam_size=3, word_timestamps=True,
                                              vad_filter=False, condition_on_previous_text=False, no_speech_threshold=.6)
        transcript, words = [], []
        for segment in segments:
            a, b = max(0, int(segment.start*RATE)), min(len(audio), int(segment.end*RATE))
            if b <= a: continue
            transcript.append({"start_sample": a, "end_sample": b, "text": segment.text.strip(), "speaker_id": attribute(a, b, speakers)})
            for word in segment.words or []:
                x, y = max(0, int(word.start*RATE)), min(len(audio), int(word.end*RATE))
                if y > x:
                    words.append({"start_sample": x, "end_sample": y, "text": word.word.strip(), "speaker_id": attribute(x, y, speakers)})
    return {"segments": transcript, "words": words, "requested_language": language,
            "normalisation": "Whisper output preserved in original script; rates are transcript-derived estimates"}


class SEREngine:
    def __init__(self):
        selected = read_json(location("artifacts", "selection.json"))
        if not selected:
            raise FileNotFoundError("Complete six runs and freeze validation selection before session inference")
        if selected['inference']!=config()['inference']:
            raise ValueError('Inference settings differ from the frozen selection; use a new protocol root for changes')
        path = location("artifacts", "runs", selected["deployment_run_id"], "best.pt")
        if sha256(path) != selected["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint checksum changed")
        self.selection = selected
        self.model, self.saved = load_model(selected["deployment_run_id"])
        self.encoder = WavLMFeatures(local_only=True) if self.saved["kind"] == "wavlm" else None

    def predict(self, audio):
        with SER_LOCK:
            values = self.encoder(audio) if self.encoder else mfcc_features(audio)
            x = (torch.from_numpy(values)-self.saved["mean"])/self.saved["scale"]
            with torch.inference_mode():
                probabilities = self.model(x.unsqueeze(0)).softmax(dim=1)[0].numpy()
        return probabilities


def ser_engine():
    global SER_INSTANCE
    with SER_LOCK:
        if SER_INSTANCE is None: SER_INSTANCE=SEREngine()
        return SER_INSTANCE


SER_INSTANCE=None


def candidate_windows(length, speech, policy):
    spec = config()["inference"]
    window, hop = int(spec["window_seconds"]*RATE), int(spec["hop_seconds"]*RATE)
    if policy == "fixed":
        return [(a, min(a+window, length)) for a in range(0, length, hop)]
    if policy != "vad":
        raise ValueError("Unknown windowing policy")
    # Merge only neighbouring speech separated by a short gap, retaining original timing.
    merged = []
    for a, b in union(speech):
        if merged and a-merged[-1][1] < int(.3*RATE): merged[-1] = (merged[-1][0], b)
        else: merged.append((a, b))
    windows = []
    for a, b in merged:
        if b-a <= window:
            windows.append((a, b))
        else:
            windows.extend((x, min(x+window, b)) for x in range(a, b, hop))
    return sorted(set(windows))


def emotion_windows(audio, speech_segments, speaker_segments, *, policy="vad", smooth=True, gaps=None, engine=None):
    speech = [(r["start_sample"], r["end_sample"]) for r in speech_segments]
    speakers = {}
    for row in speaker_segments:
        speakers.setdefault(row["speaker_id"], []).append((row["start_sample"], row["end_sample"]))
    overlap = overlap_intervals(speakers)
    minimum = config()["inference"]["minimum_speech_seconds"] * RATE
    result = []
    engine = engine if engine is not None else ser_engine()
    for n, (a, b) in enumerate(candidate_windows(len(audio), speech, policy)):
        coverage = measure(intersect([(a, b)], speech))
        speaker = attribute(a, b, speaker_segments)
        reason = None
        if coverage < minimum: reason = "insufficient_speech"
        elif measure(intersect([(a, b)], gaps or [])): reason = "missing_audio"
        elif measure(intersect([(a, b)], overlap)) > .1*(b-a): reason = "overlapping_speakers"
        elif speaker_segments and speaker is None: reason = "speaker_change_or_uncertain_attribution"
        row = {"id": f"emotion_{policy}_{n}", "start_sample": a, "end_sample": b, "speaker_id": speaker,
               "speech_coverage": coverage/(b-a), "eligible": reason is None, "reason": reason,
               "scores": None, "score": None, "label": "insufficient_evidence", "score_semantics": "uncalibrated_model_score"}
        if reason is None:
            p = engine.predict(audio[a:b])
            row.update(scores=p.tolist(), score=float(p.max()), label=LABELS[int(p.argmax())] if p.max() >= config()["inference"]["score_threshold"] else "unknown")
            if speaker is None: row["quality_flags"] = ["speaker_unattributed"]
        result.append(row)
    return smooth_emotions(result,gaps=gaps) if smooth else result


def analyse(path: Path, language="en", *, canonical_path: Path | None = None, run_asr=True, gaps=None, progress=None, model_profile="stable"):
    if model_profile != 'stable':
        from .language_models import validate_profile
        validate_profile(model_profile, language)
    start = time.perf_counter(); timings = {}; warnings = []; stage_status = {}
    audio, source = load_audio(path,max_seconds=1800)
    if len(audio) > 30*60*RATE:
        raise ValueError("Maximum recording duration is 30 minutes")
    if canonical_path is None:
        canonical_path = path.with_name(path.stem + "_canonical.wav")
    write_canonical(canonical_path, audio)
    def stage(name, action):
        if progress: progress(name)
        t = time.perf_counter()
        try:
            value = action()
            stage_status[name] = "completed"
            return value
        except Exception as exc:
            stage_status[name] = "unavailable"
            warnings.append({"module": name, "code": "analysis_unavailable", "message": str(exc)[:500]})
            return None
        finally:
            timings[name] = time.perf_counter()-t
    speech = stage("vad", lambda: detect_speech(audio))
    if speech is None:
        raise RuntimeError("Required speech detection failed")
    gaps = gaps or []
    if gaps:
        from .analytics import subtract
        warnings.append({'module':'capture','code':'missing_audio','message':f'{measure(gaps)/RATE:.3f} seconds of missing audio are excluded from valid durations and emotion evidence.'})
        valid_speech = subtract([(r["start_sample"], r["end_sample"]) for r in speech], gaps)
        speech = [{"start_sample": a, "end_sample": b} for a, b in valid_speech]
    speakers = stage("diarization", lambda: diarize(canonical_path, len(audio))) if speech else []
    speakers = speakers or []
    if gaps:
        from .analytics import subtract
        speakers = [{**row,"start_sample":a,"end_sample":b} for row in speakers
                    for a,b in subtract([(row['start_sample'],row['end_sample'])],gaps)]
    if not speech:
        stage_status["diarization"] = "no_speech"
    candidate = None
    whole_clip = None
    def estimate_emotions():
        nonlocal candidate, whole_clip
        if model_profile != 'stable':
            if model_profile == 'language-updated-v1':
                from .language_models import language_engine
                candidate = language_engine(language)
            else:
                from .preview import preview_engine
                candidate = preview_engine(language)
        windows = emotion_windows(audio, speech, speakers, gaps=gaps, engine=candidate)
        # A clip-trained estimate is distinct from the moving conversation
        # timeline. Only short, single-voice, non-overlapping recordings qualify.
        if candidate is not None and len(audio) <= 18 * RATE and not gaps and len({s['speaker_id'] for s in speakers}) == 1:
            if measure([(r['start_sample'],r['end_sample']) for r in speech]) >= config()['inference']['minimum_speech_seconds'] * RATE:
                probabilities = candidate.predict(audio)
                whole_clip = {'label': LABELS[int(probabilities.argmax())] if probabilities.max() >= config()['inference']['score_threshold'] else 'unknown',
                             'scores': probabilities.tolist(), 'score': float(probabilities.max()),
                             'score_semantics': 'uncalibrated_model_score',
                             'scope': 'Whole short recording; separate from windowed and speaker-smoothed timeline'}
        return windows
    emotions = stage("emotion", estimate_emotions) if speech else []
    acoustic = stage("acoustics", lambda: acoustics(audio, [(r["start_sample"], r["end_sample"]) for r in speech]))
    if acoustic and gaps:
        for point in acoustic['trace']:
            if any(a<=point['sample']<b for a,b in gaps):
                point.update(pitch_hz=None,dbfs=None,voiced=False,missing_audio=True)
    transcript = stage("transcription", lambda: transcribe(audio, language, speakers)) if run_asr and speech else None
    if transcript and gaps:
        transcript['words'] = [w for w in transcript['words'] if not measure(intersect([(w['start_sample'],w['end_sample'])],gaps))]
        transcript['segments'] = [s for s in transcript['segments'] if not measure(intersect([(s['start_sample'],s['end_sample'])],gaps))]
    if not run_asr: stage_status["transcription"] = "deferred"
    metrics = conversation_metrics(len(audio), speech, speakers, emotions or [], gaps, (transcript or {}).get("words"))
    if acoustic:
        for person in metrics['speakers']:
            person['acoustics']=speaker_acoustics(acoustic['trace'],speakers,person['speaker_id'])
    if metrics["speaker_count"] > 2:
        warnings.append({"module": "diarization", "code": "beyond_initial_speaker_scope", "message": "More than two voices detected; all regions retained, outside the initial two-speaker evaluation scope."})
    if model_profile != 'stable':
        warnings.append({'module':'emotion','code':'candidate_preview','message':'Language-specific emotion model. Clip validation results do not establish live conversation accuracy; model scores are uncalibrated.'})
    elif language != "en":
        warnings.append({"module": "emotion", "code": "cross_language_pilot", "message": "Emotion heads were trained on English. This language remains a cross-language pilot until labeled evaluation is available."})
    if speech and not any(w.get('eligible') for w in (emotions or [])):
        warnings.append({"module": "emotion", "code": "no_eligible_emotion_windows", "message": "No eligible emotion windows; silence and short evidence are not neutral predictions."})
    elapsed = time.perf_counter()-start
    return {"schema_version": 1, "created_at": now(), "sample_rate": RATE, "language": language,
            "duration_samples": len(audio), "source": source, "input_sha256": sha256(path),
            "speech": speech, "speakers": speakers, "emotions": emotions or [], "acoustics": acoustic,
            "emotion_timeline":aggregate_emotions(emotions or [],[(r['start_sample'],r['end_sample']) for r in speech]),
            "transcript": transcript, "metrics": metrics, "gaps": [{"start_sample": a, "end_sample": b} for a, b in gaps],
            "waveform": waveform(audio), "warnings": warnings, "stage_status": stage_status,
            "timing": {"stage_seconds": timings, "total_seconds": elapsed, "real_time_factor": elapsed/(len(audio)/RATE), "scope": "includes cold loading when first used"},
            "model_profile": model_profile, "whole_clip_emotion": whole_clip,
            "model_manifest": {"ser_selection": (candidate.selection if candidate else {'profile':model_profile,'language':language,'status':'unavailable'}) if model_profile != 'stable' else read_json(location("artifacts", "selection.json")),
                               "vad": {"package": "silero-vad", "version": importlib.metadata.version("silero-vad"), "trained_in_project": False},
                               "diarization": read_json(location("data", "models", "diarization_manifest.json")),
                               "asr": read_json(location("data", "models", "asr_manifest.json"))},
            "status": "completed_with_warnings" if warnings else "completed", "provisional": False}
