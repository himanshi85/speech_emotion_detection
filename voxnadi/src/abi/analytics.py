from __future__ import annotations
import numpy as np
from .audio import RATE
from .common import LABELS, config


def union(intervals, duration=None):
    ordered = sorted((max(0, int(a)), min(int(b), duration) if duration is not None else int(b)) for a, b in intervals if b > a)
    result = []
    for a, b in ordered:
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def measure(intervals):
    return sum(b-a for a, b in union(intervals))


def intersect(first, second):
    a, b = union(first), union(second)
    i = j = 0; result = []
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if end > start:
            result.append((start, end))
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return result


def subtract(first, second):
    result = union(first)
    for a, b in union(second):
        next_result = []
        for x, y in result:
            if b <= x or a >= y:
                next_result.append((x, y)); continue
            if x < a: next_result.append((x, a))
            if b < y: next_result.append((b, y))
        result = next_result
    return result


def overlap_intervals(speakers: dict[str, list[tuple[int, int]]]):
    events = {}
    for sid, intervals in speakers.items():
        for a, b in union(intervals):
            events.setdefault(a, []).append((sid, 1)); events.setdefault(b, []).append((sid, -1))
    active = set(); previous = None; result = []
    for point in sorted(events):
        if previous is not None and point > previous and len(active) >= 2:
            result.append((previous, point))
        for sid, delta in sorted(events[point], key=lambda x: x[1]):
            if delta < 0: active.discard(sid)
            else: active.add(sid)
        previous = point
    return union(result)


def attribute(a, b, speaker_segments, minimum_fraction=.6):
    shares = {}
    for row in speaker_segments:
        shares[row["speaker_id"]] = shares.get(row["speaker_id"], []) + [(row["start_sample"], row["end_sample"])]
    durations = {sid: measure(intersect([(a, b)], spans)) for sid, spans in shares.items()}
    active = [sid for sid, value in durations.items() if value > 0]
    if len(active) == 1 and durations[active[0]] >= minimum_fraction * (b-a):
        return active[0]
    return None


def smooth_emotions(windows: list[dict], alpha=None, gaps=None) -> list[dict]:
    alpha = config()["inference"]["smoothing_alpha"] if alpha is None else alpha
    history = {}; result = []
    for window in sorted(windows, key=lambda w: (w["start_sample"], w["end_sample"])):
        row = dict(window); speaker = row.get("speaker_id")
        scores = row.get("scores")
        if not row.get("eligible") or not speaker or scores is None:
            if speaker: history.pop(speaker, None)
            else: history.clear()
            result.append(row); continue
        value = np.asarray(scores, dtype=float)
        previous = history.get(speaker)
        if previous and measure(intersect([(previous[1],row['start_sample'])],gaps or [])):
            previous=None
        if previous and row["start_sample"] - previous[1] <= 6*RATE:
            value = alpha*value + (1-alpha)*previous[0]
        history[speaker] = (value, row["end_sample"])
        row["scores"] = value.tolist(); row["score"] = float(value.max())
        row["label"] = LABELS[int(value.argmax())] if value.max() >= config()["inference"]["score_threshold"] else "unknown"
        row["smoothing"] = "causal_same_speaker"
        result.append(row)
    return result


def speaker_acoustics(trace, speaker_segments, speaker_id):
    spans=[(s['start_sample'],s['end_sample']) for s in speaker_segments if s['speaker_id']==speaker_id]
    other=[(s['start_sample'],s['end_sample']) for s in speaker_segments if s['speaker_id']!=speaker_id]
    domain=subtract(spans,other)
    values=[t for t in trace if any(a<=t['sample']<b for a,b in domain)]
    pitch=[t['pitch_hz'] for t in values if t['pitch_hz'] is not None]
    energy=[t['dbfs'] for t in values]
    return {'pitch_median_hz':float(np.median(pitch)) if pitch else None,
            'pitch_iqr_hz':float(np.percentile(pitch,75)-np.percentile(pitch,25)) if pitch else None,
            'energy_median_dbfs':float(np.median(energy)) if energy else None,
            'valid_pitch_frames':len(pitch),'activity_frames':len(values),'overlap_excluded':True}


def aggregate_emotions(windows,domain,speaker_id=None):
    eligible = [w for w in windows if w.get("eligible") and w.get("scores") is not None and (speaker_id is None or w.get("speaker_id") == speaker_id)]
    bounds = sorted({point for w in eligible for point in (w["start_sample"], w["end_sample"])} | {p for span in domain for p in span})
    result=[]
    for a, b in zip(bounds[:-1], bounds[1:]):
        length = measure(intersect([(a, b)], domain))
        if not length: continue
        rows = [w for w in eligible if w["start_sample"] <= a and w["end_sample"] >= b]
        p=np.mean([r['scores'] for r in rows],axis=0) if rows else None
        label='insufficient_evidence' if p is None else LABELS[int(p.argmax())] if p.max()>=config()['inference']['score_threshold'] else 'unknown'
        speakers={r.get('speaker_id') for r in rows}
        result.append({'start_sample':a,'end_sample':b,'label':label,'scores':p.tolist() if p is not None else None,
                       'score':float(p.max()) if p is not None else None,'covered':p is not None,
                       'speaker_id':next(iter(speakers)) if len(speakers)==1 else None})
    return result


def emotion_distribution(windows, domain, speaker_id=None):
    timeline=aggregate_emotions(windows,domain,speaker_id)
    totals={label:sum(s['end_sample']-s['start_sample'] for s in timeline if s['label']==label) for label in LABELS}
    covered=sum(s['end_sample']-s['start_sample'] for s in timeline if s['covered'])
    unknown=sum(s['end_sample']-s['start_sample'] for s in timeline if s['label']=='unknown')
    denominator = measure(domain)
    return {"seconds_by_label": {k: v/RATE for k, v in totals.items()}, "covered_seconds": covered/RATE,
            "unknown_seconds": unknown/RATE, "uncovered_seconds": (denominator-covered)/RATE,
            "coverage": covered/denominator if denominator else 0., "denominator": "valid speaker activity" if speaker_id else "valid detected speech"}


def acoustics(audio: np.ndarray, speech: list[tuple[int, int]]) -> dict:
    import librosa
    frame, hop = 1024, 800
    padded = np.pad(audio, (0, max(0, frame-len(audio))))
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame)[::hop]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    pitch = librosa.yin(padded, fmin=75, fmax=500, sr=RATE, frame_length=frame, hop_length=hop, center=False)
    trace = []; voiced_values = []; speech_frames = 0
    for start in range(0, len(frames), 512):
        block = frames[start:start+512].copy()
        block -= block.mean(axis=1, keepdims=True)
        spectrum = np.fft.rfft(block, n=2048, axis=1)
        ac = np.fft.irfft(spectrum * spectrum.conj(), n=2048, axis=1)
        for j in range(len(block)):
            idx = start+j; position = min(len(audio)-1, idx*hop + frame//2)
            in_speech = any(a <= position < b for a, b in speech)
            speech_frames += int(in_speech)
            lag = max(1, min(frame-1, int(round(RATE/pitch[idx]))))
            periodicity = float(ac[j, lag] / max(ac[j, 0], 1e-12))
            voiced = bool(in_speech and rms[idx] > 1e-4 and periodicity >= .6)
            f0 = float(pitch[idx]) if voiced else None
            if f0 is not None: voiced_values.append(f0)
            trace.append({"sample": int(position), "pitch_hz": f0, "dbfs": float(20*np.log10(max(float(rms[idx]), 1e-6))), "voiced": voiced})
    return {"trace": trace, "pitch_median_hz": float(np.median(voiced_values)) if voiced_values else None,
            "pitch_iqr_hz": float(np.percentile(voiced_values, 75)-np.percentile(voiced_values, 25)) if voiced_values else None,
            "voiced_coverage": len(voiced_values)/speech_frames if speech_frames else 0.,
            "definition": "YIN with speech, amplitude and autocorrelation-periodicity validity gates; relative dBFS, not physical SPL"}


def conversation_metrics(duration, speech_segments, speaker_segments, emotions, gaps=None, words=None):
    gaps = union(gaps or [], duration)
    valid_domain = subtract([(0, duration)], gaps)
    valid = measure(valid_domain)
    speech = intersect(union([(r["start_sample"], r["end_sample"]) for r in speech_segments], duration), valid_domain)
    speakers = {}
    for row in speaker_segments:
        speakers.setdefault(row["speaker_id"], []).append((row["start_sample"], row["end_sample"]))
    speakers = {sid: intersect(union(spans, duration), valid_domain) for sid, spans in speakers.items()}
    total_speaker_time = sum(measure(s) for s in speakers.values())
    overlaps = overlap_intervals(speakers)
    turn_threshold = int(config()["inference"]["turn_merge_seconds"]*RATE)
    pause_min = int(config()["inference"]["pause_min_seconds"]*RATE)
    turns, pauses, summaries = [], [], []
    for sid, spans in speakers.items():
        others = union([span for speaker, values in speakers.items() if speaker != sid for span in values])
        current = []
        for a, b in spans:
            if current and a-current[-1][1] < turn_threshold and not measure(intersect([(current[-1][1], a)], others)):
                current[-1] = (current[-1][0], b)
            else: current.append((a, b))
        turns.extend({"speaker_id": sid, "start_sample": a, "end_sample": b} for a, b in current)
        for (_, end), (start, _) in zip(spans[:-1], spans[1:]):
            if start-end >= pause_min and not measure(intersect([(end, start)], union(others+speech+gaps))):
                length = (start-end)/RATE
                pauses.append({"speaker_id": sid, "start_sample": end, "end_sample": start,
                               "duration_seconds": length, "band": "short" if length < .5 else "medium" if length < 1.5 else "long"})
        speaker_words = [w for w in (words or []) if w.get("speaker_id") == sid]
        speech_time = measure(spans)
        turn_span = measure(current)
        summaries.append({"speaker_id": sid, "speech_seconds": speech_time/RATE,
                          "speaking_share": speech_time/total_speaker_time if total_speaker_time else None,
                          "occupancy": speech_time/valid if valid else None, "turn_count": len(current),
                          "mean_turn_seconds": sum(b-a for a, b in current)/len(current)/RATE if current else None,
                          "pause_count": sum(p["speaker_id"] == sid for p in pauses),
                          "emotion": emotion_distribution(emotions, intersect(spans, speech), sid),
                          "words_per_turn_minute": len(speaker_words)/(turn_span/RATE/60) if speaker_words and turn_span else None,
                          "words_per_speech_minute": len(speaker_words)/(speech_time/RATE/60) if speaker_words and speech_time else None,
                          "rate_quality": "transcript-derived estimate; inspect ASR quality" if speaker_words else "unavailable"})
    turns.sort(key=lambda r: (r["start_sample"], r["speaker_id"]))
    turn_gaps = [{"from_speaker": prev["speaker_id"], "to_speaker": cur["speaker_id"],
                  "seconds": (cur["start_sample"]-prev["end_sample"])/RATE}
                 for prev, cur in zip(turns[:-1], turns[1:]) if prev["speaker_id"] != cur["speaker_id"]]
    return {"definition_version": "interval_metrics_1", "duration_seconds": duration/RATE, "valid_seconds": valid/RATE,
            "missing_seconds": measure(gaps)/RATE, "speech_seconds": measure(speech)/RATE,
            "non_speech_seconds": (valid-measure(speech))/RATE, "speaker_count": len(speakers),
            "overlap_seconds": measure(overlaps)/RATE, "overlap_fraction": measure(overlaps)/valid if valid else None,
            "overlap_intervals": [{"start_sample": a, "end_sample": b} for a, b in overlaps],
            "turns": turns, "turn_gaps": turn_gaps, "pauses": pauses, "speakers": summaries,
            "emotion": emotion_distribution(emotions, speech)}
