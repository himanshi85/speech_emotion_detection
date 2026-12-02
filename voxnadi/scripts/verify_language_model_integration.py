"""Research-workspace replay: verify selected application heads against saved outputs.

This needs the preserved feature caches and source audio, which are not part of
the GitHub application bundle. It measures implementation agreement, not new accuracy.
"""
from pathlib import Path
import argparse
import csv
import time
import numpy as np
import torch
from abi.audio import load_audio
from abi.common import LABELS, now, read_json, sha256, write_json
from abi.language_models import PROFILE, language_engine, registry, english_encoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/releases/20261202-language-defaults'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--language', choices=['en', 'hi', 'gu'], required=True)
    args = parser.parse_args()
    lang = args.language
    torch.set_num_threads(2)
    entry = registry()['languages'][lang]
    engine = language_engine(lang)
    if lang == 'en':
        study = ROOT / 'artifacts/experiments/full-ser-32k-v1'
        rows = [r for r in read_json(study / 'manifest.json')['records'] if r['language'] == lang and r['split'] in {'train', 'validation'}]
        cache = np.load(study / 'features/en/emotion2vec/development.npz', allow_pickle=False)
        matrix = cache['features']; position = {str(k): i for i, k in enumerate(cache['clip_ids'])}
    else:
        study = ROOT / 'artifacts/experiments/generalisation-improvement-v3'
        rows = [r for r in read_json(study / 'manifest.json')['development_records'] if r['language'] == lang]
        index = read_json(study / f'layers/xls-r/{lang}/index.json')
        matrix = np.load(ROOT / index['path'], mmap_mode='r', allow_pickle=False)
        position = {r['clip_id']: i for i, r in enumerate(rows)}
    with (ROOT / entry['checkpoint']).with_name('validation_predictions.csv').open() as stream:
        predictions = list(csv.DictReader(stream))
    predicted = {r['clip_id']: r for r in predictions}
    result = {'created_at': now(), 'profile': PROFILE, 'language': lang,
              'checkpoint_sha256': sha256(ROOT / entry['checkpoint']), 'examples': [],
              'scope': 'Technical replay on preserved validation inputs; not new independent accuracy'}
    maximum = 0.
    for row in predictions:
        scores = engine.predict_features(matrix[position[row['clip_id']]])
        expected = np.array([float(row['p_' + c]) for c in LABELS])
        maximum = max(maximum, float(abs(scores - expected).max()))
        assert np.allclose(scores, expected, atol=1e-6), row['clip_id']
        assert LABELS[scores.argmax()] == row['prediction']
    result.update(validation_clips_replayed=len(predictions), maximum_probability_difference=maximum)
    for label in LABELS:
        candidates = sorted((r for r in rows if r['clip_id'] in predicted and r['label'] == label), key=lambda r: r['clip_id'])
        for row in candidates:
            source = ROOT / row['audio_path']
            if not source.exists():
                continue
            audio, _ = load_audio(source)
            if 2 <= len(audio) / 16000 <= 15:
                break
        else:
            raise RuntimeError(f'No eligible {lang} {label} raw clip')
        assert sha256(source) == row['raw_sha256']
        start = time.perf_counter()
        if lang == 'en':
            output = english_encoder().generate(input=audio, fs=16000, granularity='utterance', extract_embedding=True, disable_pbar=True)
            features = np.asarray(output[0]['feats'], dtype=np.float32).reshape(-1)
        else:
            from abi.preview import extract_layers
            features = extract_layers(audio)
        difference = float(abs(features - matrix[position[row['clip_id']]]).max())
        assert np.allclose(features, matrix[position[row['clip_id']]], atol=1e-4, rtol=1e-3), (row['clip_id'], difference)
        scores = engine.predict_features(features)
        expected = np.array([float(predicted[row['clip_id']]['p_' + c]) for c in LABELS])
        assert np.allclose(scores, expected, atol=1e-5)
        sample = {**row, 'prediction': LABELS[scores.argmax()], 'scores': scores.tolist(),
                  'feature_maximum_difference': difference, 'seconds': time.perf_counter() - start,
                  'selection_rule': 'First sorted available validation clip per class with 2–15 seconds; prediction not used in selection'}
        result['examples'].append(sample)
        write_json(OUT / f'{lang}_replay_progress.json', result)
        print(f'{lang}: {label} source → {sample["prediction"]}; raw features reconciled', flush=True)
    result['original_selection_sha256'] = sha256(ROOT / 'artifacts/selection.json')
    assert result['original_selection_sha256'] == '54df6e599e9821cbc2f23b4b65ed8ddf1e2c3d3545f7c2dec939816aa33455c3'
    result['passed'] = True
    write_json(OUT / f'{lang}_replay.json', result)
    print(f'PASS {lang}: {len(predictions)} validation outputs and four raw clips reconcile', flush=True)


if __name__ == '__main__':
    main()
