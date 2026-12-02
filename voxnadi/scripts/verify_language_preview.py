"""Reconcile the preview with frozen validation probabilities and raw audio."""
from collections import Counter
from pathlib import Path
import csv
import json
import time
import numpy as np
from abi.audio import load_audio
from abi.common import LABELS, now, read_json, sha256, write_json
from abi.preview import PreviewEngine, extract_layers

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'artifacts/experiments/generalisation-improvement-v3'
OUT=ROOT/'artifacts/demos/20261201-language-preview'


def main():
    registry=read_json(ROOT/'configs/language_preview.json')
    manifest=read_json(STUDY/'manifest.json')
    result={'created_at':now(),'profile':'language-preview-v1','checks':[],'examples':[]}
    for lang in ['hi','gu']:
        engine=PreviewEngine(lang)
        rows=[r for r in manifest['development_records'] if r['language']==lang]
        index=read_json(STUDY/f'layers/xls-r/{lang}/index.json')
        matrix=np.load(ROOT/index['path'],mmap_mode='r',allow_pickle=False)
        position={r['clip_id']:i for i,r in enumerate(rows)}
        run=Path(registry['languages'][lang]['checkpoint']).parent
        with (ROOT/run/'validation_predictions.csv').open() as stream:
            predictions=list(csv.DictReader(stream))
        predictions_by_id={r['clip_id']:r for r in predictions}
        maximum=0.
        for row in predictions:
            scores=engine.predict_features(matrix[position[row['clip_id']]])
            expected=np.array([float(row['p_'+c]) for c in LABELS])
            maximum=max(maximum,float(abs(scores-expected).max()))
            assert np.allclose(scores,expected,atol=1e-6),row['clip_id']
            assert LABELS[scores.argmax()]==row['prediction']
        result['checks'].append({'language':lang,'validation_clips_replayed':len(predictions),
                                 'maximum_probability_difference':maximum,'checkpoint_sha256':engine.selection['checkpoint_sha256']})
        for label in LABELS:
            # Selection is independent of predictions: first ID per emotion
            # with sufficient duration, bounded for one-window CPU inference.
            candidates=sorted((r for r in rows if r['split']=='validation' and r['label']==label),key=lambda r:r['clip_id'])
            for row in candidates:
                source=ROOT/row['audio_path']
                if not source.exists():continue
                audio,source_info=load_audio(source)
                if 2 <= len(audio)/16000 <= 15:
                    break
            else:
                raise RuntimeError(f'No eligible {lang} {label} recording')
            assert sha256(source)==row['raw_sha256']
            started=time.perf_counter()
            layers=extract_layers(audio)
            expected=matrix[position[row['clip_id']]]
            difference=float(abs(layers-expected).max())
            assert np.allclose(layers,expected,atol=1e-4,rtol=1e-3),(row['clip_id'],difference)
            scores=engine.predict_features(layers)
            archived=predictions_by_id[row['clip_id']]
            assert np.allclose(scores,[float(archived['p_'+c]) for c in LABELS],atol=1e-5)
            record={**row,'duration_seconds':len(audio)/16000,'prediction':LABELS[scores.argmax()],
                    'scores':scores.tolist(),'source_feature_maximum_difference':difference,
                    'inference_seconds':time.perf_counter()-started,
                    'selection_rule':'First sorted validation clip ID in this emotion with 2–15 seconds of available audio; prediction not used in selection',
                    'scope':'Illustrative validation recording, not an independent accuracy estimate'}
            result['examples'].append(record)
            write_json(OUT/'preview_verification_progress.json',result)
            print(json.dumps({k:record[k] for k in ['language','label','prediction','duration_seconds','inference_seconds']}),flush=True)
        del matrix
    result['passed']=True
    result['selected_example_matches']=sum(r['label']==r['prediction'] for r in result['examples'])
    result['selected_examples_total']=len(result['examples'])
    result['unchanged_default_selection']=sha256(ROOT/'artifacts/selection.json')==read_json(OUT/'preservation.json')['default_selection_sha256']
    assert result['unchanged_default_selection']
    write_json(OUT/'preview_verification.json',result)
    print(json.dumps({'passed':True,'validation_replays':sum(r['validation_clips_replayed'] for r in result['checks']),
                      'illustrative_matches':result['selected_example_matches'],'examples':len(result['examples'])}),flush=True)


if __name__=='__main__':main()
