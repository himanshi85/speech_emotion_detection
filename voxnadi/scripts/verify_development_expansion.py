"""Reconcile original and expanded model runs, and plot the saved WavLM histories."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from matplotlib import pyplot as plt
from scipy.special import logsumexp
from sklearn.metrics import classification_report
import torch

from abi.common import LABELS, fingerprint, read_json, sha256, write_csv, write_json
from abi.training import metrics
from expanded_ser_data import PROJECT, historic_rows
from run_expanded_ser import ArchivedFeatures, saved_logits, y_for

study = PROJECT / 'artifacts/experiments'
historical = historic_rows()
comparisons = []
wavlm_histories = defaultdict(list)
torch.set_num_threads(2)
for language, experiment in (
    ('en', 'tess-development-v1'), ('hi', 'basis-hindi-development-v1'),
    ('gu', 'rasa-gujarati-development-v1'),
):
    root = study / experiment
    manifest = read_json(root / 'manifest.json')
    records = manifest['records']
    assert fingerprint(records) == manifest['manifest_id']
    expected = [r for r in historical if r['language'] == language and r['split'] == 'validation']
    validation = [r for r in records if r['split'] == 'validation']
    assert expected == validation
    assert {r['split'] for r in records} == {'train', 'validation'}
    assert {r['speaker_id'] for r in records if r['split'] == 'train'}.isdisjoint(r['speaker_id'] for r in validation)
    added = [r for r in records if r['origin'] == 'intake']
    assert len({r['decoded_sha256'] for r in records}) == len(records)
    for r in added:
        assert sha256(PROJECT / r['audio_path']) == r['raw_sha256']
    labels = y_for(validation)
    entries = read_json(study / 'available-ser-v1' / 'validation' / language / 'archive_seal.json')['runs']
    archived = {(r['kind'], r['seed']): r for r in entries}
    class_rows = []
    receipt = []
    for kind in ('mfcc', 'wavlm'):
        features = ArchivedFeatures(kind, language).read(validation)
        path = root / f'{kind}_validation_comparison.csv'
        with path.open(newline='') as stream:
            runs = list(csv.DictReader(stream))
        assert len(runs) == 6
        grouped = defaultdict(list)
        for row in runs:
            folder = root / row['run']
            assert sha256(folder / 'best.pt') == row['checkpoint_sha256']
            assert all((folder / filename).is_file() for filename in ('last.pt','history.csv','learning_curves.png','learning_curves.svg'))
            if kind == 'wavlm':
                with (folder / 'history.csv').open(newline='') as stream:
                    points = [(int(epoch['epoch']), float(epoch['validation_macro_f1'])) for epoch in csv.DictReader(stream)]
                wavlm_histories[language].append((row['condition'] == 'original-data', points, int(row.get('best_epoch') or row['epoch'])))
            logits, _ = saved_logits(kind, folder, features)
            predictions = logits.argmax(1)
            score = metrics(labels,predictions)
            seed = int(row['seed'])
            macro_key = 'macro_f1' if language == 'en' else 'validation_macro_f1'
            for key, field in (('macro_f1',macro_key), ('accuracy','accuracy'), ('uar','uar')):
                assert np.isclose(score[key], float(row[field]), atol=1e-9, rtol=0), (language,kind,seed,key,score[key],row[field])
            nll = float((logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels]).mean())
            assert np.isclose(nll, float(row['unweighted_loss']), atol=1e-6, rtol=0)
            if row['condition'] == 'original-data':
                assert np.isclose(score['macro_f1'], archived[kind,seed]['validation_macro_f1'], atol=1e-9, rtol=0)
            predicted = [{'clip_id':r['clip_id'],'speaker_id':r['speaker_id'],'reference':r['label'],'prediction':LABELS[p]} for r,p in zip(validation,predictions)]
            predictions_path = folder / 'validation_predictions.csv'
            if predictions_path.is_file():
                with predictions_path.open(newline='') as stream:
                    assert list(csv.DictReader(stream)) == predicted
            else:
                write_csv(predictions_path, predicted)
            detailed = classification_report(labels,predictions,labels=list(range(4)),target_names=LABELS,zero_division=0,output_dict=True)
            for label in LABELS:
                class_rows.append({'model':kind,'condition':row['condition'],'seed':seed,'emotion':label,**detailed[label]})
            receipt.append({'run':row['run'],'checkpoint':row['checkpoint_sha256'],'predictions':sha256(predictions_path)})
            grouped[row['condition']].append((score['macro_f1'],nll))
        base = grouped['original-data']
        expanded = next(grouped[k] for k in ('tess-expanded', 'expanded-data') if k in grouped)
        comparisons.append({'language':language,'model':kind,'original_validation_macro_f1':mean(x[0] for x in base),
                            'expanded_validation_macro_f1':mean(x[0] for x in expanded),'original_unweighted_loss':mean(x[1] for x in base),
                            'expanded_unweighted_loss':mean(x[1] for x in expanded),'validation_clips':len(validation),
                            'validation_speakers':len({r['speaker_id'] for r in validation})})
    write_csv(root / 'validation_per_class.csv', class_rows)
    write_json(root / 'verification.json',{'manifest_id':manifest['manifest_id'],'new_training_clips':len(added),
        'by_class':dict(Counter(r['label'] for r in added)),'matched_archived_validation':True,
        'reproduced_archived_baseline_scores':6,'new_checkpoints_verified':12,'checked_runs':receipt})
outputs = PROJECT / 'artifacts/thesis/results_figures/Expanded_Data_Validation_Comparison.csv'
write_csv(outputs, comparisons)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharex=True, sharey=True, layout='constrained')
for ax, language, title in zip(axes, ('en', 'hi', 'gu'), ('English', 'Hindi', 'Gujarati')):
    for original, points, selected in wavlm_histories[language]:
        epochs, scores = zip(*points)
        colour, line = ('#2f506f', '--') if original else ('#b65a31', '-')
        legend = 'Original data' if original else 'Expanded data'
        ax.plot(epochs, scores, linestyle=line, color=colour, linewidth=1.35, alpha=.75, label=legend)
        ax.scatter(selected, dict(points)[selected], color=colour, s=18, zorder=3)
    ax.set(title=title, xlabel='Epoch', ylim=(0, 1))
    ax.grid(axis='y', alpha=.2)
axes[0].set_ylabel('Validation macro F1')
handles, labels = axes[0].get_legend_handles_labels()
legend = dict(zip(labels, handles))
fig.legend(legend.values(), legend.keys(), loc='outside lower center', ncol=2, frameon=False)
fig.suptitle('WavLM validation across three seeds per data condition', fontsize=14)
for extension in ('png', 'svg'):
    fig.savefig(outputs.with_name(f'Expanded_Data_WavLM_Validation.{extension}'), dpi=300)
plt.close(fig)
for r in comparisons:
    print(r['language'],r['model'],f"{r['original_validation_macro_f1']:.4f} -> {r['expanded_validation_macro_f1']:.4f}")
print('Verified all 36 checkpoint predictions, 18 baseline scores, 36 sets of curves and six paired model comparisons')
