"""Single, source-verified validation accuracy figure for the thesis."""
from pathlib import Path
import csv
import hashlib
import json
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/thesis/figures/models_accuracy_languages_20261201'
OUT.mkdir(parents=True, exist_ok=True)
ORIGINAL = ROOT / 'artifacts/experiments/full-ser-32k-v1'
UPDATED = ROOT / 'artifacts/experiments/generalisation-improvement-v3'
SOURCES = [ORIGINAL / 'validation/model_comparison.csv', UPDATED / 'ensemble_summary.csv']

def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

old, new = [csv_rows(p) for p in SOURCES]
models = [
    ('mfcc', 'MFCC\nbenchmark'),
    ('cnn-bilstm-attention', 'CNN–BiLSTM\nattention'),
    ('hubert', 'HuBERT\nBase'),
    ('xls-r', 'XLS-R\noriginal'),
    ('wavlm', 'WavLM\nBase Plus'),
    ('beats', 'BEATs\nIter3'),
    ('emotion2vec', 'emotion2vec+\nBase'),
    ('adapted-xls-r', 'XLS-R\nadapted'),
    ('ensemble', '50:50\nensemble*'),
]
languages = [('en', 'English', '#164E98'), ('hi', 'Hindi', '#418FDE'), ('gu', 'Gujarati', '#8FAAC0')]
full = json.loads((ORIGINAL / 'manifest.json').read_text())['records']
dev = json.loads((UPDATED / 'manifest.json').read_text())['development_records']
cohorts = {}
rows = []
checks = []
for language, name, _ in languages:
    prior = {(r['clip_id'], r['label']) for r in full if r['language'] == language and r['split'] == 'validation'}
    current = {(r['clip_id'], r['label']) for r in dev if r['language'] == language and r['split'] == 'validation'}
    assert prior == current
    cohorts[name] = len(prior)
    checks.append(f'{name}: original and updated validation IDs and labels match')
    for model, display in models:
        if model in {'adapted-xls-r', 'ensemble'}:
            condition = 'new trained candidate' if model == 'adapted-xls-r' else 'fixed 50:50 ensemble'
            record = next(r for r in new if r['language'] == language and r['condition'] == condition)
            source = SOURCES[1]
        else:
            record = next(r for r in old if r['language'] == language and r['model'] == model)
            source = SOURCES[0]
            runs = json.loads((ORIGINAL / f'validation/{language}/{model}.json').read_text())['runs']
            values = [r['metrics']['accuracy'] for r in runs]
            assert len(values) == 3
            assert all(r['validation_clips'] == len(prior) for r in runs)
            assert abs(statistics.mean(values) - float(record['accuracy_mean'])) < 1e-12
            assert abs(statistics.stdev(values) - float(record['accuracy_sd'])) < 1e-12
        assert int(record['seeds']) == 3
        rows.append({
            'model': model, 'model_label': display.replace('\n', ' '),
            'language': name, 'validation_recordings': len(prior), 'seeds': 3,
            'accuracy_mean_percent': 100 * float(record['accuracy_mean']),
            'accuracy_sd_percentage_points': 100 * float(record['accuracy_sd']),
            'macro_f1_mean_percent': 100 * float(record['macro_f1_mean']),
            'scope': 'validation', 'source': str(source.relative_to(ROOT)),
        })

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'svg.fonttype': 'none', 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.spines.left': False, 'axes.spines.bottom': False,
})
fig = plt.figure(figsize=(18.6, 8.8), facecolor='white')
ax = fig.add_axes([.06, .28, .92, .52])
ax.set_facecolor('white')
ax.axvspan(6.56, 8.55, color='#F2F6FC', zorder=0)
ax.axvline(6.56, color='#AAB6C4', lw=1.1, linestyle=(0, (4, 4)))
x = np.arange(len(models))
width = .245
for i, (language, name, colour) in enumerate(languages):
    data = [next(r for r in rows if r['model'] == model and r['language'] == name) for model, _ in models]
    means = np.array([r['accuracy_mean_percent'] for r in data])
    deviations = np.array([r['accuracy_sd_percentage_points'] for r in data])
    bars = ax.bar(x + (i - 1) * width, means, width, color=colour, label=name,
                  edgecolor='white', linewidth=.6, zorder=3)
    ax.errorbar(x + (i - 1) * width, means, yerr=deviations, fmt='none', color='#334155',
                capsize=2.3, elinewidth=.8, capthick=.8, zorder=4)
    for rect, mean, sd in zip(bars, means, deviations):
        ax.text(rect.get_x() + rect.get_width()/2, mean + sd + 1.3, f'{mean:.1f}',
                ha='center', va='bottom', fontsize=9, color='#243347', zorder=5)
ax.set_ylim(0, 108)
ax.set_xlim(-.55, len(models) - .45)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_yticklabels([f'{n}%' for n in range(0, 101, 20)], color='#475569')
ax.set_ylabel('Validation accuracy (%)', fontsize=12, labelpad=12, color='#26374D')
ax.set_xticks(x)
ax.set_xticklabels([label for _, label in models], fontsize=11)
ax.tick_params(axis='x', length=0, pad=11)
ax.tick_params(axis='y', length=0)
ax.grid(axis='y', color='#E1E7EF', lw=.7, zorder=0)
ax.set_axisbelow(True)
ax.text(3, 106, 'ORIGINAL SEVEN-MODEL COMPARISON', color='#62748B', fontsize=9.5, ha='center')
ax.text(7.55, 106, 'UPDATED EXPERIMENTS', color='#36557B', fontsize=9.5, ha='center')
fig.text(.06, .952, 'Model accuracy across English, Hindi and Gujarati', fontsize=22, weight='bold', color='#132B4D')
fig.text(.06, .905, 'Four-class speech emotion recognition  |  Same validation cohort within each language  |  Mean of three training seeds',
         fontsize=12, color='#52647C')
ax.legend(loc='lower left', bbox_to_anchor=(0, 1.075), ncol=3, frameon=False, fontsize=12, borderaxespad=0)
fig.text(.06, .172, 'Validation recordings: English 702; Hindi 400; Gujarati 76. Error bars show ±1 sample standard deviation across seeds 42, 43 and 44.',
         fontsize=11, color='#394C65')
fig.text(.06, .124, '* Ensemble: equal probability average of the earlier selected model and adapted XLS-R; paired within each seed.',
         fontsize=10.5, color='#52647C')
fig.text(.06, .083, 'Accuracy is sensitive to class imbalance: Gujarati validation includes 64 Neutral recordings and only 4 for each other emotion.',
         fontsize=10.5, color='#52647C')
fig.text(.06, .042, 'These are validation results, not independent test or live-system accuracy. CNN–MFCC is excluded; MFCC is retained as the benchmark.',
         fontsize=10.5, color='#52647C')
stem = OUT / 'VoxNadi_Models_Accuracy_by_Language'
for ext in ['png', 'svg', 'pdf']:
    fig.savefig(stem.with_suffix('.' + ext), dpi=300, facecolor='white')
plt.close(fig)
with stem.with_suffix('.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
verification = {
    'scope': 'Validation accuracy only; no train/test mixing', 'series': 3,
    'model_conditions': len(models), 'bars': len(rows), 'cohorts': cohorts,
    'checks': checks + ['21 original family/language means and sample SDs reconcile with all 63 saved run metrics',
        'Six adapted/ensemble values copied from the sealed three-seed comparison',
        'CNN–MFCC excluded; MFCC benchmark retained'],
    'source_hashes': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES},
    'files': [str(stem.with_suffix('.' + ext).relative_to(ROOT)) for ext in ['png', 'svg', 'pdf', 'csv']],
    'visual_review': 'pending',
}
(OUT / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
print(json.dumps({'figure': str(stem.with_suffix('.png')), 'models': len(models), 'bars': len(rows), 'cohorts': cohorts}, indent=2))
