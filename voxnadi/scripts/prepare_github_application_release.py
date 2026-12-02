"""Assemble an explicit source/model allowlist for the requested new branch."""
from pathlib import Path
import csv
import hashlib
import json
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/releases/20261202-github'
STAGE = OUT / 'branch-files'
APP = STAGE / 'voxnadi'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.strip() + '\n')


def main():
    APP.mkdir(parents=True, exist_ok=True)
    for folder in ['src', 'configs', 'tests', 'scripts']:
        for path in sorted((ROOT / folder).rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or any(part.endswith('.egg-info') for part in path.parts):
                continue
            if folder in {'tests', 'scripts'} and path.suffix != '.py':
                continue
            copy(path, APP / path.relative_to(ROOT))
    for filename in ['pyproject.toml', 'requirements-lock.txt', '.gitignore']:
        copy(ROOT / filename, APP / filename)
    for filename in ['Architecture.md', 'Research_Protocol.md', 'Runbook.md', 'Annotation_Schema.md',
                     'Pilot_Annotation_Guide.md', 'Full_Collection_SER_Study.md', 'Expanded_SER_Study.md']:
        copy(ROOT / 'docs' / filename, APP / 'docs' / filename)
    # Release models are explicit. Do not sweep artifacts/, data/ or session folders.
    stable = json.loads((ROOT / 'artifacts/selection.json').read_text())
    registry = json.loads((ROOT / 'configs/language_preview.json').read_text())
    selected = [
        ('stable_wavlm.pt', 'artifacts/runs/' + stable['deployment_run_id'] + '/best.pt', stable['checkpoint_sha256']),
        ('hindi_xlsr.pt', registry['languages']['hi']['checkpoint'], registry['languages']['hi']['checkpoint_sha256']),
        ('gujarati_xlsr.pt', registry['languages']['gu']['checkpoint'], registry['languages']['gu']['checkpoint_sha256']),
        ('stable_selection.json', 'artifacts/selection.json', sha(ROOT / 'artifacts/selection.json')),
    ]
    bundle = []
    for filename, target, expected in selected:
        source = ROOT / target
        assert sha(source) == expected
        dest = APP / 'model_bundle' / filename
        copy(source, dest)
        bundle.append({'bundle_path': 'model_bundle/' + filename, 'runtime_path': target, 'sha256': expected})
    # Retain actual legacy experiment curves in the application, without audio or weights.
    for folder in sorted((ROOT / 'artifacts/runs').iterdir()):
        if not folder.is_dir() or not (folder / 'run.json').is_file():
            continue
        for path in folder.iterdir():
            if path.name == 'run.json' or path.suffix in {'.png', '.svg'}:
                dest = 'model_bundle/research_metadata/' + folder.name + '/' + path.name
                copy(path, APP / dest)
                bundle.append({'bundle_path': dest, 'runtime_path': str(path.relative_to(ROOT)), 'sha256': sha(path)})
    text(APP / 'model_bundle/manifest.json', json.dumps({'release': 'voxnadi-updated-models-20261202',
        'scope': 'Exact stable model and approved Hindi/Gujarati preview; no default promotion', 'files': bundle}, indent=2))
    for source, name in [
        ('artifacts/experiments/full-ser-32k-v1/validation/model_comparison.csv', 'seven_family_validation.csv'),
        ('artifacts/experiments/generalisation-improvement-v3/ensemble_summary.csv', 'adaptation_and_ensemble_validation.csv'),
        ('artifacts/thesis/generalisation-improvement-v3/decision-review-20261129/Emotion_Recall_Changes.csv', 'emotion_recall_changes.csv'),
    ]:
        if name == 'seven_family_validation.csv':
            with (ROOT / source).open(encoding='utf-8-sig', newline='') as f:
                rows = [r for r in csv.DictReader(f) if r['model'] != 'cnn-mfcc']
            dest = APP / 'results' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        else:
            copy(ROOT / source, APP / 'results' / name)
    for suffix in ['png', 'svg', 'csv']:
        source = ROOT / f'artifacts/thesis/figures/models_accuracy_languages_20261201/VoxNadi_Models_Accuracy_by_Language.{suffix}'
        copy(source, APP / 'results' / source.name)
    text(STAGE / 'README.md', '''# VoxNadi working application

The updated VoxNadi application is in [voxnadi/](voxnadi/README.md).

This branch adds a complete local frontend/backend and the exact Hindi/Gujarati
preview model heads used in the verified demonstrations. Existing repository
files are retained. Follow the application README for installation and model setup.
''')
    text(APP / 'README.md', '''# VoxNadi

A local speech-analysis application for English, Hindi and Gujarati. Select a
language, upload or record audio, run analysis, play the recording alongside its
timeline, and export a session report, JSON, CSV and figures.

## Included model profiles

| Profile | Emotion model | Status |
|---|---|---|
| Current model (default) | Frozen WavLM with the original trained English head | Preserved default |
| Language-specific preview, Hindi | Frozen XLS-R with the improved Hindi head and learned layer pooling | Explicit opt-in |
| Language-specific preview, Gujarati | Frozen XLS-R with the improved Gujarati head and learned layer pooling | Explicit opt-in |

The small trained heads and exact checksums are included in `model_bundle/`.
Large upstream encoders are restored from pinned official model revisions.
No dataset download or retraining is needed to analyse your own audio.

## Install and run

The reference setup is **macOS on Apple silicon, Python 3.11 and FFmpeg**.
The current automatic native speaker-diarization installer requires macOS arm64.
Install FFmpeg with your package manager before analysis.

From the repository root:

```sh
cd voxnadi
python3.11 -m venv .venv311
.venv311/bin/python -m pip install -r requirements-lock.txt
.venv311/bin/python -m pip install --no-deps -e .
.venv311/bin/python scripts/bootstrap_application_models.py
.venv311/bin/python scripts/bootstrap_application_models.py --download-assets
.venv311/bin/python scripts/bootstrap_application_models.py --check-only
.venv311/bin/python -m abi init
.venv311/bin/python -m abi serve
```

Open **http://127.0.0.1:8000/#analyse**. The first model setup needs internet access
and several gigabytes of disk space. Subsequent analysis uses the local assets.
The restore command verifies checksums and refuses to overwrite different model files.

1. Select English, Hindi or Gujarati.
2. For the improved Hindi/Gujarati model, select **Language-specific preview**.
3. Upload a recording or start microphone capture and allow microphone access.
4. Stop a microphone recording and start final analysis.
5. Play the audio, inspect expression and speaker timelines, then open or export the report.

Microphone preview emotion waits for final analysis in the new profile. The
preserved default provides provisional capture output. Final speaker activity and
transcription are reconciled after capture. Neutral, Unknown and Insufficient
evidence remain separate. Short single-voice inputs may also show a whole-clip estimate.

## Measured results

The new heads achieved the following **validation means over seeds 42, 43 and 44**:

| Language | Accuracy | Macro F1 | Validation recordings |
|---|---:|---:|---:|
| Hindi | 77.17% | 76.96% | 400 |
| Gujarati | 85.53% | 66.76% | 76 |

These are clip-validation results, not independent live-system accuracy. Hindi
validation contains two source speaker IDs. Gujarati validation has 64 Neutral
recordings and four per minority emotion. The application preview uses the pinned
seed-42 head rather than averaging the three reported scores.

The evaluated 50:50 ensemble did not beat the best individual model on Macro F1
and is not used by the preview. Full comparison CSVs and the single model/language
chart are in [results/](results/). Original six-run curve metadata is restored for
the legacy Experiments view. Source-audio playback for research clips requires the
separately acquired dataset; that audio is not distributed here.

VAD, Nemotron diarization and Faster Whisper transcription are pretrained stages.
SraVaani is a separate research comparison and is not the application's ASR backend.
Transcription errors and uncertainty remain visible; emotion confidence is uncalibrated.

## Verify

```sh
.venv311/bin/python -m pytest
node --check src/abi/web/app.js
.venv311/bin/python scripts/bootstrap_application_models.py --check-only
```

The app binds to localhost. Your uploaded recordings, microphone captures and
session exports stay in this checkout and are ignored by Git. Raw datasets,
access tokens, private conversations, native binaries, dependency environments
and large pretrained weights are excluded from this source release.

See [architecture](docs/Architecture.md), [runbook](docs/Runbook.md) and
[model and data notices](MODEL_NOTICES.md). The existing default selection and
research assignments are preserved; independent conversation qualification remains open.
''')
    text(APP / 'MODEL_NOTICES.md', '''# Model and data notices

The included `.pt` files are VoxNadi's trained task heads, with their saved
training normalisation and checkpoint metadata. They are provided for the
non-commercial thesis study. This package does not assign a blanket commercial
licence to source corpora or upstream model assets.

Large pretrained assets are downloaded from their pinned official sources;
their publisher terms continue to apply:

- WavLM: https://huggingface.co/microsoft/wavlm-base-plus
- XLS-R: https://huggingface.co/facebook/wav2vec2-xls-r-300m
- Faster Whisper: https://huggingface.co/Systran/faster-whisper-small
- Diarization: https://huggingface.co/nvidia/Nemotron-3-Diarization
- Native runtime: https://github.com/NVIDIA/NeMo-Speech.cpp
- Voice activity detection: https://github.com/snakers4/silero-vad

The accepted research collection used CREMA-D, RAVDESS, TESS, EmoV-DB and
JL-Corpus for English; Vishlb Hindi SER, Basis Hindi and Rasa Hindi for Hindi;
and Basis Gujarati and Rasa Gujarati for Gujarati. Training and evaluation
roles differ by source. No source recordings are included in this application
package. Rasa source holdouts share voices with Rasa training and must not be
described as unseen-speaker tests. See the result CSVs and study documentation.
''')
    # Ignore caches, runtime data and secrets while retaining the deliberate model bundle.
    with (APP / '.gitignore').open('a') as f:
        f.write('\n.env\n.env.*\n!.env.example\n*.pem\n*.key\n.mplconfig/\n')
    text(APP / '.gitattributes', '*.svg whitespace=-blank-at-eol')
    allowed_dirs = {'src', 'configs', 'tests', 'scripts', 'docs', 'model_bundle', 'results'}
    allowed_files = {'README.md', 'MODEL_NOTICES.md', 'pyproject.toml', 'requirements-lock.txt', '.gitignore', '.gitattributes'}
    def publishable(path):
        if not path.is_file():
            return False
        rel = path.relative_to(STAGE)
        if rel == Path('README.md'):
            return True
        if len(rel.parts) < 2 or rel.parts[0] != 'voxnadi':
            return False
        parts = rel.parts[1:]
        if any(part in {'__pycache__', '.pytest_cache'} or part.endswith('.egg-info') for part in parts):
            return False
        return parts[0] in allowed_dirs or (len(parts) == 1 and parts[0] in allowed_files)
    candidates = [p for p in STAGE.rglob('*') if publishable(p)]
    secret_patterns = [re.compile(r'gh[pousr]_[A-Za-z0-9]{24,}'), re.compile(r'github_pat_[A-Za-z0-9_]{30,}'),
                       re.compile(r'hf_[A-Za-z0-9]{25,}'), re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')]
    forbidden = []
    for path in candidates:
        rel = path.relative_to(STAGE)
        if path.suffix.lower() in {'.wav', '.mp3', '.m4a', '.webm', '.ogg'} or any(x in rel.parts for x in ['sessions', '__pycache__', '.venv311']):
            forbidden.append(str(rel))
        if path.suffix in {'.py', '.json', '.md', '.txt', '.toml', '.js', '.html', '.css', '.yml', '.yaml'}:
            content = path.read_text(errors='replace')
            if any(pattern.search(content) for pattern in secret_patterns):
                forbidden.append(str(rel) + ': credential-shaped content')
    if forbidden:
        raise ValueError('Release allowlist check failed: ' + ', '.join(forbidden))
    inventory = [{'path': str(p.relative_to(STAGE)), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(candidates)]
    text(OUT / 'inventory.json', json.dumps({'files': inventory, 'file_count': len(inventory),
        'bytes': sum(p['bytes'] for p in inventory), 'raw_audio_included': False,
        'secret_pattern_scan': 'passed', 'upstream_weights_included': False}, indent=2))
    archive = OUT / 'VoxNadi_Updated_Application_20261202.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(candidates):
            z.write(path, path.relative_to(STAGE))
    print(json.dumps({'stage': str(STAGE), 'archive': str(archive), 'files': len(inventory), 'zip_bytes': archive.stat().st_size}, indent=2))


if __name__ == '__main__':
    main()
