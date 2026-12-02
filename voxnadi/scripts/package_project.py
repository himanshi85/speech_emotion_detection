"""Create a reviewable source/results archive without raw audio or large encoders."""
import hashlib
import json
import zipfile
from abi.common import location,now,read_json,sha256,write_json

base=location();selected=set()
for name in ('README.md','AGENTS.md','pyproject.toml','requirements-lock.txt','.gitignore'):
    selected.add(base/name)
patterns=['src/abi/**/*.py','src/abi/web/*','tests/*.py','scripts/*.py','configs/*.json','docs/*.md',
          'data/manifests/*.json','data/sources/*','data/models/*_manifest.json','data/pilot/registry.json',
          'artifacts/runs/**/*','artifacts/evaluations/**/*','artifacts/datasets/**/*','artifacts/thesis/**/*',
          'artifacts/verification/**/*','artifacts/checkpoints.json','artifacts/protocol_freeze.json',
          'artifacts/selection.json','artifacts/validation_comparison.csv','artifacts/project_status.json']
for kind in ('mfcc','wavlm'):
    patterns.extend(f'data/features/{kind}/{part}.{suffix}' for part in ('development','heldout') for suffix in ('json','npz'))
extension = 'artifacts/experiments/hindi-emotion-v1'
patterns.extend(f'{extension}/{path}' for path in (
    'configs/research.json', 'data/manifests/*.json', 'data/models/wavlm_manifest.json',
    'data/features/*/*.json', 'data/features/*/*.npz',
    'artifacts/checkpoints.json', 'artifacts/selection.json', 'artifacts/validation_comparison.csv',
    'artifacts/datasets/*', 'artifacts/runs/**/*', 'artifacts/evaluations/**/*', 'artifacts/verification/*',
))
# Basis permits distribution of learned models and results. Keep source audio,
# source-derived feature matrices and per-record manifests in the local workspace.
gujarati = 'artifacts/experiments/gujarati-emotion-v1'
patterns.extend(f'{gujarati}/{path}' for path in (
    'configs/research.json', 'artifacts/datasets/audit.json', 'artifacts/selection.json',
    'artifacts/validation_comparison.csv', 'artifacts/verification/reproduced_training.json',
    'artifacts/verification/summary.json', 'artifacts/runs/*/run.json', 'artifacts/runs/*/best.pt',
    'artifacts/runs/*/last.pt', 'artifacts/runs/*/history.csv',
    'artifacts/runs/*/learning_curves.*', 'artifacts/runs/*/validation_confusion*.*',
    'artifacts/runs/*/validation_metrics.json', 'artifacts/evaluations/latest.json',
    'artifacts/evaluations/*/aggregate.csv', 'artifacts/evaluations/*/evaluation.json',
    'artifacts/evaluations/*/neutral_baseline.json',
    'artifacts/evaluations/*/*/test/metrics.json', 'artifacts/evaluations/*/*/test/confusion*.*',
))
matrix = 'artifacts/experiments/weighting-matrix-v1'
patterns.extend(f'{matrix}/{path}' for path in (
    'plan.json', 'seal.json', 'evaluation.json', 'verification.json', '*.csv',
    'figures/**/*', '*/*/configs/research.json', '*/*/artifacts/runs/*/run.json',
    '*/*/artifacts/runs/*/best.pt', '*/*/artifacts/runs/*/history.csv',
    '*/*/artifacts/runs/*/learning_curves.*',
))
demo=read_json(base/'artifacts/verification/browser_analysis.json')['session_id']
patterns.append(f'artifacts/sessions/{demo}/*')
microphone=read_json(base/'artifacts/verification/microphone_acceptance.json',{})
if microphone.get('recording_path_passed'):
    patterns.append(f"artifacts/sessions/{microphone['audio_session_id']}/timeline.*")
for pattern in patterns:
    for path in base.glob(pattern):
        if path.is_file() and path.suffix.lower() not in {'.wav','.mp3','.flac','.pyc','.zip'} and '__pycache__' not in path.parts and path.name!='reproducibility_manifest.json':
            selected.add(path)
payloads={p.relative_to(base).as_posix():p.read_bytes() for p in sorted(selected)}
manifest={'created_at':now(),'selection_id':read_json(base/'artifacts/selection.json')['selection_id'],
          'scope':'Source, protocol, English and Hindi benchmark features, trained heads, and aggregate evidence from all three studies and the class-weight comparison. Gujarati source materials, raw audio, private session audio, virtual environments, native binaries and large pretrained weights are excluded.',
          'files':[{'path':name,'bytes':len(value),'sha256':hashlib.sha256(value).hexdigest()} for name,value in payloads.items()]}
manifest_path=base/'artifacts/thesis/reproducibility_manifest.json';write_json(manifest_path,manifest)
payloads['artifacts/thesis/reproducibility_manifest.json']=manifest_path.read_bytes()
archive=base/'Audio_Behaviour_Intelligence_Implementation.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for name,value in payloads.items():z.writestr('Audio_Behaviour_Intelligence/'+name,value)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert any(n.endswith('/src/abi/web/index.html') for n in z.namelist())
digest=sha256(archive)
archive.with_suffix('.zip.sha256').write_text(f'{digest}  {archive.name}\n')
print({'archive':str(archive),'files':len(payloads),'bytes':archive.stat().st_size,'sha256':digest})
