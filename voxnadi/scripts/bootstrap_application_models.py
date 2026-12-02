"""Restore the release's exact application heads and optionally fetch upstream assets.

Run from a packaged VoxNadi checkout. Training datasets are not required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def confined(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Model bundle path escapes the application root')
    return path


def restore(root, *, check_only=False):
    manifest = json.loads((root / 'model_bundle/manifest.json').read_text())
    checks = []
    for entry in manifest['files']:
        source, target = [confined(root, entry[key]) for key in ('bundle_path', 'runtime_path')]
        if not source.is_file() or digest(source) != entry['sha256']:
            raise ValueError(f'Bundled model asset is missing or changed: {entry["bundle_path"]}')
        if target.exists():
            if digest(target) != entry['sha256']:
                raise ValueError(f'Refusing to replace a different existing asset: {entry["runtime_path"]}')
        elif check_only:
            raise FileNotFoundError(f'Run the restore command first: {entry["runtime_path"]}')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        checks.append({'path': entry['runtime_path'], 'sha256': entry['sha256'], 'verified': True})
    return checks


def fetch_assets(root):
    from huggingface_hub import snapshot_download
    from abi import model_assets
    registry = json.loads((root / 'configs/language_models.json').read_text())
    for kind, files in {
        'xls-r': ['config.json', 'preprocessor_config.json', 'pytorch_model.bin'],
        'emotion2vec': ['model.pt', 'config.yaml', 'configuration.json', 'tokens.txt'],
    }.items():
        pin = registry['encoders'][kind]
        target = confined(root, pin['directory'])
        print(f'Preparing {kind}...', flush=True)
        snapshot_download(pin['repo'], revision=pin['revision'], local_dir=target, allow_patterns=files)
        if digest(target / pin.get('weights_file', 'pytorch_model.bin')) != pin['weights_sha256']:
            raise ValueError(f'Downloaded {kind} encoder checksum differs from the release')
    # The native diarization installer explicitly requires macOS arm64.
    for name in ['wavlm', 'asr', 'native', 'diarization']:
        print(f'Preparing {name}...', flush=True)
        getattr(model_assets, 'prepare_' + name)()


def readiness(root):
    registry = json.loads((root / 'configs/language_models.json').read_text())
    result = {}
    for kind, pin in registry['encoders'].items():
        encoder = confined(root, pin['directory'])
        weights = encoder / pin.get('weights_file', 'pytorch_model.bin')
        configs = ['config.yaml', 'configuration.json', 'tokens.txt'] if kind == 'emotion2vec' else ['config.json', 'preprocessor_config.json']
        result[kind] = weights.is_file() and digest(weights) == pin['weights_sha256'] and all((encoder / name).is_file() for name in configs)
    for name in ['wavlm', 'asr', 'native', 'diarization']:
        path = root / f'data/models/{name}_manifest.json'
        if not path.is_file():
            result[name] = False
            continue
        info = json.loads(path.read_text())
        required = {'asr': ['path'], 'native': ['binary'], 'diarization': ['path', 'binary']}.get(name, [])
        result[name] = all(confined(root, info[key]).exists() for key in required)
        if name == 'wavlm':
            result[name] = result[name] and bool(list((root / 'data/models/huggingface').glob('models--microsoft--wavlm-base-plus/snapshots/*/config.json')))
    result['all_upstream_assets_present'] = all(result.values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Verify restored heads without copying or downloading')
    parser.add_argument('--download-assets', action='store_true', help='Download the pinned upstream encoders, ASR and native diarization assets')
    args = parser.parse_args()
    if args.check_only and args.download_assets:
        parser.error('--check-only and --download-assets cannot be combined')
    root = Path(__file__).resolve().parents[1]
    # Bind model preparation to this checkout rather than a running research workspace.
    os.environ['ABI_ROOT'] = str(root)
    checks = restore(root, check_only=args.check_only)
    if args.download_assets:
        fetch_assets(root)
    state = readiness(root)
    print(json.dumps({'restored_assets': checks, 'upstream_assets': state}, indent=2))
    if not state['all_upstream_assets_present']:
        print('Heads are verified. Complete upstream setup with --download-assets before audio analysis.', flush=True)


if __name__ == '__main__':
    main()
