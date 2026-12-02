"""Exercise upload, latest-model analysis, playback and exports on supplied audio.

Start the local server first. This is a functional check, not an accuracy study.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--english', type=Path)
    parser.add_argument('--hindi', type=Path)
    parser.add_argument('--gujarati', type=Path)
    parser.add_argument('--base', default='http://127.0.0.1:8000')
    parser.add_argument('--output', type=Path, default=Path('artifacts/language_application_smoke.json'))
    args = parser.parse_args()
    if not any((args.english, args.hindi, args.gujarati)):
        parser.error('Supply at least one recording with --english, --hindi or --gujarati')
    base = args.base.rstrip('/')
    registry = json.loads((Path(__file__).resolve().parents[1] / 'configs/language_models.json').read_text())

    def request(path, data=None, method='GET', headers=None):
        req = urllib.request.Request(base + path, data=data, method=method, headers=headers or {})
        with urllib.request.urlopen(req, timeout=30) as response:
            return response.read()

    def post(path, value):
        return json.loads(request(path, json.dumps(value).encode(), 'POST', {'Content-Type': 'application/json'}))

    report = {'scope': 'Functional analysis on supplied existing audio; not independent accuracy', 'checks': []}
    for language, path in [('en', args.english), ('hi', args.hindi), ('gu', args.gujarati)]:
        if path is None:
            continue
        audio = path.read_bytes()
        session = post('/api/sessions', {'name': f'{language.upper()} · latest model verification', 'language': language})
        assert session['model_profile'] == 'language-updated-v1', session
        sid = session['id']; route = f'/api/sessions/{sid}'
        request(route + '/audio', audio, 'PUT', {'Content-Type': 'application/octet-stream', 'X-Filename': path.name})
        post(route + '/analyse', {})
        deadline = time.monotonic() + 600
        while True:
            state = json.loads(request(route))
            if state['status'] in {'completed', 'completed_with_warnings'}:
                break
            if state['status'] in {'failed', 'interrupted', 'error'}:
                raise RuntimeError(state)
            if time.monotonic() > deadline:
                raise TimeoutError(f'{language}: {state}')
            time.sleep(1)
        result = json.loads(request(route + '/result'))
        selected = result['model_manifest']['ser_selection']
        assert result['model_profile'] == registry['profile']
        assert selected['language'] == language
        assert selected['checkpoint_sha256'] == registry['languages'][language]['checkpoint_sha256']
        assert all(value == 'completed' for value in result['stage_status'].values()), result['warnings']
        scored = [r for r in result['emotions'] if r['eligible'] and r.get('scores')]
        assert scored, 'This audio has no eligible scored speech windows; supply a longer clear recording'
        assert request(route + '/audio'), 'Saved audio playback unavailable'
        exported = json.loads(request(route + '/export/json'))
        assert exported['analysis']['metrics'] == result['metrics']
        assert exported['analysis']['model_manifest']['ser_selection'] == selected
        csv = request(route + '/export/csv').decode()
        assert registry['profile'] in csv and selected['checkpoint_sha256'] in csv
        html = request(route + '/export/report').decode()
        assert registry['profile'] in html and selected['checkpoint_sha256'] in html
        for stem in result.get('figures', {}).values():
            if stem:
                for extension in ['.svg', '.png']:
                    artifact = stem.removeprefix('artifacts/')
                    assert request('/api/artifacts/' + artifact + extension)
        check = {'language': language, 'source_audio_sha256': hashlib.sha256(audio).hexdigest(),
                 'session_id': sid, 'url': base + '/#analyse?session=' + sid,
                 'checkpoint_sha256': selected['checkpoint_sha256'], 'family': selected['family'],
                 'profile': result['model_profile'], 'stages': result['stage_status'], 'scored_emotion_windows': len(scored),
                 'whole_clip': result.get('whole_clip_emotion'), 'processing_seconds': result['timing']['total_seconds'],
                 'playback_and_exports_verified': True, 'warnings': result['warnings']}
        report['checks'].append(check)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
        print(f'{language}: {selected["family"]}; all stages, saved playback and exports passed', flush=True)
    report['passed'] = True
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
