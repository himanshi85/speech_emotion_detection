"""Complete the fixed study sequentially, honouring the local resource guard."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from local_resource_guard import PROJECT, ResourceGuard, save_json, utc_now

ROOT = PROJECT / 'artifacts/experiments/language-10k-v1'
STATUS = ROOT / 'continuation_status.json'
PYTHON = PROJECT / '.venv311/bin/python'
LOCK = ROOT / '.heavy-job.lock'


def wait_until_idle():
    announced = False
    while True:
        with LOCK.open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if not announced:
                    print('Waiting for the current guarded job to finish before starting the next stage.', flush=True)
                    announced = True
        time.sleep(10)


def run_step(name, arguments, *, self_guarded=False):
    wait_until_idle()
    print(f'Starting {name}', flush=True)
    command = [str(PYTHON), *arguments]
    if self_guarded:
        subprocess.run(command, cwd=PROJECT, check=True)
    else:
        # CPU evaluation and result verification share the same concurrency lock.
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with ResourceGuard('all', name):
                child = subprocess.Popen(command, cwd=PROJECT)
                try:
                    code = child.wait()
                except BaseException:
                    child.send_signal(2)
                    try: child.wait(timeout=15)
                    except subprocess.TimeoutExpired: child.terminate(); child.wait(timeout=15)
                    raise
                if code: raise subprocess.CalledProcessError(code, command)


def main():
    controller_lock = ROOT / '.continuation-controller.lock'
    with controller_lock.open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        steps = [
            ('Hindi guarded WavLM training', ['scripts/safe_train_language_10k.py', 'train', '--language', 'hi'], True),
            ('Gujarati guarded WavLM training', ['scripts/safe_train_language_10k.py', 'train', '--language', 'gu'], True),
            ('Freeze validation selection', ['scripts/train_language_10k.py', 'seal'], False),
            ('English MFCC corpus evaluation', ['scripts/train_language_10k.py', 'evaluate', '--language', 'en', '--model', 'mfcc'], False),
            ('English WavLM corpus evaluation', ['scripts/train_language_10k.py', 'evaluate', '--language', 'en', '--model', 'wavlm'], False),
            ('Hindi MFCC corpus evaluation', ['scripts/train_language_10k.py', 'evaluate', '--language', 'hi', '--model', 'mfcc'], False),
            ('Gujarati MFCC corpus evaluation', ['scripts/train_language_10k.py', 'evaluate', '--language', 'gu', '--model', 'mfcc'], False),
            ('Hindi guarded WavLM corpus evaluation', ['scripts/safe_train_language_10k.py', 'evaluate', '--language', 'hi'], True),
            ('Gujarati guarded WavLM corpus evaluation', ['scripts/safe_train_language_10k.py', 'evaluate', '--language', 'gu'], True),
            ('Reconcile predictions and prepare thesis evidence', ['scripts/summarise_language_10k.py'], False),
        ]
        state = {'started_at': utc_now(), 'status': 'running', 'policy': 'One guarded heavy stage at a time', 'steps': []}
        try:
            for name, arguments, self_guarded in steps:
                state['current_stage'] = name; state['updated_at'] = utc_now(); save_json(STATUS, state)
                run_step(name, arguments, self_guarded=self_guarded)
                state['steps'].append({'name': name, 'completed_at': utc_now()})
                save_json(STATUS, state)
        except BaseException as error:
            state.update(status='stopped', updated_at=utc_now(), error=f'{type(error).__name__}: {error}')
            save_json(STATUS, state)
            raise
        state.update(status='completed', updated_at=utc_now(), next_action='Inspect the generated figures and close the research checkpoint with evidence.')
        save_json(STATUS, state)
        print('All fixed study commands passed; figure review remains.', flush=True)


if __name__ == '__main__': main()
