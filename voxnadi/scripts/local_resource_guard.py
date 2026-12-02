"""Read macOS resource pressure without loading ML libraries."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading

PROJECT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT / 'configs/local_training_resources.json'
POLICY = json.loads(POLICY_PATH.read_text())
EVIDENCE = PROJECT / 'artifacts/experiments/language-10k-v1/resources'
GIB = 1024 ** 3


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def command(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=8).stdout.strip()


def snapshot():
    total = int(command('sysctl', '-n', 'hw.memsize'))
    pressure = int(command('sysctl', '-n', 'kern.memorystatus_vm_pressure_level'))
    swap = command('sysctl', '-n', 'vm.swapusage')
    match = re.search(r'used\s*=\s*([\d.]+)([MG])', swap)
    if not match: raise ValueError('Unable to read swap usage')
    swap_bytes = float(match[1]) * (1024 ** (2 if match[2] == 'M' else 3))
    free = command('memory_pressure', '-Q')
    match = re.search(r'System-wide memory free percentage:\s*(\d+)%', free)
    if not match: raise ValueError('Unable to read memory availability indicator')
    jobs = []
    processes = command('ps', '-axo', 'pid=,rss=,%cpu=,etime=,command=')
    for line in processes.splitlines():
        fields = line.strip().split(None, 4)
        if len(fields) != 5: continue
        pid, rss, cpu, elapsed, argv = fields
        if (' scripts/train_language_10k' in argv or ' scripts/safe_train_language_10k.py ' in argv) and ' -c ' not in argv:
            jobs.append({'pid': int(pid), 'resident_bytes': int(rss) * 1024,
                         'cpu_percentage': float(cpu), 'elapsed': elapsed,
                         'script': argv.split(' scripts/', 1)[1]})
    return {'recorded_at': utc_now(), 'ram_bytes': total, 'pressure_level': pressure,
            'pressure_label': {1: 'normal', 2: 'warning', 4: 'critical'}.get(pressure, 'unknown'),
            'memory_free_percentage_indicator': int(match[1]), 'swap_used_bytes': int(swap_bytes),
            'disk_free_bytes': shutil.disk_usage(PROJECT).free, 'training_jobs': jobs}


def reasons(sample, *, startup=False, initial_swap=None, warning_samples=0):
    limits = POLICY
    problems = []
    if sample['pressure_level'] not in (1, 2, 4): problems.append('unknown_memory_pressure')
    if sample['pressure_level'] == 4: problems.append('critical_memory_pressure')
    if sample['pressure_level'] == 2 and (startup or warning_samples >= limits['consecutive_warning_samples_before_stop']):
        problems.append('memory_pressure_warning')
    if sample['memory_free_percentage_indicator'] < limits['minimum_memory_free_percentage']:
        problems.append('low_memory_availability_indicator')
    disk_limit = limits['minimum_start_disk_gib'] if startup else limits['minimum_running_disk_gib']
    if sample['disk_free_bytes'] < disk_limit * GIB: problems.append('disk_reserve_reached')
    swap_limit = limits['maximum_start_swap_gib'] if startup else limits['maximum_running_swap_gib']
    if sample['swap_used_bytes'] > swap_limit * GIB: problems.append('swap_limit_reached')
    if initial_swap is not None and sample['swap_used_bytes'] - initial_swap > limits['maximum_swap_growth_gib'] * GIB:
        problems.append('swap_growth_limit_reached')
    if startup and any(job['pid'] != os.getpid() for job in sample['training_jobs']):
        problems.append('another_heavy_job_is_running')
    return problems


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


class ResourceGuard:
    def __init__(self, language, stage):
        self.language, self.stage = language, stage
        self.initial = snapshot()
        self.folder = EVIDENCE / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        self.folder.mkdir(parents=True)
        self.stop = threading.Event()
        self.thread = None
        self.failure = None
        self.warning_samples = 0
        self.log(self.initial)
        problems = reasons(self.initial, startup=True)
        save_json(self.folder / 'start.json', {'language': language, 'stage': stage, 'policy': POLICY,
                                              'snapshot': self.initial, 'problems': problems})
        if problems: raise RuntimeError('Resource check prevents launch: ' + ', '.join(problems))

    def log(self, sample):
        with (self.folder / 'samples.jsonl').open('a') as stream:
            stream.write(json.dumps(sample) + '\n')

    def watch(self):
        while not self.stop.wait(POLICY['sample_interval_seconds']):
            try:
                sample = snapshot()
                self.warning_samples = self.warning_samples + 1 if sample['pressure_level'] == 2 else 0
                self.log(sample)
                problems = reasons(sample, initial_swap=self.initial['swap_used_bytes'], warning_samples=self.warning_samples)
                if not problems: continue
                self.failure = {'at': utc_now(), 'reasons': problems, 'snapshot': sample}
            except Exception as error:
                self.failure = {'at': utc_now(), 'reasons': ['resource_monitor_unavailable'], 'error': str(error)}
            save_json(self.folder / 'stopped_for_resources.json', self.failure)
            print('Resource guard stopping safely: ' + ', '.join(self.failure['reasons']), flush=True)
            os.kill(os.getpid(), signal.SIGINT)
            return

    def __enter__(self):
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, value, traceback):
        self.stop.set()
        if self.thread: self.thread.join(timeout=10)
        try: final = snapshot(); self.log(final)
        except Exception as error: final = {'error': str(error)}
        save_json(self.folder / 'finish.json', {'finished_at': utc_now(), 'completed': kind is None,
                                               'resource_stop': self.failure,
                                               'exception': None if kind is None else {'type': kind.__name__, 'message': str(value)[:2400]},
                                               'final_snapshot': final})
