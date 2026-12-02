"""Check bounded GPU extraction against CPU, including the longest new audio."""
from pathlib import Path
import gc

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from abi.audio import load_audio
from abi.common import now, read_json, sha256, write_json
from abi.features import WavLMFeatures
from benchmark_wavlm_batches import BatchedEncoder
from bucketed_wavlm import encode, prepare_projection_on_cpu
from local_resource_guard import POLICY, PROJECT, ResourceGuard

ROOT = PROJECT / 'artifacts/experiments/language-10k-v1'


def main():
    import fcntl
    with (ROOT / '.heavy-job.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ResourceGuard('all', 'bucketed_cpu_gpu_check'):
            torch.set_num_threads(2)
            torch.mps.set_per_process_memory_fraction(POLICY['mps_recommended_memory_fraction'])
            inventory = read_json(ROOT / 'verified_manifest.json')['records']
            lookup = {r['clip_id']: r for r in inventory}
            previous = read_json(ROOT / 'features/batched_mps_benchmark.json')
            rows = [lookup[c] for c in previous['clip_ids']]
            for language in ('en', 'hi', 'gu'):
                row = max((r for r in inventory if r['language'] == language and r.get('origin') == 'new'),
                          key=lambda r: r['duration_seconds'])
                if row not in rows: rows.append(row)
            audios = [load_audio(PROJECT / r['audio_path'])[0] for r in rows]
            cpu = WavLMFeatures(local_only=True); torch.set_num_threads(2)
            expected = [cpu(a) for a in audios]
            del cpu; gc.collect()
            extractor = BatchedEncoder(); torch.set_num_threads(2)
            prepare_projection_on_cpu(extractor)
            checks = []
            for index in range(0, len(rows), 2):
                group = list(range(index, min(index+2, len(rows))))
                if any(len(audios[i])/16000 > 18 for i in group): groups = [[i] for i in group]
                else: groups = [group]
                for indexes in groups:
                    actual = encode(extractor, [audios[i] for i in indexes])
                    for i, value in zip(indexes, actual):
                        checks.append({'clip_id': rows[i]['clip_id'], 'duration_seconds': len(audios[i])/16000,
                            'backend': 'cpu_reference' if len(audios[i])/16000 > POLICY['long_audio_seconds'] else 'bounded_gpu',
                            'maximum_absolute_difference': float(np.abs(expected[i]-value).max()),
                            'passed': bool(np.allclose(expected[i],value,atol=1e-4,rtol=1e-3))})
                    torch.mps.empty_cache()
                    print({'clips_checked':len(checks),'driver_bytes':torch.mps.driver_allocated_memory()},flush=True)
            report={'verified_at':now(),'passed':all(c['passed'] for c in checks),'samples':len(checks),'checks':checks,
                    'allocator_fraction':POLICY['mps_recommended_memory_fraction'],
                    'final_gpu_driver_bytes':torch.mps.driver_allocated_memory(),
                    'source_sha256':sha256(PROJECT/'scripts/bucketed_wavlm.py'),
                    'check_script_sha256':sha256(Path(__file__)),
                    'method':'Unpadded CPU convolution and frame projection; power-of-two GPU frame buckets with attention masking and valid-frame mean; full CPU reference for recordings over 18 seconds'}
            write_json(ROOT/'features/bucketed_verification.json',report)
            if not report['passed']:raise ValueError('Bucketed features differ from the CPU reference')
            print(report,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
