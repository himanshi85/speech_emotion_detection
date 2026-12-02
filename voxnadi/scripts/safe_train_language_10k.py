"""Continue one local training job with bounded GPU batches and resource monitoring."""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
from pathlib import Path
import sys

from local_resource_guard import EVIDENCE, POLICY, POLICY_PATH, PROJECT, ResourceGuard, reasons, save_json, snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'train', 'evaluate'))
    parser.add_argument('--language', choices=('hi', 'gu'))
    args = parser.parse_args()
    if args.command == 'check':
        sample = snapshot()
        result = {'snapshot': sample, 'launch_blockers': reasons(sample, startup=True), 'policy': POLICY}
        save_json(EVIDENCE / 'latest_check.json', result)
        print(json.dumps(result, indent=2)); return
    if not args.language: parser.error('--language is required')
    lock_path = PROJECT / 'artifacts/experiments/language-10k-v1/.heavy-job.lock'
    with lock_path.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ResourceGuard(args.language, args.command) as guard:
            import numpy as np
            import torch
            import train_language_10k_batched as batched
            from abi.common import sha256
            from bucketed_wavlm import encode, cpu_reference, prepare_projection_on_cpu
            receipt_path = batched.ROOT / 'features/bucketed_verification.json'
            receipt = json.loads(receipt_path.read_text())
            bucket_source = PROJECT / 'scripts/bucketed_wavlm.py'
            if not receipt['passed'] or receipt['source_sha256'] != sha256(bucket_source):
                raise RuntimeError('Verify the bounded GPU feature path before training')
            original_init = batched.BatchedEncoder.__init__

            def initialise(encoder):
                original_init(encoder)
                prepare_projection_on_cpu(encoder)

            torch.mps.set_per_process_memory_fraction(POLICY['mps_recommended_memory_fraction'])

            def bounded(encoder, audios):
                results = []
                index = 0
                while index < len(audios):
                    size = (POLICY['long_audio_microbatch_size'] if len(audios[index]) / 16000 > POLICY['long_audio_seconds']
                            else POLICY['feature_microbatch_size'])
                    group = audios[index:index + size]
                    retry_individually = False
                    try:
                        values = encode(encoder, group)
                    except RuntimeError as error:
                        if 'out of memory' not in str(error).lower(): raise
                        retry_individually = True
                    # Leave the exception scope before reclaiming its tensors.
                    if retry_individually:
                        gc.collect(); torch.mps.empty_cache()
                        individual = []
                        for audio in group:
                            cpu_fallback = False
                            try:
                                value = encode(encoder, [audio])
                            except RuntimeError as error:
                                if 'out of memory' not in str(error).lower(): raise
                                cpu_fallback = True
                            if cpu_fallback:
                                gc.collect(); torch.mps.empty_cache()
                                value = cpu_reference(encoder, audio)
                                with (guard.folder / 'cpu_fallbacks.jsonl').open('a') as stream:
                                    stream.write(json.dumps({'audio_seconds': len(audio)/16000,
                                                            'reason': 'GPU allocation cap; computed unpadded CPU reference'}) + '\n')
                            individual.append(value)
                        values = np.concatenate(individual)
                    results.append(values)
                    del values
                    torch.mps.empty_cache()
                    save_json(guard.folder / 'gpu_memory.json', {
                        'allocated_bytes': torch.mps.current_allocated_memory(),
                        'driver_allocated_bytes': torch.mps.driver_allocated_memory(),
                        'recommended_maximum_bytes': torch.mps.recommended_max_memory(),
                        'allocator_fraction': POLICY['mps_recommended_memory_fraction'],
                        'microbatch_recordings': len(group)})
                    index += len(group)
                return np.concatenate(results)

            batched.BatchedEncoder.__init__ = initialise
            batched.BatchedEncoder.__call__ = bounded
            batched.reference.SOURCE_FILES = (*batched.reference.SOURCE_FILES, Path(__file__), POLICY_PATH,
                                               PROJECT / 'scripts/local_resource_guard.py', bucket_source, receipt_path)
            save_json(guard.folder / 'execution.json', {'script_sha256': sha256(Path(__file__)),
                      'resource_policy_sha256': sha256(POLICY_PATH), 'language': args.language,
                      'stage': args.command, 'feature_math': 'Unchanged frozen encoder, masked padding and valid-frame mean'})
            sys.argv = [str(Path(batched.__file__)), args.command, '--language', args.language]
            batched.main()


if __name__ == '__main__': main()
