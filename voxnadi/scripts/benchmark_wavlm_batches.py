"""Measure padding-safe batched encoder execution against unpadded CPU WavLM."""
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from abi.audio import load_audio
from abi.common import now, read_json, sha256, write_json
from abi.features import WavLMFeatures

ROOT=Path('artifacts/experiments/language-10k-v1')


class BatchedEncoder:
    def __init__(self):
        self.reference=WavLMFeatures(local_only=True)
        self.model=self.reference.model
        self.model.feature_projection.to('mps')
        self.model.encoder.to('mps')

    @torch.inference_mode()
    def __call__(self, audios):
        values=[]
        for audio in audios:
            if len(audio)<400: audio=np.pad(audio,(0,400-len(audio)))
            prepared=self.reference.processor(audio,sampling_rate=16000,return_tensors='pt')['input_values']
            # Convolve each unpadded waveform separately, preserving group normalisation.
            convolved=self.model.feature_extractor(prepared).transpose(1,2)
            projected=self.model.feature_projection(convolved.to('mps'))[0][0]
            values.append(projected)
        lengths=[len(v) for v in values]
        padded=pad_sequence(values,batch_first=True)
        mask=torch.arange(padded.shape[1],device='mps')[None,:]<torch.tensor(lengths,device='mps')[:,None]
        hidden=self.model.encoder(padded,attention_mask=mask).last_hidden_state
        return np.stack([hidden[i,:length].mean(0).cpu().numpy() for i,length in enumerate(lengths)])


def main():
    torch.set_num_threads(2)
    receipt=read_json(ROOT/'features/mps_backend.json')
    lookup={r['clip_id']:r for r in read_json(ROOT/'verified_manifest.json')['records']}
    rows=[lookup[c['clip_id']] for c in receipt['checks']]
    audios=[load_audio(Path(r['audio_path']))[0] for r in rows]
    cpu=WavLMFeatures(local_only=True);torch.set_num_threads(2)
    started=time.perf_counter();reference=np.stack([cpu(a) for a in audios]);cpu_seconds=time.perf_counter()-started
    del cpu
    batched=BatchedEncoder();torch.set_num_threads(2)
    checks=[]
    for repeat in range(2):
        started=time.perf_counter();values=batched(audios);seconds=time.perf_counter()-started
        checks.append({'repeat':repeat,'seconds':seconds,'maximum_absolute_difference':float(np.abs(reference-values).max()),'agreement':bool(np.allclose(reference,values,atol=1e-4,rtol=1e-3))})
        print(checks[-1],flush=True)
    doc={'verified_at':now(),'source_sha256':sha256(Path(__file__)),'samples':len(rows),'clip_ids':[r['clip_id'] for r in rows],'cpu_seconds':cpu_seconds,'checks':checks,'numerical_agreement':all(c['agreement'] for c in checks),'faster_than_cpu':checks[-1]['seconds']<cpu_seconds,'conv_device':'cpu','encoder_device':'mps','dtype':'float32','pooling':'unpadded_mean','note':'Convolution is applied to each unpadded waveform; encoder padding is masked and excluded from temporal pooling.'}
    write_json(ROOT/'features/batched_mps_benchmark.json',doc)
    print(doc,flush=True)


if __name__=='__main__': main()
