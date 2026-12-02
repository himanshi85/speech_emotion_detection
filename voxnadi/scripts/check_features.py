"""Verify acquired bytes and recompute representative frozen features without retraining."""
import numpy as np
from abi.audio import load_audio
from abi.common import location,now,sha256,write_json
from abi.features import WavLMFeatures,load_cache,manifest,mfcc_features
from abi.figures import audio_example

corpus=manifest()
for row in corpus['records']:
    if sha256(location(row['path']))!=row['sha256']:
        raise ValueError('Acquired audio checksum changed: '+row['clip_id'])
encoder=WavLMFeatures(local_only=True)
checks=[]
for heldout in (False,True):
    for kind in ('mfcc','wavlm'):
        values,info=load_cache(kind,heldout)
        partitions=sorted({row['split'] for row in info['records']})
        for split in partitions:
            index=next(i for i,r in enumerate(info['records']) if r['split']==split)
            row=info['records'][index];audio,_=load_audio(location(row['path']))
            fresh=encoder(audio) if kind=='wavlm' else mfcc_features(audio)
            delta=float(np.max(np.abs(fresh-values[index])))
            if not np.allclose(fresh,values[index],rtol=1e-5,atol=1e-5):
                raise ValueError(f'{kind} cached extraction changed for {row["clip_id"]}: {delta}')
            checks.append({'kind':kind,'split':split,'clip_id':row['clip_id'],'max_absolute_difference':delta,'passed':True})
            if kind=='mfcc' and split=='train':
                audio_example(audio,row['clip_id'],location('artifacts/datasets/audio_example'))
result={'created_at':now(),'passed':True,'original_file_checksums_verified':len(corpus['records']),
        'feature_recomputations':checks,'scope':'All audited source file SHA-256 values verified; one representative vector per partition and feature definition recomputed from source audio.'}
write_json(location('artifacts/verification/features.json'),result)
print(result,flush=True)
