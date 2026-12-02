from __future__ import annotations
import numpy as np
from .common import config,fingerprint,location,now,read_json,sha256,write_json
from .features import load_cache,manifest
from .evaluation import validate_selection


def verify():
    corpus=manifest();selection=validate_selection(); checks=[]
    def check(name,value):
        checks.append({'name':name,'passed':bool(value)})
        if not value: raise ValueError(f'Verification failed: {name}')
    actors={s:{r['actor_id'] for r in corpus['records'] if r['dataset']=='cremad' and r['split']==s} for s in ('train','validation','test')}
    check('actor counts 64/13/14',[len(v) for v in actors.values()]==[64,13,14])
    check('actor partition disjointness',not(actors['train']&actors['validation'] or actors['train']&actors['test'] or actors['test']&actors['validation']))
    hashes={s:{r['decoded_sha256'] for r in corpus['records'] if r['split']==s} for s in ('train','validation','test','external_test')}
    check('decoded audio disjointness',all(not hashes[a]&hashes[b] for a in hashes for b in hashes if a!=b))
    freeze=read_json(location('artifacts/protocol_freeze.json'))
    check('unchanged frozen training protocol',freeze['config_sha256']==sha256(location('configs/research.json')))
    for kind in ('mfcc','wavlm'):
        features,info=load_cache(kind)
        check(kind+' finite feature cache',bool(np.isfinite(features).all()))
        check(kind+' training cache excludes held-out',all(r['split'] in {'train','validation'} for r in info['records']))
        check(kind+' feature provenance',info['manifest_id']==corpus['manifest_id'])
        arch=next(a for a in selection['architectures'] if a['kind']==kind)
        check(kind+' seeds 42 43 44',sorted(read_json(location('artifacts/runs',r,'run.json'))['seed'] for r in arch['run_ids'])==[42,43,44])
        for run in arch['run_ids']:
            check(run+' required outputs',all(location('artifacts/runs',run,n).is_file() for n in ('best.pt','last.pt','learning_curves.svg','learning_curves.png','history.csv','validation_metrics.json','validation_predictions.csv')))
    evidence={'created_at':now(),'checks':checks,'passed':all(c['passed'] for c in checks),'selection_id':selection['selection_id'],
              'scope':'Actual corpus and saved run integrity; separate tests and session checks provide software and integration evidence.'}
    write_json(location('artifacts/verification/integrity.json'),evidence)
    return evidence
