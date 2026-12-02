"""Reproduce all six heads in an isolated root, then compare measured weights/history."""
import os
import shutil
import tempfile
import torch
from abi.common import location,now,read_json,write_json
from abi.training import train

project=location()
evidence=[]
with tempfile.TemporaryDirectory(prefix='abi-reproduce-') as directory:
    scratch=__import__('pathlib').Path(directory)
    for path in ['configs/research.json','data/manifests/corpus.json']+[f'data/features/{kind}/{name}' for kind in ('mfcc','wavlm') for name in ('development.json','development.npz')]:
        target=scratch/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(project/path,target)
    os.environ['ABI_ROOT']=str(scratch)
    try:
        for kind in ('mfcc','wavlm'):
            for seed in (42,43,44):
                run=train(kind,seed)
                original=read_json(project/'artifacts/runs'/run['run_id']/'run.json')
                a=torch.load(project/'artifacts/runs'/run['run_id']/'best.pt',map_location='cpu',weights_only=True)
                b=torch.load(scratch/'artifacts/runs'/run['run_id']/'best.pt',map_location='cpu',weights_only=True)
                same_weights=all(torch.equal(v,b['model_state'][k]) for k,v in a['model_state'].items())
                same_history=original['history']==run['history']
                row={'run_id':run['run_id'],'best_epoch_equal':original['best_epoch']==run['best_epoch'],
                     'model_weights_bitwise_equal':same_weights,'metric_history_equal':same_history,
                     'normalisation_equal':torch.equal(a['mean'],b['mean']) and torch.equal(a['scale'],b['scale'])}
                evidence.append(row)
                if not all(v for k,v in row.items() if k!='run_id'):raise AssertionError(f'Reproduction mismatch: {row}')
    finally:os.environ['ABI_ROOT']=str(project)
result={'created_at':now(),'passed':True,'runs':evidence,'scope':'Independent head retraining from frozen cached representations; exact weight and history comparison. Encoder extraction is checked separately.'}
write_json(project/'artifacts/verification/reproduced_training.json',result)
print(result,flush=True)
