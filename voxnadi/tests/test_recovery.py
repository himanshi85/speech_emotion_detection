import copy
import numpy as np
import pytest
import torch
from abi import training,features
from abi.common import fingerprint,write_json


def test_resume_after_checkpoint_commit_is_identical(isolated,monkeypatch):
    rng=np.random.default_rng(7);x=rng.normal(size=(40,80)).astype(np.float32)
    rows=[{'clip_id':f'fixture{i}','speaker_id':f'actor{i//4}','label':('neutral','happy','sad','angry')[i%4],
           'split':'train' if i<32 else 'validation'} for i in range(40)]
    info={'records':rows,'manifest_id':'synthetic-unit-test','split_id':'synthetic-unit-test','definition_id':'mfcc-fixture','definition':{}}
    monkeypatch.setattr(training,'load_cache',lambda kind:(x,info))
    monkeypatch.setattr(training,'learning_curves',lambda *args:None)
    monkeypatch.setattr(training,'confusion_figure',lambda *args:None)
    original_config=(isolated/'configs/research.json').read_text()
    def use(folder):
        (folder/'configs').mkdir(parents=True)
        (folder/'configs/research.json').write_text(original_config)
        monkeypatch.setenv('ABI_ROOT',str(folder))
    use(isolated/'reference');reference=training.train('mfcc',42,max_epochs=4)
    reference_weights=torch.load(isolated/'reference/artifacts/runs'/reference['run_id']/'last.pt',weights_only=True)
    use(isolated/'resumed');real_save=training.save_weights
    def interrupted(path,data):
        real_save(path,data)
        if path.name=='last.pt' and data['epoch']==2:raise KeyboardInterrupt('simulated checkpoint boundary interruption')
    monkeypatch.setattr(training,'save_weights',interrupted)
    with pytest.raises(KeyboardInterrupt):training.train('mfcc',42,max_epochs=4)
    monkeypatch.setattr(training,'save_weights',real_save)
    resumed=training.train('mfcc',42,resume=True,max_epochs=4)
    resumed_weights=torch.load(isolated/'resumed/artifacts/runs'/resumed['run_id']/'last.pt',weights_only=True)
    assert reference['history']==resumed['history']
    for key,value in reference_weights['model_state'].items():assert torch.equal(value,resumed_weights['model_state'][key])
    assert torch.equal(reference_weights['loader_rng'],resumed_weights['loader_rng'])
    assert torch.equal(reference_weights['torch_rng'],resumed_weights['torch_rng'])


def cache_fixture(path,split='train'):
    row={'clip_id':'fixture','split':split,'label':'neutral','speaker_id':'actor1','decoded_sha256':'synthetic'}
    corpus={'records':[row],'split_id':'fixture'};corpus['manifest_id']=fingerprint(corpus)
    definition={'kind':'mfcc'}
    info={'manifest_id':corpus['manifest_id'],'definition':definition,'definition_id':fingerprint(definition),
          'matrix_path':'data/features/mfcc/development.npz','records':[dict(row)]}
    write_json(path/'data/manifests/corpus.json',corpus)
    write_json(path/'data/features/mfcc/development.json',info)
    np.savez_compressed(path/'data/features/mfcc/development.npz',features=np.ones((1,80)),clip_ids=np.array(['fixture']))
    return corpus,info


def test_training_cache_rejects_partition_metadata_corruption(isolated):
    corpus,info=cache_fixture(isolated)
    assert features.load_cache('mfcc')[0].shape==(1,80)
    info['records'][0]['split']='validation'
    write_json(isolated/'data/features/mfcc/development.json',info)
    with pytest.raises(ValueError,match='frozen corpus'):features.load_cache('mfcc')


def test_manifest_tampering_and_nonfinite_features_are_rejected(isolated):
    corpus,info=cache_fixture(isolated)
    np.savez_compressed(isolated/'data/features/mfcc/development.npz',features=np.full((1,80),np.nan),clip_ids=np.array(['fixture']))
    with pytest.raises(ValueError,match='invalid'):features.load_cache('mfcc')
    corpus['records'][0]['label']='angry'
    write_json(isolated/'data/manifests/corpus.json',corpus)
    with pytest.raises(ValueError,match='checksum changed'):features.manifest()


def test_heldout_feature_access_is_gated(isolated):
    corpus,info=cache_fixture(isolated,split='test')
    write_json(isolated/'data/features/mfcc/heldout.json',info)
    with pytest.raises(ValueError,match='frozen model selection'):features.load_cache('mfcc',heldout=True)
    with pytest.raises(ValueError,match='frozen model selection'):features.prepare('mfcc',heldout=True)
