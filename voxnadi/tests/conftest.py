import json
from pathlib import Path
import pytest


@pytest.fixture
def isolated(tmp_path,monkeypatch):
    original=Path(__file__).resolve().parents[1]
    (tmp_path/'configs').mkdir()
    (tmp_path/'configs/research.json').write_text((original/'configs/research.json').read_text())
    for name in ('language_models.json', 'language_preview.json'):
        if (original/'configs'/name).exists():
            (tmp_path/'configs'/name).write_text((original/'configs'/name).read_text())
    monkeypatch.setenv('ABI_ROOT',str(tmp_path))
    return tmp_path


@pytest.fixture
def analysis_result():
    from abi.analytics import conversation_metrics
    return {'schema_version':1,'created_at':'2026-11-02T00:00:00Z','sample_rate':16000,'language':'en','duration_samples':32000,
            'input_sha256':'test-fixture','speech':[],'speakers':[],'emotions':[],'acoustics':None,'transcript':None,'waveform':[],
            'metrics':conversation_metrics(32000,[],[],[]),'warnings':[],'stage_status':{'vad':'completed'},'model_manifest':{},
            'timing':{'total_seconds':.01,'real_time_factor':.005,'scope':'unit test fixture'},'gaps':[],'status':'completed','provisional':False}
