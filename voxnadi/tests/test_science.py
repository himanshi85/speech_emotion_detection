import numpy as np
import pytest
from abi.analytics import union,intersect,subtract,measure,overlap_intervals,attribute,conversation_metrics,smooth_emotions,emotion_distribution
from abi.training import fit_statistics
from abi.datasets import make_actor_split
from abi.scoring import diarization_error,event_f1,transcript_error,score_emotions,annotation_agreement


def segment(a,b,speaker='A',emotion=None):
    return {'start_sample':a,'end_sample':b,'speaker_id':speaker,'emotion':emotion}


def test_interval_union_overlap_and_missing():
    assert union([(20,40),(0,30),(40,50)])==[(0,50)]
    assert intersect([(0,10),(20,50)],[(5,30)])==[(5,10),(20,30)]
    assert subtract([(0,100)],[(20,40),(35,60)])==[(0,20),(60,100)]
    assert overlap_intervals({'A':[(0,30),(20,40)],'B':[(25,50)]})==[(25,40)]


def test_actor_split_stable_disjoint(isolated):
    ids=[str(i) for i in range(91)]
    split=make_actor_split(ids)
    assert split==make_actor_split(list(reversed(ids)))
    # File stores the exact actor assignment and its reproducible identifier.
    assignments=split['assignments']
    assert sorted(list(assignments.values()).count(v) for v in ('train','validation','test'))==[13,14,64]
    assert len(assignments)==91


def test_training_statistics_ignore_validation_and_test():
    x=np.arange(48,dtype=np.float32).reshape(8,6);y=np.array([0,1,2,3,0,1,2,3]);mask=np.array([True]*4+[False]*4)
    a=fit_statistics(x,y,mask);x[~mask]=1e9;y[~mask]=0;b=fit_statistics(x,y,mask)
    assert all(np.array_equal(u,v) for u,v in zip(a,b))
    assert np.array_equal(a[2],np.ones(4))


def test_attribution_rejects_overlap_and_turn_change():
    assert attribute(0,100,[segment(0,100)])=='A'
    assert attribute(0,100,[segment(0,80),segment(80,100,'B')]) is None
    assert attribute(0,100,[segment(0,100),segment(40,60,'B')]) is None


def test_smoothing_is_causal_and_separate_by_speaker():
    windows=[{**segment(0,100,'A'),'eligible':True,'scores':[1,0,0,0]},
             {**segment(50,150,'B'),'eligible':True,'scores':[0,1,0,0]},
             {**segment(100,200,'A'),'eligible':True,'scores':[0,0,0,1]}]
    result=smooth_emotions(windows,alpha=.6)
    assert result[0]['scores']==[1,0,0,0]
    assert result[1]['scores']==[0,1,0,0]
    assert np.allclose(result[2]['scores'],[.4,0,0,.6])
    assert result[:2]==smooth_emotions(windows[:2],alpha=.6)


def test_smoothing_resets_after_ambiguous_attribution_and_audio_gap():
    first={**segment(0,16000),'eligible':True,'scores':[1,0,0,0]}
    uncertain={**segment(16000,24000,None),'eligible':False,'scores':None}
    last={**segment(24000,48000),'eligible':True,'scores':[0,0,0,1]}
    assert smooth_emotions([first,uncertain,last])[-1]['scores']==[0,0,0,1]
    assert smooth_emotions([first,last],gaps=[(16000,20000)])[-1]['scores']==[0,0,0,1]


def test_pitch_and_energy_have_checked_physical_signal_values():
    from abi.analytics import acoustics
    t=np.arange(16000)/16000
    value=acoustics((.2*np.sin(2*np.pi*220*t)).astype(np.float32),[(0,16000)])
    assert value['pitch_median_hz']==pytest.approx(220,abs=3)
    assert np.median([r['dbfs'] for r in value['trace']])==pytest.approx(20*np.log10(.2/np.sqrt(2)),abs=.15)
    silence=acoustics(np.zeros(16000,dtype=np.float32),[])
    assert silence['pitch_median_hz'] is None
    assert silence['voiced_coverage']==0


def test_emotion_duration_does_not_double_count_windows():
    windows=[{**segment(0,16000),'eligible':True,'scores':[1,0,0,0]},
             {**segment(8000,24000),'eligible':True,'scores':[1,0,0,0]}]
    result=emotion_distribution(windows,[(0,32000)])
    assert result['covered_seconds']==1.5
    assert result['seconds_by_label']['neutral']==1.5
    assert result['uncovered_seconds']==.5


def test_metrics_use_valid_time_and_summed_speaker_time():
    speakers=[segment(0,32000),segment(16000,48000,'B')]
    result=conversation_metrics(64000,[segment(0,48000)],speakers,[],gaps=[(32000,40000)])
    assert result['valid_seconds']==3.5
    assert result['speech_seconds']==2.5
    assert result['overlap_seconds']==1.
    assert sum(s['speaking_share'] for s in result['speakers'])==pytest.approx(1.)
    assert result['missing_seconds']==.5


def test_pause_does_not_include_another_speaker_turn():
    speakers=[segment(0,16000),segment(32000,48000),segment(16000,32000,'B')]
    result=conversation_metrics(48000,[segment(0,48000)],speakers,[])
    assert result['pauses']==[]
    assert len(result['turns'])==3


def test_der_maps_permuted_ids_and_scores_overlap():
    ref=[segment(0,16000,'A'),segment(8000,24000,'B')]
    hyp=[segment(0,16000,'x'),segment(8000,24000,'y')]
    assert diarization_error(ref,hyp,32000)['der']==0.
    missing=diarization_error(ref,[segment(0,16000,'x')],32000)
    assert missing['der']==.5
    assert missing['reference_speaker_seconds']==2.


def test_event_matching_is_one_to_one():
    assert event_f1([1.,1.1],[1.05],.2)['matched']==1
    assert event_f1([1.],[3.],.2)['f1']==0


def test_transcript_normalisation_preserves_indic_script():
    assert transcript_error('Hello, WORLD!','hello world')['wer']==0
    assert transcript_error('नमस्ते दुनिया','नमस्ते')['wer']==.5
    assert transcript_error('કેમ છો','કેમ છો')['cer']==0
    assert transcript_error('','hallucination')['wer'] is None


def test_abstentions_report_coverage_and_are_errors_in_all_label_score():
    ref=[segment(0,32000,emotion='happy')]
    window={**segment(0,16000),'eligible':True,'scores':[0,1,0,0]}
    value=score_emotions(ref,[window],32000)
    assert value['coverage']==.5
    assert value['covered_frame_metrics']['accuracy']==1
    assert value['all_labeled_uar']==.125


def test_annotation_agreement_omits_uncertain_frames():
    first={'segments':[segment(0,16000,emotion='happy'),segment(16000,32000,emotion=None)]}
    second={'segments':[segment(0,32000,emotion='happy')]}
    value=annotation_agreement(first,second,32000)
    assert value['emotion_agreement']==1.
    assert value['common_labeled_seconds']==1.
