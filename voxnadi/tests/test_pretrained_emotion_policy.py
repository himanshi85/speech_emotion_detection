from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from pretrained_emotion_policy import ABSTAIN, canonical_label, distribution, score_cohort, tag_output


def test_extra_argmax_retains_probability_mass_and_is_not_forced_to_neutral():
    result = distribution(["生气/angry", "中立/neutral", "其他/other"], [.2, .3, .5])
    assert result["prediction"] == ABSTAIN
    assert result["native_prediction"] == "其他/other"
    assert result["canonical_probability_mass"]["neutral"] == .3
    assert result["canonical_probability_mass"][ABSTAIN] == .5


@pytest.mark.parametrize("labels,scores", [(["neutral"],[1.1]),(["neutral"],[float('nan')]),(["neutral","neutral"],[.5,.5]),(["neutral","happy"],[.2,.2])])
def test_invalid_native_scores_fail_without_silent_renormalisation(labels,scores):
    with pytest.raises(ValueError): distribution(labels,scores)


def test_tag_models_do_not_default_missing_or_conflicting_outputs_to_neutral():
    assert tag_output("hello world", "gujlish")["prediction"] == ABSTAIN
    assert tag_output("EMOTION_NEUTRAL", "gujlish")["prediction"] == "neutral"
    assert tag_output("EMOTION_HAPPY EMOTION_ANGRY", "gujlish")["prediction"] == ABSTAIN
    assert tag_output("EMOTION_FEAR", "gujlish")["prediction"] == ABSTAIN
    assert tag_output("<|en|><|HAPPY|>hello", "sensevoice")["prediction"] == "happy"
    assert tag_output("<|EMO_UNKNOWN|>", "sensevoice")["probabilities"] is None
    result=tag_output("hello AGE_30_45 GENDER_MALE EMOTION_HAPPY INTENT_INFORM", "gujlish")
    assert "native_text" not in result and result["native_emotion_tags"] == ["EMOTION_HAPPY"]


def test_full_cohort_metrics_penalise_abstentions_and_keep_support():
    rows = [{"clip_id":str(i),"speaker_id":f"v{i}","reference":label,"prediction":label} for i,label in enumerate(("neutral","happy","sad","angry"))]
    rows[-1]["prediction"] = ABSTAIN
    result=score_cohort(rows)
    assert result["accuracy"] == .75 and result["macro_f1"] == .75 and result["uar"] == .75
    assert result["coverage"] == .75 and result["covered_only_accuracy_secondary"] == 1.
    assert result["per_class"]["angry"]["support"] == 1
    assert result["confusion_matrix"][3][4] == 1


def test_duplicate_recordings_cannot_inflate_evaluation_support():
    row={"clip_id":"x","speaker_id":"v","reference":"happy","prediction":"happy"}
    with pytest.raises(ValueError,match="duplicate"):
        score_cohort([row,row])


def test_speechbrain_label_order_must_be_explicitly_mapped():
    result = distribution(["neu","ang","hap","sad"],[.1,.7,.1,.1])
    assert result["prediction"] == "angry"
    assert canonical_label("<unk>") == ABSTAIN


def test_asset_budget_reserves_future_features_and_disk_floor():
    from stage_pretrained_candidates import required_free
    assert required_free(3*2**30,4*2**30)==13*2**30
