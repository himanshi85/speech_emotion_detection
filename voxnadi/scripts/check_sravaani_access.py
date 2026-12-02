"""Check model metadata/access without downloading weights or accepting terms."""
from pathlib import Path
import json
from datetime import datetime, timezone


def main():
    from huggingface_hub import HfApi, get_hf_file_metadata, get_token, hf_hub_url
    project = Path(__file__).resolve().parents[1]
    repo = "ARTPARK-IISc/SraVaani-1.0"
    token = get_token()
    result = {"checked_at": datetime.now(timezone.utc).isoformat(), "model": repo,
              "role": "ASR only; no emotion-labelled training examples", "languages_to_compare": ["hi", "en", "gu"],
              "source": "https://huggingface.co/" + repo, "weights_downloaded": False,
              "access_terms_accepted_by_agent": False, "token_available_locally": bool(token),
              "published_weight_file": "model-asr.fp16.ts", "published_weight_mb": 909,
              "published_parameters_approx": 430000000,
              "fine_tuning": "Excluded: official NeMo training recipe requires NVIDIA CUDA",
              "accuracy_policy": "WER/CER require checked transcripts; emotion scores are separate"}
    try:
        info = HfApi(token=token).model_info(repo, files_metadata=True)
        result.update(revision=info.sha, gated=info.gated,
                      files=[{"name": f.rfilename, "bytes": f.size} for f in info.siblings])
        get_hf_file_metadata(hf_hub_url(repo, "config.json", revision=info.sha), token=token, timeout=10)
        result.update(status="access_available", next_action="Review pinned inference code and stage inference assets before a resource-guarded ASR comparison")
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        result.update(status="access_required" if status in {401, 403} else "access_check_unavailable",
                      error_type=type(error).__name__, http_status=status,
                      next_action="Request/confirm model access in Hugging Face without putting tokens in chat; core emotion training can continue")
    folder = project / "artifacts/experiments/generalisation-improvement-v3/external"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sravaani_access.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["model", "status", "weights_downloaded", "next_action"]}, indent=2))


if __name__ == "__main__":
    main()
