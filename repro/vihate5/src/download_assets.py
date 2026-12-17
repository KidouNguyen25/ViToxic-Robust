"""Download and cache ViHateT5 checkpoints (converting Flax base to PyTorch) and ViHSD dataset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.common import load_config, save_json
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer, T5ForConditionalGeneration
from transformers.modeling_flax_pytorch_utils import load_flax_checkpoint_in_pytorch_model


def _resolve_token() -> str | None:
    for env_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val:
            return val.strip()
    for token_path in (
        Path(".hf_cache/token"),
        Path.home() / ".cache" / "huggingface" / "token",
    ):
        if token_path.exists():
            return token_path.read_text(encoding="utf-8").strip() or None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache ViHateT5 models and ViHSD dataset locally.")
    parser.add_argument("--config", type=Path, default=Path("configs/vihsd_protocol.yaml"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/hf_revisions.json"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    token = _resolve_token()
    api = HfApi(token=token)
    revisions: dict[str, dict[str, str]] = {"models": {}, "dataset": {}, "errors": {}}

    base_id = cfg["models"]["pretrained_base"]
    base_pt_dir = Path("models/ViHateT5-base-pt")
    base_info = api.model_info(base_id, token=token)
    revisions["models"][base_id] = base_info.sha
    if not (base_pt_dir / "model.safetensors").exists():
        tok = AutoTokenizer.from_pretrained(base_id, token=token)
        cfg_hf = AutoConfig.from_pretrained(base_id, token=token)
        flax_path = hf_hub_download(repo_id=base_id, filename="flax_model.msgpack", token=token)
        model = T5ForConditionalGeneration(cfg_hf)
        model = load_flax_checkpoint_in_pytorch_model(model, flax_path)
        model.tie_weights()
        assert not model.shared.weight.is_meta, "Model weights stayed on meta device!"
        assert model.shared.weight.data_ptr() == model.lm_head.weight.data_ptr()
        base_pt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(base_pt_dir, safe_serialization=True)
        tok.save_pretrained(base_pt_dir)
        print(f"Converted & saved {base_id} (Flax -> PyTorch) to {base_pt_dir}")
    else:
        print(f"Already converted: {base_pt_dir}")

    hsd_id = cfg["models"]["published_multitask_hsd"]
    hsd_info = api.model_info(hsd_id, token=token)
    revisions["models"][hsd_id] = hsd_info.sha
    AutoTokenizer.from_pretrained(hsd_id, token=token)
    AutoModelForSeq2SeqLM.from_pretrained(hsd_id, token=token)
    print(f"Cached model {hsd_id} @ {hsd_info.sha}")

    for ds_id in [cfg["dataset"]["hf_id"], "uitnlp/vihsd"]:
        try:
            ds_info = api.dataset_info(ds_id, token=token)
            ds = load_dataset(ds_id, token=token)
            local_dir = Path(cfg["dataset"].get("local_dir", "data/vihsd"))
            local_dir.mkdir(parents=True, exist_ok=True)
            ds["train"].to_csv(local_dir / "train.csv", index=False)
            ds["validation"].to_csv(local_dir / "dev.csv", index=False)
            ds["test"].to_csv(local_dir / "test.csv", index=False)
            revisions["dataset"][ds_id] = ds_info.sha
            print(f"Cached dataset {ds_id} @ {ds_info.sha} and exported CSVs to {local_dir}")
            break
        except Exception as exc:
            revisions["errors"][ds_id] = f"{type(exc).__name__}: {exc}"
            print(f"Could not cache dataset {ds_id}: {type(exc).__name__}: {exc}")

    save_json(revisions, args.output)
    print(f"Saved HF revisions to {args.output}")


if __name__ == "__main__":
    main()
