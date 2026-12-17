"""Native SentencePiece BPE tokenizer for ViSoBERT (uitnlp/visobert).

Matches Hugging Face transformers v4.20.0 XLMRobertaTokenizer exactly
(src/transformers/models/xlm_roberta/tokenization_xlm_roberta.py) while
avoiding the silent BPE-to-Unigram conversion introduced in transformers>=5.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Sequence


DEFAULT_MODEL_ID = "uitnlp/visobert"
DEFAULT_REVISION = "80164d176be1df83c1c6ded102ae222efa10d6fb"
SPM_FILENAME = "sentencepiece.bpe.model"
TOKENIZER_META_FILENAME = "visobert_tokenizer_meta.json"

ARCHITECTURAL_MAX_LENGTH = 512
PAPER_MAX_LENGTH = 128


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_spm_model_type(spm_path: Path) -> dict[str, Any]:
    """Decode SentencePiece ModelProto metadata if protobuf schema is available."""
    info: dict[str, Any] = {
        "model_type_id": None,
        "model_type_name": "UNKNOWN",
        "normalizer_name": None,
        "byte_fallback": None,
    }
    try:
        from sentencepiece import sentencepiece_model_pb2 as spm_pb2

        proto = spm_pb2.ModelProto()
        proto.ParseFromString(spm_path.read_bytes())
        model_type_id = int(proto.trainer_spec.model_type)
        type_names = {1: "UNIGRAM", 2: "BPE", 3: "WORD", 4: "CHAR"}
        info["model_type_id"] = model_type_id
        info["model_type_name"] = type_names.get(model_type_id, f"OTHER_{model_type_id}")
        info["normalizer_name"] = str(proto.normalizer_spec.name)
        info["byte_fallback"] = bool(proto.trainer_spec.byte_fallback)
    except Exception:
        pass
    return info


@dataclass(frozen=True)
class EncodedSample:
    """Single tokenized sequence with truncation diagnostics."""

    pieces: list[str]
    input_ids: list[int]
    attention_mask: list[int]
    original_content_tokens: int
    truncated: bool


class NativeViSoBERTTokenizer:
    """Exact Fairseq/XLM-R SentencePiece BPE tokenizer for uitnlp/visobert.

    ID alignment (matching config.json and transformers v4.20.0):
      0         -> <s>    (bos_token, cls_token)
      1         -> <pad>  (pad_token)
      2         -> </s>   (eos_token, sep_token)
      3         -> <unk>  (unk_token)
      4..15000  -> SPM normal pieces (spm_id + 1 for spm_id in 3..14999)
      15001     -> <mask> (mask_token = len(sp) + 1)
    """

    bos_token = "<s>"
    pad_token = "<pad>"
    eos_token = "</s>"
    cls_token = "<s>"
    sep_token = "</s>"
    unk_token = "<unk>"
    mask_token = "<mask>"

    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    cls_token_id = 0
    sep_token_id = 2
    unk_token_id = 3

    def __init__(
        self,
        spm_model_path: str | Path,
        *,
        verify_bpe: bool = True,
        model_id: str | None = None,
        revision: str | None = None,
    ) -> None:
        import sentencepiece as spm

        path = Path(spm_model_path)
        if not path.is_file():
            raise FileNotFoundError(f"SentencePiece model file not found: {path}")

        self.spm_model_path = path
        self.spm_sha256 = _sha256_file(path)
        self.model_id = model_id
        self.revision = revision
        self.spm_proto_info = _inspect_spm_model_type(path)

        if verify_bpe and self.spm_proto_info["model_type_id"] is not None:
            if self.spm_proto_info["model_type_id"] != 2:
                raise ValueError(
                    "Expected SentencePiece BPE model (model_type=2), got "
                    f"{self.spm_proto_info['model_type_name']} "
                    f"(id={self.spm_proto_info['model_type_id']})."
                )

        self.sp = spm.SentencePieceProcessor(model_file=str(path))
        self.fairseq_offset = 1
        self.mask_token_id = len(self.sp) + self.fairseq_offset
        self.vocab_size = len(self.sp) + self.fairseq_offset + 1
        self.model_max_length = ARCHITECTURAL_MAX_LENGTH

        self._special_to_id = {
            self.bos_token: self.bos_token_id,
            self.pad_token: self.pad_token_id,
            self.eos_token: self.eos_token_id,
            self.unk_token: self.unk_token_id,
            self.mask_token: self.mask_token_id,
        }
        self._id_to_special = {v: k for k, v in self._special_to_id.items()}

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_MODEL_ID,
        *,
        revision: str | None = DEFAULT_REVISION,
        local_files_only: bool = False,
        verify_bpe: bool = True,
    ) -> "NativeViSoBERTTokenizer":
        """Load from a local directory/file or from Hugging Face Hub."""
        candidate = Path(str(pretrained_model_name_or_path))
        if candidate.is_file():
            return cls(candidate, verify_bpe=verify_bpe)
        if candidate.is_dir():
            spm_file = candidate / SPM_FILENAME
            if not spm_file.is_file():
                raise FileNotFoundError(
                    f"Directory {candidate} does not contain {SPM_FILENAME}"
                )
            meta_file = candidate / TOKENIZER_META_FILENAME
            meta: dict[str, Any] = {}
            if meta_file.is_file():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            return cls(
                spm_file,
                verify_bpe=verify_bpe,
                model_id=meta.get("model_id", str(candidate)),
                revision=meta.get("revision", revision),
            )

        from huggingface_hub import hf_hub_download

        spm_path = hf_hub_download(
            repo_id=str(pretrained_model_name_or_path),
            filename=SPM_FILENAME,
            revision=revision,
            local_files_only=local_files_only,
        )
        return cls(
            spm_path,
            verify_bpe=verify_bpe,
            model_id=str(pretrained_model_name_or_path),
            revision=revision,
        )

    def _validate_max_length(self, max_length: int) -> None:
        if max_length < 3:
            raise ValueError(f"max_length must be >= 3 (got {max_length})")
        if max_length > ARCHITECTURAL_MAX_LENGTH:
            raise ValueError(
                f"max_length={max_length} exceeds ViSoBERT architectural limit "
                f"{ARCHITECTURAL_MAX_LENGTH} (max_position_embeddings=514 with pad_token_id=1)."
            )

    def tokenize(self, text: str) -> list[str]:
        """Tokenize raw Vietnamese social media text (no word segmentation)."""
        if not text:
            return []
        if self.mask_token not in text:
            return list(self.sp.encode(text, out_type=str))

        parts = text.split(self.mask_token)
        tokens: list[str] = []
        for idx, part in enumerate(parts):
            stripped = part.strip()
            if stripped:
                tokens.extend(self.sp.encode(stripped, out_type=str))
            if idx < len(parts) - 1:
                tokens.append(self.mask_token)
        return tokens

    def convert_token_to_id(self, token: str) -> int:
        if token in self._special_to_id:
            return self._special_to_id[token]
        spm_id = self.sp.piece_to_id(token)
        if spm_id == 0:
            return self.unk_token_id
        return spm_id + self.fairseq_offset

    def convert_id_to_token(self, idx: int) -> str:
        if idx in self._id_to_special:
            return self._id_to_special[idx]
        spm_id = idx - self.fairseq_offset
        if 0 <= spm_id < len(self.sp):
            return self.sp.id_to_piece(spm_id)
        return f"<unused_{idx}>"

    def encode_single(
        self,
        text: str,
        *,
        max_length: int = PAPER_MAX_LENGTH,
    ) -> EncodedSample:
        """Encode one sequence into <s> ... </s> with strict length guarding."""
        self._validate_max_length(max_length)
        pieces = self.tokenize(text)
        original_content_tokens = len(pieces)
        max_content = max_length - 2
        truncated = original_content_tokens > max_content
        if truncated:
            pieces = pieces[:max_content]

        input_ids = (
            [self.bos_token_id]
            + [self.convert_token_to_id(piece) for piece in pieces]
            + [self.eos_token_id]
        )
        attention_mask = [1] * len(input_ids)
        return EncodedSample(
            pieces=pieces,
            input_ids=input_ids,
            attention_mask=attention_mask,
            original_content_tokens=original_content_tokens,
            truncated=truncated,
        )

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        max_length: int = PAPER_MAX_LENGTH,
        pad_to_max_length: bool = False,
    ) -> dict[str, Any]:
        """Encode and pad a batch of texts into PyTorch LongTensors."""
        import torch

        self._validate_max_length(max_length)
        if not texts:
            raise ValueError("Cannot encode an empty batch of texts.")

        encoded = [self.encode_single(text, max_length=max_length) for text in texts]
        target_len = (
            max_length if pad_to_max_length else max(len(item.input_ids) for item in encoded)
        )

        padded_ids: list[list[int]] = []
        padded_masks: list[list[int]] = []
        for item in encoded:
            pad_len = target_len - len(item.input_ids)
            padded_ids.append(item.input_ids + [self.pad_token_id] * pad_len)
            padded_masks.append(item.attention_mask + [0] * pad_len)

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_masks, dtype=torch.long),
        }

    def metadata(self) -> dict[str, Any]:
        """Return machine-readable tokenizer provenance for run manifests."""
        return {
            "backend": "native_sentencepiece_bpe",
            "model_id": self.model_id,
            "revision": self.revision,
            "spm_filename": SPM_FILENAME,
            "spm_sha256": self.spm_sha256,
            "spm_pieces": len(self.sp),
            "fairseq_vocab_size": self.vocab_size,
            "fairseq_offset": self.fairseq_offset,
            "architectural_max_length": self.model_max_length,
            "special_tokens": {
                "bos_token": [self.bos_token, self.bos_token_id],
                "pad_token": [self.pad_token, self.pad_token_id],
                "eos_token": [self.eos_token, self.eos_token_id],
                "unk_token": [self.unk_token, self.unk_token_id],
                "mask_token": [self.mask_token, self.mask_token_id],
            },
            "spm_proto": self.spm_proto_info,
        }

    def save_pretrained(self, save_directory: str | Path) -> Path:
        """Save sentencepiece.bpe.model and provenance metadata alongside a checkpoint."""
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        dest_spm = out_dir / SPM_FILENAME
        if dest_spm.resolve() != self.spm_model_path.resolve():
            shutil.copy2(self.spm_model_path, dest_spm)
        meta_path = out_dir / TOKENIZER_META_FILENAME
        meta_path.write_text(
            json.dumps(self.metadata(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return out_dir
