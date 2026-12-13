from __future__ import annotations

import tempfile
from collections.abc import Iterable
from pathlib import Path

import sentencepiece as spm

from vitoxic_robust.data.rdn import normalize

PAD, UNK, CLS, EOS = 0, 1, 2, 3


def train_tokenizer(
    texts: Iterable[tuple[str, str]],
    model_prefix: str | Path,
    vocab_size: int,
    model_type: str = "bpe",
) -> Path:
    lines = []
    for split, text in texts:
        if split != "train":
            raise ValueError(f"tokenizer may only be trained on train data, got split={split!r}")
        lines.append(normalize(text).normalized_text.replace("\n", " "))
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "corpus.txt"
        corpus.write_text("\n".join(lines), encoding="utf-8")
        spm.SentencePieceTrainer.train(
            input=str(corpus),
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type=model_type,
            pad_id=PAD,
            unk_id=UNK,
            bos_id=CLS,
            eos_id=EOS,
            character_coverage=1.0,
            hard_vocab_limit=False,
            normalization_rule_name="identity",
            seed_sentencepiece_size=100000,
            minloglevel=2,
        )
    return Path(f"{model_prefix}.model")


class ViToxicTokenizer:

    def __init__(
        self,
        model_path: str | Path,
        id_offset: int = 0,
        cls_id: int = CLS,
        eos_id: int = EOS,
        unk_id: int = UNK,
    ):
        self.model_path = Path(model_path)
        self.sp = spm.SentencePieceProcessor(model_file=str(model_path))
        self.id_offset, self.cls_id, self.eos_id, self.unk_id = id_offset, cls_id, eos_id, unk_id

    @classmethod
    def from_hub(cls, repo: str, filename: str, revision: str | None = None, **ids: int) -> ViToxicTokenizer:
        from huggingface_hub import hf_hub_download

        return cls(hf_hub_download(repo, filename, revision=revision), **ids)

    def _id(self, piece_id: int) -> int:
        return self.unk_id if piece_id == self.sp.unk_id() else piece_id + self.id_offset

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, raw_text: str, max_tokens: int = 256) -> dict:
        rdn = normalize(raw_text)
        proto = self.sp.encode(rdn.normalized_text, return_type="proto")
        byte_to_char = {}
        pos = 0
        for ci, ch in enumerate(rdn.normalized_text):
            byte_to_char[pos] = ci
            pos += len(ch.encode("utf-8"))
        byte_to_char[pos] = len(rdn.normalized_text)

        ids, spans = [self.cls_id], [(0, 0)]
        for piece in proto.pieces[: max_tokens - 2]:
            ids.append(self._id(piece.id))
            start, end = byte_to_char[piece.begin], byte_to_char[piece.end]
            spans.append(rdn.raw_span(start, end) if end > start else (0, 0))
        ids.append(self.eos_id)
        spans.append((0, 0))
        return {"token_ids": ids, "token_char_span": spans, "rdn": rdn}


def char_ids(raw_text: str, vocab_size: int) -> list[int]:
    return [2 + ord(c) % (vocab_size - 2) for c in raw_text]


def collate(examples: list[dict], raw_texts: list[str], char_vocab_size: int):
    import torch

    b = len(examples)
    lt = max(len(e["token_ids"]) for e in examples)
    chars = [char_ids(t, char_vocab_size) for t in raw_texts]
    lc = max(1, max(len(c) for c in chars))
    char_t = torch.zeros(b, lc, dtype=torch.long)
    tok = torch.zeros(b, lt, dtype=torch.long)
    span = torch.zeros(b, lt, 2, dtype=torch.long)
    mask = torch.zeros(b, lt, dtype=torch.bool)
    for i, (e, c) in enumerate(zip(examples, chars, strict=True)):
        n = len(e["token_ids"])
        char_t[i, : len(c)] = torch.tensor(c, dtype=torch.long)
        tok[i, :n] = torch.tensor(e["token_ids"])
        span[i, :n] = torch.tensor(e["token_char_span"])
        mask[i, :n] = True
    return char_t, tok, span, mask
