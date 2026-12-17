"""ViSoBERT (uitnlp/visobert) reproduction adapter for UIT-ViHSD.

Key technical safeguard:
Under transformers>=5, AutoTokenizer/XLMRobertaTokenizer silently converts
uitnlp/visobert's SentencePiece BPE model (TrainerSpec.model_type = 2) into a
Rust Unigram tokenizer, severely degrading Vietnamese tokenization and model
outputs. This adapter uses NativeViSoBERTTokenizer backed directly by
sentencepiece.SentencePieceProcessor with exact Fairseq/XLM-R ID alignment
matching transformers v4.20.0.
"""
from __future__ import annotations

from src.visobert.tokenizer import (
    ARCHITECTURAL_MAX_LENGTH,
    DEFAULT_MODEL_ID,
    DEFAULT_REVISION,
    PAPER_MAX_LENGTH,
    NativeViSoBERTTokenizer,
)

__all__ = [
    "ARCHITECTURAL_MAX_LENGTH",
    "DEFAULT_MODEL_ID",
    "DEFAULT_REVISION",
    "PAPER_MAX_LENGTH",
    "NativeViSoBERTTokenizer",
]
