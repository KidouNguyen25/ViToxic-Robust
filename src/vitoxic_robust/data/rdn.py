from __future__ import annotations

import unicodedata
from dataclasses import dataclass

RDN_VERSION = "rdn-0.1"
_ZERO_WIDTH = {"​", "‌", "‍", "⁠", "﻿"}


@dataclass(frozen=True)
class RDNResult:
    raw_text: str
    normalized_text: str
    alignment_map: tuple[tuple[int, int], ...]
    normalization_mask: tuple[int, ...]
    transformation_log: tuple[dict, ...]

    def raw_span(self, start: int, end: int) -> tuple[int, int]:
        if not 0 <= start < end <= len(self.normalized_text):
            raise ValueError(f"bad normalized span ({start}, {end})")
        return self.alignment_map[start][0], self.alignment_map[end - 1][1]

    def normalized_span(self, start: int, end: int) -> tuple[int, int] | None:
        hit = [i for i, (s, e) in enumerate(self.alignment_map) if s < end and e > start]
        return (hit[0], hit[-1] + 1) if hit else None


def _is_symbol(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "S" or unicodedata.category(ch) == "Mn"


def normalize(raw_text: str) -> RDNResult:
    out: list[str] = []
    align: list[tuple[int, int]] = []
    mask: list[int] = []
    log: list[dict] = []

    def record(op: str, start: int, end: int) -> None:
        log.append({"op": op, "raw_start": start, "raw_end": end, "version": RDN_VERSION})

    i, n = 0, len(raw_text)
    while i < n:
        ch = raw_text[i]
        if ch in _ZERO_WIDTH:
            prev_ch = raw_text[i - 1] if i else ""
            next_ch = raw_text[i + 1] if i + 1 < n else ""
            if ch == "‍" and prev_ch and next_ch and _is_symbol(prev_ch) and _is_symbol(next_ch):
                out.append(ch)
                align.append((i, i + 1))
                mask.append(0)
            else:
                record("remove_zero_width", i, i + 1)
            i += 1
        elif ch.isspace():
            j = i
            while j < n and raw_text[j].isspace():
                j += 1
            changed = not (j - i == 1 and ch == " ")
            out.append(" ")
            align.append((i, j))
            mask.append(int(changed))
            if changed:
                record("collapse_whitespace", i, j)
            i = j
        else:
            j = i + 1
            while j < n and unicodedata.category(raw_text[j]) == "Mn" and raw_text[j] not in _ZERO_WIDTH:
                j += 1
            cluster = raw_text[i:j]
            composed = unicodedata.normalize("NFC", cluster)
            changed = composed != cluster
            for c in composed:
                out.append(c)
                align.append((i, j))
                mask.append(int(changed))
            if changed:
                record("nfc", i, j)
            i = j

    return RDNResult(raw_text, "".join(out), tuple(align), tuple(mask), tuple(log))


def to_dual_span(raw_text: str, char_start: int, char_end: int) -> dict[str, int]:
    if not 0 <= char_start <= char_end <= len(raw_text):
        raise ValueError(f"bad span ({char_start}, {char_end}) for text of length {len(raw_text)}")
    return {
        "char_start": char_start,
        "char_end": char_end,
        "byte_start": len(raw_text[:char_start].encode("utf-8")),
        "byte_end": len(raw_text[:char_end].encode("utf-8")),
    }
