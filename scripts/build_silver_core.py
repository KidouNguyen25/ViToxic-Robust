from __future__ import annotations

import ast
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vitoxic_robust.data.diacritics import strip_diacritics  # noqa: E402
from vitoxic_robust.data.rdn import normalize, to_dual_span  # noqa: E402

RAW, OUT = Path("data/raw"), Path("data/processed")
LEGACY = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}
VERSION = "silver-rules-0.3"

PROFANE = {
    "đm", "dm", "đcm", "dcm", "đmm", "dmm", "đcmm", "vl", "vcl", "vkl", "cc", "cl", "clgt", "đéo",
    "deo", "đếch", "đ", "địt", "dit", "đụ", "lồn", "lon", "cặc", "cac", "buồi", "buoi", "đệch",
    "mẹ", "má", "đjt", "dkm", "đkm", "vãi", "vai", "cmn", "cmnr", "clm", "cđm", "đcl", "đmcs",
    "cứt", "me may", "dit me", "du", "shit", "fuck", "fck", "wtf", "mẹ kiếp",
    "dech", "djt",
}
HARM_RE = re.compile(
    r"giết|chém|thiến|băm|đập chết|đánh chết|cho chết|đi chết|chết đi|chết hết|chết mẹ|"
    r"tự tử|tự sát|đốt|thịt (mày|nó|chúng)|xử (mày|nó|chúng)|sẽ đánh|đánh cho|nguyền|cầu cho|"
    r"mong.{0,25}chết|trời đánh|đáng chết|đi tù|cút",
    re.I,
)
TARGET_RE = re.compile(
    r"\b(chúng mày|tụi mày|bọn mày|mấy thằng|mấy con|mày|mầy|mi|bây|thằng|con (?=\w)|bọn|lũ|đám|"
    r"tụi|đồ|thứ|cái loại|loại|nó|hắn|tên|kẻ|đứa|m)\b",
    re.I,
)
IDENTITY_RE = re.compile(
    r"bê đê|bede|đồng tính|\bles\b|\bgay\b|lgbt|pê đê|ái nam|chuyển giới|"
    r"tàu khựa|khựa|chệt|trung quốc|\btq\b|hàn quốc|"
    r"bắc kỳ|bắc kì|nam kỳ|nam kì|trung kỳ|miền (?:bắc|nam|trung)|"
    r"da đen|da màu|nigga|nigger|do thái|hồi giáo|công giáo|thiên chúa|"
    r"ấn độ|campuchia|thái lan|dân tộc|"
    r"phụ nữ|đàn bà|đàn ông|con gái|\bnữ\b|khuyết tật|tàn tật|\bcâm\b|\bđiếc\b|\bmù\b|thọt",
    re.I,
)
SENT_RE = re.compile(r"[^.!?\n]+[.!?]*")
FIRST_PERSON_RE = re.compile(
    r"\b(tôi|tui|mình|tao|tớ|t|bố|ông đây|bọn tao|tụi tao|chúng tao|chúng tôi|bọn mình|tụi mình)\b",
    re.I,
)
HARM_FOLDED = re.compile(
    r"giet|chem|dap chet|danh chet|cho chet|di chet|chet di|chet het|chet me|"
    r"tu tu|tu sat|thit (may|no|chung)|xu (may|no|chung)|se danh|"
    r"mong.{0,25}chet|troi danh|dang chet",
    re.I,
)
TARGET_FOLDED = re.compile(
    r"\b(chung may|tui may|bon may|may thang|may con|may|thang|con (?=\w)|bon|"
    r"tui|cai loai|loai|m)\b",
    re.I,
)
IDENTITY_FOLDED = re.compile(
    r"be de|bede|dong tinh|\bles\b|\bgay\b|lgbt|pe de|ai nam|chuyen gioi|"
    r"tau khua|khua|trung quoc|\btq\b|han quoc|"
    r"bac ky|bac ki|nam ky|nam ki|trung ky|mien (?:bac|nam|trung)|"
    r"da den|da mau|nigga|nigger|do thai|hoi giao|cong giao|thien chua|"
    r"campuchia|thai lan|dan toc|"
    r"phu nu|dan ba|dan ong|con gai|khuyet tat|tan tat|\bdiec\b",
    re.I,
)
FIRST_PERSON_FOLDED = re.compile(
    r"\b(toi|tui|minh|tao|ong day|bon tao|tui tao|chung tao|chung toi|bon minh|tui minh)\b",
    re.I,
)
FOLDED = {
    HARM_RE: HARM_FOLDED,
    TARGET_RE: TARGET_FOLDED,
    IDENTITY_RE: IDENTITY_FOLDED,
    FIRST_PERSON_RE: FIRST_PERSON_FOLDED,
}


def pick_regex(regex: re.Pattern, text: str) -> re.Pattern:
    return FOLDED[regex] if strip_diacritics(text) == text else regex

CONVENTION = "addressee-default-v0.1"


def addressee_default(behavior: str, state: str, context_text: str) -> tuple[str, bool]:
    view = normalize(context_text).normalized_text
    first_person = pick_regex(FIRST_PERSON_RE, view).search(view)
    if behavior in ("ATTACK", "HARM") and state == "UNKNOWN" and not first_person:
        return "IMPLICIT", True
    return state, False


def runs(idx: list[int]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for i in sorted(set(idx)):
        if out and i - out[-1][1] <= 2:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return [(a, b) for a, b in out]


def sentence_span(text: str, pos: int) -> tuple[int, int]:
    for m in SENT_RE.finditer(text):
        if m.start() <= pos < m.end():
            return m.start(), m.end()
    return 0, len(text)


def nsearch(regex: re.Pattern, raw: str) -> tuple[int, int] | None:
    view = normalize(raw)
    m = pick_regex(regex, view.normalized_text).search(view.normalized_text)
    return view.raw_span(m.start(), m.end()) if m and m.end() > m.start() else None


def span_obj(text: str, a: int, b: int) -> dict:
    return {**to_dual_span(text, a, b), "text": text[a:b]}


def build_event(text: str, label: str, trig_runs: list[tuple[int, int]]) -> dict:
    a0, b0 = trig_runs[0][0], trig_runs[-1][1]
    ctx_a, ctx_b = sentence_span(text, a0)
    ctx_b = max(ctx_b, b0)
    sent = text[ctx_a:ctx_b]
    trig_text = normalize(" ".join(text[a:b] for a, b in trig_runs)).normalized_text
    trig_tokens = re.findall(r"\w+", trig_text.lower())
    only_profane = bool(trig_tokens) and all(t in PROFANE for t in trig_tokens)
    harm = nsearch(HARM_RE, sent) is not None
    target = nsearch(TARGET_RE, sent)

    if harm:
        behavior, conf = "HARM", "low"
    elif only_profane and not target:
        behavior, conf = "PROFANITY", "medium"
    elif only_profane and label != "CLEAN" and target:
        behavior, conf = "ATTACK", "low"
    else:
        behavior, conf = "ATTACK", "low"

    if behavior == "PROFANITY":
        state, tspan = "NO_TARGET", None
    elif target:
        state, tspan = "EXPLICIT", (ctx_a + target[0], ctx_a + target[1])
    else:
        state, tspan = "UNKNOWN", None
    state, defaulted = addressee_default(behavior, state, sent)

    if behavior == "PROFANITY":
        basis = None
    elif label == "HATE":
        basis = "IDENTITY_BASED" if nsearch(IDENTITY_RE, sent) else None
    elif label == "OFFENSIVE":
        basis = "NON_IDENTITY"
    else:
        basis = None
    ident = nsearch(IDENTITY_RE, sent) if basis == "IDENTITY_BASED" else None
    return {
        "behavior": behavior,
        "target_state": state,
        "target_span": span_obj(text, *tspan) if tspan else None,
        "target_source": "SELF" if state in ("EXPLICIT", "IMPLICIT") else "NONE",
        "target_convention": CONVENTION if defaulted else None,
        "target_basis": basis,
        "basis_span": span_obj(text, ctx_a + ident[0], ctx_a + ident[1]) if ident else None,
        "trigger_spans": [span_obj(text, a, b) for a, b in trig_runs],
        "context_span": span_obj(text, ctx_a, ctx_b),
        "confidence": conf,
    }


def comment_level(events: list[dict]) -> tuple[str, str]:
    order = ["HARM", "ATTACK", "PROFANITY"]
    behavior = next((b for b in order if any(e["behavior"] == b for e in events)), "NORMAL")
    hate = [
        e["behavior"] in ("ATTACK", "HARM") and e["target_basis"] == "IDENTITY_BASED" for e in events
    ]
    unknown = any(
        e["behavior"] in ("ATTACK", "HARM") and e["target_basis"] is None for e in events
    )
    return behavior, "TRUE" if any(hate) else ("UNKNOWN" if unknown else "FALSE")


def main() -> None:
    vihsd = {s: pd.read_csv(RAW / "vihsd" / f"{s}.csv") for s in ("train", "dev", "test")}
    where, labels = collections.defaultdict(set), collections.defaultdict(set)
    for split, df in vihsd.items():
        for t, y in zip(df.free_text.astype(str), df.label_id, strict=True):
            where[t].add(split)
            labels[t].add(int(y))
    spans: dict[str, set[int]] = {}
    vihos_split: dict[str, str] = {}
    for split in ("train", "dev", "test"):
        df = pd.read_csv(RAW / "vihos" / f"{split}.csv")
        for t, sp in zip(df.content.astype(str), df.index_spans, strict=True):
            spans.setdefault(t, set()).update(ast.literal_eval(sp))
            vihos_split.setdefault(t, split)

    dropped = collections.Counter()
    rows = []
    for text in sorted(spans):
        if len(where[text]) != 1:
            dropped["text_in_multiple_vihsd_splits"] += 1
            continue
        if len(labels[text]) != 1:
            dropped["conflicting_vihsd_labels"] += 1
            continue
        if not text.strip():
            dropped["empty"] += 1
            continue
        split, label = next(iter(where[text])), LEGACY[next(iter(labels[text]))]
        idx = [i for i in spans[text] if 0 <= i < len(text)]
        events = []
        if label != "CLEAN":
            trig = runs(idx)
            if trig:
                by_sent: dict[tuple[int, int], list] = {}
                for a, b in trig:
                    by_sent.setdefault(sentence_span(text, a), []).append((a, b))
                events = [build_event(text, label, g) for g in by_sent.values()]
            else:
                dropped["offensive_or_hate_without_vihos_span"] += 1
                continue
        elif idx:
            dropped["clean_with_span"] += 1
            continue
        behavior, hate = comment_level(events)
        rows.append(
            {
                "example_id": "sv0-" + hashlib.sha1(text.encode()).hexdigest()[:12],
                "split": split,
                "text": text,
                "legacy_vihsd_label": label,
                "vihos_split": vihos_split[text],
                "events": events,
                "comment_behavior": behavior,
                "hate_derived": hate,
                "label_tier": "SILVER_RULE",
                "labeler": VERSION,
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "silver_core_v1.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "labeler": VERSION,
        "rows": len(rows),
        "by_split": collections.Counter(r["split"] for r in rows),
        "comment_behavior": collections.Counter(r["comment_behavior"] for r in rows),
        "hate_derived": collections.Counter(r["hate_derived"] for r in rows),
        "event_behavior": collections.Counter(e["behavior"] for r in rows for e in r["events"]),
        "target_state": collections.Counter(e["target_state"] for r in rows for e in r["events"]),
        "addressee_default_applied": sum(
            1 for r in rows for e in r["events"] if e["target_convention"]
        ),
        "dropped": dropped,
    }
    (OUT / "silver_core_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
