from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_silver_core import CONVENTION, addressee_default  # noqa: E402
from pilot_merge import convert  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vitoxic_robust.data.rdn import normalize  # noqa: E402

P = Path("data/pilot")
ORDER = ("HARM", "ATTACK", "PROFANITY")


def resolve(text: str, sub: str | None) -> str | None:
    if not sub or sub in text:
        return sub
    rdn = normalize(text)
    norm_sub = normalize(sub).normalized_text
    i = rdn.normalized_text.find(norm_sub)
    if i < 0:
        return None
    a, b = rdn.raw_span(i, i + len(norm_sub))
    return text[a:b]


def comment_behavior(events: list[dict]) -> str:
    return next((b for b in ORDER if any(e["behavior"] == b for e in events)), "NORMAL")


def short(events: list[dict]) -> str:
    return " ; ".join(
        f"{e['behavior']}/{e['target_state']}/{e['target_basis']}/hate={e['hate']}"
        f" trig={[t['text'] for t in e['trigger_spans']]}"
        f" target={(e['target_span'] or {}).get('text')}"
        for e in events
    ) or "NORMAL"


def main() -> None:
    review = json.loads((P / "expert_review.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (P / "pilot_final.jsonl").read_text(encoding="utf-8").splitlines()]
    errors = []
    sheet = []
    for r in rows:
        before = r["events"]
        change = review["changes"].get(r["pid"])
        if change:
            for e in change["events"]:
                e["trigger"] = [resolve(r["text"], t) for t in e["trigger"]]
                for k in ("context", "target_text", "basis_text"):
                    e[k] = resolve(r["text"], e[k]) if e[k] else None
                    if change["events"] and e[k] is None and k == "context":
                        errors.append(f"{r['pid']}: context not found")
                if None in e["trigger"]:
                    errors.append(f"{r['pid']}: trigger not found")
            r["events"] = [convert(r["text"], e) for e in change["events"]]
            r["status"] += "+EXPERT_REVISED"
        defaulted = []
        for e in r["events"]:
            e["target_convention"] = None
            if r["pid"] not in review["addressee_default_exceptions"] and e["context_span"]:
                state, applied = addressee_default(e["behavior"], e["target_state"], e["context_span"]["text"])
                if applied:
                    e["target_state"], e["target_convention"] = state, CONVENTION
                    defaulted.append(e["behavior"])
            e["target_source"] = "SELF" if e["target_state"] in ("EXPLICIT", "IMPLICIT") else "NONE"
        flag = review["flag_for_human"].get(r["pid"], "")
        r["comment_behavior"] = comment_behavior(r["events"])
        hates = [e["hate"] for e in r["events"]]
        r["hate_derived"] = "TRUE" if "TRUE" in hates else ("UNKNOWN" if "UNKNOWN" in hates else "FALSE")
        r["label_tier"] = "AI_PILOT_UNREVIEWED"
        sheet.append(
            {
                "pid": r["pid"],
                "text": r["text"],
                "comment_behavior": r["comment_behavior"],
                "hate": r["hate_derived"],
                "final_events": short(r["events"]),
                "changed_from": short(before) if change else "",
                "change_reason": change["reason"] if change else "",
                "convention": f"{CONVENTION}: UNKNOWN -> IMPLICIT" if defaulted else "",
                "needs_human_attention": flag,
                "human_verdict": "",
            }
        )
    if errors:
        raise SystemExit("\n".join(errors))
    with (P / "pilot_final_v3.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (P / "review_sheet_v3.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    from collections import Counter

    changed = sum(1 for s in sheet if s["changed_from"])
    flags = sum(1 for s in sheet if s["needs_human_attention"])
    print("changed:", changed, "flags:", flags)  # noqa: T201
    print(Counter(r["comment_behavior"] for r in rows), Counter(r["hate_derived"] for r in rows))  # noqa: T201


if __name__ == "__main__":
    main()
