from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_agreement import NAMES, f1, spans  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vitoxic_robust.data.rdn import to_dual_span  # noqa: E402

P = Path("data/pilot")


def locate(text: str, sub: str | None) -> dict | None:
    if not sub:
        return None
    i = text.find(sub)
    return {**to_dual_span(text, i, i + len(sub)), "text": sub} if i >= 0 else None


def convert(text: str, e: dict) -> dict:
    return {
        "behavior": e["behavior"],
        "trigger_spans": [s for s in (locate(text, t) for t in e.get("trigger", [])) if s],
        "context_span": locate(text, e.get("context")),
        "target_state": e.get("target_state"),
        "target_span": locate(text, e.get("target_text")),
        "target_basis": e.get("target_basis"),
        "basis_span": locate(text, e.get("basis_text")),
        "hate": e.get("hate"),
        "confidence": e.get("confidence"),
    }


def summary(events: list[dict]) -> str:
    return " ; ".join(
        f"{e['behavior']}/{e.get('target_state')}/{e.get('target_basis')}/hate={e.get('hate')}"
        f" trig={e.get('trigger')}"
        for e in events
    ) or "NORMAL"


def main() -> None:
    texts = {}
    for line in (P / "pilot_input.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        texts[r["pid"]] = r["text"]
    key = json.loads((P / "pilot_key.json").read_text())
    ann = {
        n: {r["pid"]: r["events"] for r in json.loads((P / f"annotator_{n}.json").read_text(encoding="utf-8"))}
        for n in NAMES
    }
    adj = {r["pid"]: r for r in json.loads((P / "adjudicated.json").read_text(encoding="utf-8"))}
    disagree = {r["pid"] for r in json.loads((P / "disagreements.json").read_text(encoding="utf-8"))}

    rows, sheet = [], []
    for pid, text in texts.items():
        if pid in disagree and pid in adj:
            events, status, note = adj[pid]["events"], "ADJUDICATED", adj[pid]["critique"]
        else:
            trig = {n: spans(text, [t for e in ann[n][pid] for t in e.get("trigger", [])]) for n in NAMES}
            best = max(NAMES, key=lambda n: sum(f1(trig[n], trig[m]) for m in NAMES if m != n))
            events, status, note = ann[best][pid], "UNANIMOUS_FIELDS", f"medoid={best}"
            if pid in disagree:
                status = "DISAGREE_NOT_ADJUDICATED"
        rows.append(
            {
                "pid": pid,
                "example_id": key[pid],
                "text": text,
                "events": [convert(text, e) for e in events],
                "status": status,
                "label_tier": "AI_PILOT_UNREVIEWED",
                "annotators": "3 independent AI annotators; critic AI for disagreements",
            }
        )
        sheet.append(
            {
                "pid": pid,
                "status": status,
                "text": text,
                "final": summary(events),
                "A": summary(ann["A"][pid]) if status != "UNANIMOUS_FIELDS" else "",
                "B": summary(ann["B"][pid]) if status != "UNANIMOUS_FIELDS" else "",
                "C": summary(ann["C"][pid]) if status != "UNANIMOUS_FIELDS" else "",
                "critic_note": note,
                "human_verdict": "",
            }
        )
    with (P / "pilot_final.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (P / "review_sheet.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    counts = {s: sum(r["status"] == s for r in rows) for s in {r["status"] for r in rows}}
    n_hate = sum(any(e["hate"] == "TRUE" for e in r["events"]) for r in rows)
    print(counts, "hate TRUE:", n_hate)  # noqa: T201


if __name__ == "__main__":
    main()
