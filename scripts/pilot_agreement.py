from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

P = Path("data/pilot")
ORDER = ["HARM", "ATTACK", "PROFANITY", "NORMAL"]
NAMES = ["A", "B", "C"]


def spans(text: str, subs: list[str] | None) -> set[int]:
    chars: set[int] = set()
    for s in subs or []:
        i = text.find(s) if s else -1
        if i >= 0:
            chars.update(range(i, i + len(s)))
    return chars


def comment_fields(text: str, events: list[dict]) -> dict:
    beh = next((b for b in ORDER[:3] if any(e["behavior"] == b for e in events)), "NORMAL")
    hates = [e.get("hate") for e in events]
    hate = "TRUE" if "TRUE" in hates else ("UNKNOWN" if "UNKNOWN" in hates else "FALSE")
    return {
        "behavior": beh,
        "n_events": str(len(events)),
        "hate": hate,
        "target_state": "|".join(sorted({e.get("target_state", "") for e in events})) or "-",
        "target_basis": "|".join(sorted({e.get("target_basis", "") for e in events})) or "-",
        "trigger": spans(text, [t for e in events for t in e.get("trigger", [])]),
    }


def alpha_nominal(units: list[list[str]]) -> float:
    coinc: Counter = Counter()
    for vals in units:
        m = len(vals)
        for a, b in itertools.permutations(range(m), 2):
            coinc[(vals[a], vals[b])] += 1 / (m - 1)
    n_c: Counter = Counter()
    for (a, _), v in coinc.items():
        n_c[a] += v
    n = sum(n_c.values())
    d_o = sum(v for (a, b), v in coinc.items() if a != b) / n
    d_e = sum(n_c[a] * n_c[b] for a in n_c for b in n_c if a != b) / (n * (n - 1))
    return 1.0 if d_e == 0 else 1 - d_o / d_e


def f1(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    tp = len(a & b)
    return 0.0 if tp == 0 else 2 * tp / (len(a) + len(b))


def main() -> None:
    texts = {}
    for line in (P / "pilot_input.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        texts[r["pid"]] = r["text"]
    ann = {n: {r["pid"]: r["events"] for r in json.loads((P / f"annotator_{n}.json").read_text(encoding="utf-8"))} for n in NAMES}
    fields = {pid: {n: comment_fields(texts[pid], ann[n].get(pid, [])) for n in NAMES} for pid in texts}

    report = {}
    for key in ("behavior", "n_events", "hate", "target_state", "target_basis"):
        report[f"alpha_{key}"] = round(alpha_nominal([[fields[p][n][key] for n in NAMES] for p in texts]), 3)
        report[f"unanimous_{key}"] = sum(len({fields[p][n][key] for n in NAMES}) == 1 for p in texts)
    pair = [f1(fields[p][a]["trigger"], fields[p][b]["trigger"]) for p in texts for a, b in itertools.combinations(NAMES, 2)]
    report["trigger_char_f1_pairwise_mean"] = round(sum(pair) / len(pair), 3)
    report["n"] = len(texts)

    dis = []
    for p in texts:
        if any(len({fields[p][n][k] for n in NAMES}) > 1 for k in ("behavior", "n_events", "hate", "target_state", "target_basis")):
            dis.append({"pid": p, "text": texts[p], "annotations": {n: ann[n].get(p, []) for n in NAMES}})
    (P / "disagreements.json").write_text(json.dumps(dis, ensure_ascii=False, indent=1), encoding="utf-8")
    report["comments_with_any_disagreement"] = len(dis)
    (P / "agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
