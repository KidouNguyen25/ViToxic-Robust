from __future__ import annotations

import csv
import glob
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline, make_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_silver_core import PROFANE, sentence_span  # noqa: E402
from pilot_apply_review import resolve  # noqa: E402
from pilot_merge import convert  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vitoxic_robust.data.rdn import normalize, to_dual_span  # noqa: E402

TOTAL = 10_000
SEED = 42
OUT = Path("data/dataset_10k")
ORDER = ("HARM", "ATTACK", "PROFANITY")
SYNTH_SPLIT = {"G": "dev", "H": "test"}
CLEAN_EVAL = {"dev": 400, "test": 900}
BEHAVIORS = {"PROFANITY", "ATTACK", "HARM"}
STATES = {"EXPLICIT", "IMPLICIT", "NO_TARGET", "UNKNOWN"}
BASES = {"NON_IDENTITY", "IDENTITY_BASED", "UNKNOWN", "NONE", None}
HATES = {"TRUE", "FALSE", "UNKNOWN"}
BODY_ONLY = re.compile(r"lùn|béo|mập|mâm|phệ", re.I)
MAYBE_RACIAL = re.compile(r"híp|xếch", re.I)


def comment_behavior(events: list[dict]) -> str:
    return next((b for b in ORDER if any(e["behavior"] == b for e in events)), "NORMAL")


def hate_of(events: list[dict]) -> str:
    h = [e.get("hate") for e in events]
    return "TRUE" if "TRUE" in h else ("UNKNOWN" if "UNKNOWN" in h else "FALSE")


def minimal_context(text: str, e: dict) -> str:
    if e["context"] != text:
        return e["context"]
    spans = [(text.find(t), text.find(t) + len(t)) for t in e["trigger"] if t]
    if e.get("target_text"):
        i = text.find(e["target_text"])
        spans.append((i, i + len(e["target_text"])))
    if not spans:
        return text
    a = sentence_span(text, min(x for x, _ in spans))[0]
    b = sentence_span(text, max(y for _, y in spans) - 1)[1]
    ctx = text[a:b].strip()
    return ctx or text


def load_real() -> list[dict]:
    silver = [json.loads(x) for x in Path("data/processed/silver_core_v1.jsonl").read_text(encoding="utf-8").splitlines()]
    pilot = {
        r["example_id"]: r
        for r in (json.loads(x) for x in Path("data/pilot/pilot_final_v3.jsonl").read_text(encoding="utf-8").splitlines())
    }
    review = json.loads(Path("data/pilot/expert_review.json").read_text(encoding="utf-8"))
    rows = []
    for r in silver:
        p = pilot.get(r["example_id"])
        if p:
            events, tier = p["events"], "AI_PILOT_REVIEWED"
            flag = review["flag_for_human"].get(p["pid"])
            reasons = [f"pilot: {flag}"] if flag else []
        else:
            events, tier, reasons = r["events"], "SILVER_RULE", []
            for e in events:
                attack = e["behavior"] in ("ATTACK", "HARM")
                basis = e["target_basis"]
                e["hate"] = (
                    "TRUE" if attack and basis == "IDENTITY_BASED"
                    else "UNKNOWN" if attack and basis is None else "FALSE"
                )
        rows.append(
            {
                "id": r["example_id"],
                "source": "REAL_VIHSD_VIHOS",
                "split": r["split"],
                "text": r["text"],
                "legacy_vihsd_label": r["legacy_vihsd_label"],
                "events": events,
                "phenomena": [],
                "label_tier": tier,
                "reasons": reasons,
            }
        )
    return rows


def load_clean_eval(real: list[dict], rng: random.Random) -> list[dict]:
    import pandas as pd

    def key(t: str) -> str:
        return normalize(t).normalized_text.casefold()

    splits = {s: pd.read_csv(f"data/raw/vihsd/{s}.csv", keep_default_na=False) for s in ("train", "dev", "test")}
    taken = {key(r["text"]) for r in real}
    owner: dict[str, set[str]] = {}
    for s, df in splits.items():
        for t in df.free_text.astype(str):
            owner.setdefault(key(t), set()).add(s)
    rows = []
    for s, n in CLEAN_EVAL.items():
        df = splits[s]
        cands = []
        for i, (t, lab) in enumerate(zip(df.free_text.astype(str), df.label_id, strict=True)):
            k = key(t)
            if lab == 0 and t.strip() and k not in taken and owner[k] == {s}:
                taken.add(k)
                cands.append((i, t))
        for i, t in rng.sample(cands, n):
            rows.append(
                {
                    "id": f"vihsd-{s}-{i}",
                    "source": "REAL_VIHSD_VIHOS",
                    "split": s,
                    "text": t,
                    "legacy_vihsd_label": "CLEAN",
                    "events": [],
                    "phenomena": [],
                    "label_tier": "VIHSD_CLEAN",
                    "reasons": [],
                }
            )
    return rows


def load_synthetic() -> tuple[list[dict], Counter]:
    rows, dropped = [], Counter()
    seen: set[str] = set()
    verify: dict[str, dict] = {}
    for f in sorted(glob.glob("data/synthetic/verify_*.json")):
        for v in json.loads(Path(f).read_text(encoding="utf-8")):
            verify[v["sid"]] = v
    for f in sorted(glob.glob("data/synthetic/batch_*.json")):
        batch = Path(f).stem.split("_")[1]
        for item in json.loads(Path(f).read_text(encoding="utf-8")):
            text = item.get("text", "")
            key = normalize(text).normalized_text.casefold()
            if not text.strip() or key in seen:
                dropped["empty_or_duplicate"] += 1
                continue
            events, bad, fixes = [], False, []
            for e in item.get("events", []):
                if (
                    e.get("behavior") not in BEHAVIORS
                    or e.get("target_state") not in STATES
                    or e.get("target_basis") not in BASES
                    or e.get("hate") not in HATES
                ):
                    bad = True
                    break
                e = dict(e)
                e["trigger"] = [resolve(text, t) for t in e.get("trigger", [])]
                for k in ("context", "target_text", "basis_text"):
                    e[k] = resolve(text, e.get(k)) if e.get(k) else None
                if None in e["trigger"] or not e["context"]:
                    bad = True
                    break
                e["context"] = minimal_context(text, e)
                ev = convert(text, e)
                ev["target_source"] = "SELF" if ev["target_state"] in ("EXPLICIT", "IMPLICIT") else "NONE"
                basis = e.get("basis_text") or ""
                if ev["target_basis"] == "IDENTITY_BASED" and BODY_ONLY.search(basis):
                    if MAYBE_RACIAL.search(basis):
                        fixes.append("review: appearance or racial basis?")
                    else:
                        ev["target_basis"], ev["hate"], ev["basis_span"] = "NON_IDENTITY", "FALSE", None
                        fixes.append("basis IDENTITY_BASED -> NON_IDENTITY (appearance only)")
                events.append(ev)
            if bad:
                dropped["invalid_label_or_span"] += 1
                continue
            phen = []
            for p in item.get("phenomena", []):
                sub = resolve(text, p.get("text"))
                if sub:
                    i = text.find(sub)
                    phen.append({"tag": p.get("tag"), **to_dual_span(text, i, i + len(sub)), "text": sub})
            seen.add(key)
            reasons = [f for f in fixes if f.startswith("review")]
            low = item.get("confidence") == "low" or any(e.get("confidence") == "low" for e in events)
            if low:
                reasons.append("generator marked low confidence")
            v = verify.get(item["sid"])
            if v:
                if v.get("behavior") != comment_behavior(events):
                    reasons.append(f"blind verifier says {v.get('behavior')}")
                if v.get("hate") in HATES and v.get("hate") != hate_of(events):
                    reasons.append(f"blind verifier hate={v.get('hate')}")
                if v.get("confidence") == "low":
                    reasons.append("blind verifier low confidence")
            rows.append(
                {
                    "id": f"syn-{item['sid']}",
                    "source": "SYNTHETIC_AI",
                    "split": SYNTH_SPLIT.get(batch, "train"),
                    "text": text,
                    "legacy_vihsd_label": None,
                    "events": events,
                    "phenomena": phen,
                    "label_tier": "SYNTHETIC_AI",
                    "design": item.get("design"),
                    "label_fixes": [f for f in fixes if not f.startswith("review")],
                    "reasons": reasons,
                }
            )
    return rows, dropped


def flag_real(rows: list[dict]) -> None:
    for r in rows:
        if r["label_tier"] != "SILVER_RULE":
            continue
        for e in r["events"]:
            toks = [t for s in e["trigger_spans"] for t in normalize(s["text"]).normalized_text.lower().split()]
            if e["behavior"] == "HARM":
                r["reasons"].append("HARM from keyword rule only")
            if e["hate"] == "TRUE":
                r["reasons"].append("IDENTITY_BASED from keyword rule only")
            if e["behavior"] == "ATTACK" and toks and all(t.strip(".,!?") in PROFANE for t in toks):
                r["reasons"].append("profanity-only trigger labeled ATTACK")

    texts = [normalize(r["text"]).normalized_text for r in rows]
    y = np.array([comment_behavior(r["events"]) for r in rows])
    train = np.array([r["split"] == "train" for r in rows])
    model = make_pipeline(
        make_union(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        ),
        LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"),
    )
    idx_train = np.where(train)[0]
    proba = np.zeros((len(rows), len(set(y))))
    oof = cross_val_predict(model, [texts[i] for i in idx_train], y[idx_train], cv=5, method="predict_proba")
    classes = np.array(sorted(set(y[idx_train])))
    proba[idx_train] = oof
    model.fit([texts[i] for i in idx_train], y[idx_train])
    idx_eval = np.where(~train)[0]
    proba[idx_eval] = model.predict_proba([texts[i] for i in idx_eval])
    for i, r in enumerate(rows):
        given = list(classes).index(y[i])
        top = int(proba[i].argmax())
        if top != given and proba[i][given] < 0.15 and proba[i][top] >= 0.6:
            r["reasons"].append(f"classifier disagrees: {classes[top]} p={proba[i][top]:.2f}")


def summarize(events: list[dict]) -> str:
    return " ; ".join(
        f"{e['behavior']}/{e['target_state']}/{e.get('target_basis')}/hate={e.get('hate')}"
        f" trig={[t['text'] for t in e['trigger_spans']]}"
        f" target={(e.get('target_span') or {}).get('text')}"
        for e in events
    ) or "NORMAL"


def main() -> None:
    rng = random.Random(SEED)
    real = load_real()
    real += load_clean_eval(real, rng)
    synth, dropped = load_synthetic()
    real_keys = {normalize(r["text"]).normalized_text.casefold() for r in real}
    kept = [r for r in synth if normalize(r["text"]).normalized_text.casefold() not in real_keys]
    dropped["same_text_as_real_comment"] = len(synth) - len(kept)
    synth = kept
    keep_eval = [r for r in real if r["split"] != "train"]
    pilot = [r for r in real if r["label_tier"] == "AI_PILOT_REVIEWED"]
    eval_keys = {normalize(r["text"]).normalized_text.casefold() for r in real if r["split"] != "train"}
    pool, seen_pool = [], set()
    for r in real:
        k = normalize(r["text"]).normalized_text.casefold()
        if r["split"] == "train" and r["label_tier"] == "SILVER_RULE" and k not in eval_keys and k not in seen_pool:
            seen_pool.add(k)
            pool.append(r)
    n_train = TOTAL - len(synth) - len(keep_eval) - len(pilot)
    by_class: dict[str, list[dict]] = {}
    for r in pool:
        by_class.setdefault(comment_behavior(r["events"]), []).append(r)
    sampled = []
    for _, items in sorted(by_class.items()):
        k = round(n_train * len(items) / len(pool))
        sampled += rng.sample(items, min(k, len(items)))
    rest = [r for r in pool if r not in sampled]
    sampled += rng.sample(rest, max(0, n_train - len(sampled)))
    real_sel = keep_eval + pilot + sampled[:n_train]
    flag_real(real_sel)
    rows = real_sel + synth

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "dataset_10k.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            r["comment_behavior"] = comment_behavior(r["events"])
            r["hate_derived"] = hate_of(r["events"])
            r["need_review"] = bool(r["reasons"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "dataset_10k.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["need_review", "review_reason", "id", "source", "split", "text", "comment_behavior",
                    "hate", "events", "phenomena", "legacy_vihsd_label", "human_verdict"])
        for r in sorted(rows, key=lambda r: (not r["need_review"], r["source"], r["id"])):
            w.writerow([
                "x" if r["need_review"] else "",
                " | ".join(dict.fromkeys(r["reasons"])),
                r["id"], r["source"], r["split"], r["text"], r["comment_behavior"], r["hate_derived"],
                summarize(r["events"]),
                "; ".join(f"{p['tag']}:{p['text']}" for p in r["phenomena"]),
                r["legacy_vihsd_label"] or "",
                "",
            ])
    summary = {
        "rows": len(rows),
        "by_source_split": Counter(f"{r['source']}/{r['split']}" for r in rows),
        "comment_behavior": Counter(f"{r['source']}/{r['comment_behavior']}" for r in rows),
        "hate": Counter(f"{r['source']}/{r['hate_derived']}" for r in rows),
        "need_review": Counter(r["source"] for r in rows if r["need_review"]),
        "review_reasons": Counter(x.split(":")[0] for r in rows for x in dict.fromkeys(r["reasons"])),
        "synthetic_dropped": dropped,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
