from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import shutil
import time
from pathlib import Path

import torch
import yaml

from vitoxic_robust.data.diacritics import strip_diacritics
from vitoxic_robust.models.dualsense import (
    BEHAVIORS,
    IGNORE,
    SPANS,
    TARGET_STATES,
    DualSenseConfig,
    DualSenseFS,
    load_pretrained_encoder,
    masked_loss,
)
from vitoxic_robust.tokenizer import ViToxicTokenizer, collate, train_tokenizer

SEVERITY = ("HARM", "ATTACK", "PROFANITY")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main_event(events: list[dict]) -> dict | None:
    for b in SEVERITY:
        for e in events:
            if e["behavior"] == b:
                return e
    return None


def comment_behavior(events: list[dict]) -> str:
    e = main_event(events)
    return e["behavior"] if e else "NORMAL"


def char_to_token_span(spans: list[tuple[int, int]], cs: int, ce: int) -> tuple[int, int]:
    hit = [i for i, (s, e) in enumerate(spans) if i > 0 and e > s and e > cs and s < ce]
    return (hit[0], hit[-1]) if hit else (IGNORE, IGNORE)


def build_labels(row: dict, token_spans: list[tuple[int, int]]) -> dict:
    events = row["events"]
    lab = {
        "behavior": BEHAVIORS.index(comment_behavior(events)),
        "target_state": IGNORE,
        "target_basis": [-1.0, -1.0],
        **dict.fromkeys(SPANS, (IGNORE, IGNORE)),
    }
    e = main_event(events)
    if e is None:
        return lab
    if e["target_state"] in TARGET_STATES:
        lab["target_state"] = TARGET_STATES.index(e["target_state"])

    bases = [x.get("target_basis") for x in events if x["behavior"] in ("ATTACK", "HARM")]
    if bases:
        known = all(b in ("NON_IDENTITY", "IDENTITY_BASED") for b in bases)
        lab["target_basis"] = [
            1.0 if "NON_IDENTITY" in bases else (0.0 if known else -1.0),
            1.0 if "IDENTITY_BASED" in bases else (0.0 if known else -1.0),
        ]

    def span(s: dict | None) -> tuple[int, int]:
        return char_to_token_span(token_spans, s["char_start"], s["char_end"]) if s else (IGNORE, IGNORE)

    trig = e["trigger_spans"]
    lab["trigger"] = span(trig[0]) if trig else (0, 0)
    lab["context"] = span(e.get("context_span"))
    if e.get("target_span"):
        lab["target"] = span(e["target_span"])
    elif e["target_state"] in ("IMPLICIT", "NO_TARGET"):
        lab["target"] = (0, 0)
    if e.get("basis_span"):
        lab["basis"] = span(e["basis_span"])
    elif e.get("target_basis") == "NON_IDENTITY":
        lab["basis"] = (0, 0)
    return lab


class Encoded:
    def __init__(self, rows: list[dict], tok: ViToxicTokenizer, max_tokens: int, max_chars: int):
        self.rows = rows
        self.items = []
        for r in rows:
            enc = tok.encode(r["text"], max_tokens=max_tokens)
            self.items.append(
                {
                    "enc": {"token_ids": enc["token_ids"], "token_char_span": enc["token_char_span"]},
                    "text": r["text"][:max_chars],
                    "labels": build_labels(r, enc["token_char_span"]),
                }
            )

    def batches(self, size: int, shuffle: bool, rng: random.Random):
        order = list(range(len(self.items)))
        if shuffle:
            rng.shuffle(order)
        for i in range(0, len(order), size):
            yield order[i : i + size]

    def tensors(
        self,
        idx: list[int],
        char_vocab: int,
        device: torch.device,
        alt: Encoded | None = None,
        alt_prob: float = 0.0,
        rng: random.Random | None = None,
    ):
        items = [
            alt.items[i] if alt is not None and rng.random() < alt_prob else self.items[i] for i in idx
        ]
        batch = [t.to(device) for t in collate([x["enc"] for x in items], [x["text"] for x in items], char_vocab)]
        labs = [x["labels"] for x in items]
        labels = {
            "behavior": torch.tensor([x["behavior"] for x in labs], device=device),
            "target_state": torch.tensor([x["target_state"] for x in labs], device=device),
            "target_basis": torch.tensor([x["target_basis"] for x in labs], device=device),
        }
        for name in SPANS:
            labels[name] = torch.tensor([x[name] for x in labs], device=device)
        return batch, labels


def best_span(start: torch.Tensor, end: torch.Tensor, max_len: int) -> tuple[int, int]:
    n = start.size(0)
    scores = start[:, None] + end[None, :]
    i = torch.arange(n, device=start.device)
    valid = (i[None, :] >= i[:, None]) & (i[None, :] - i[:, None] < max_len)
    scores = scores.masked_fill(~valid, float("-inf"))
    flat = int(scores.argmax())
    return flat // n, flat % n


def f1_report(gold: list[str], pred: list[str], labels: tuple[str, ...]) -> dict:
    out, f1s = {}, []
    for c in labels:
        tp = sum(g == c and p == c for g, p in zip(gold, pred, strict=True))
        fp = sum(g != c and p == c for g, p in zip(gold, pred, strict=True))
        fn = sum(g == c and p != c for g, p in zip(gold, pred, strict=True))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[c] = {"precision": prec, "recall": rec, "f1": f1, "support": sum(g == c for g in gold)}
        if out[c]["support"]:
            f1s.append(f1)
    acc = sum(g == p for g, p in zip(gold, pred, strict=True)) / max(1, len(gold))
    confusion = {g: {p: sum(a == g and b == p for a, b in zip(gold, pred, strict=True)) for p in labels} for g in labels}
    return {"macro_f1": sum(f1s) / max(1, len(f1s)), "accuracy": acc, "per_class": out, "confusion": confusion, "n": len(gold)}


@torch.no_grad()
def evaluate(model: DualSenseFS, data: Encoded, cfg: dict, device: torch.device) -> tuple[dict, list[dict]]:
    model.eval()
    preds = []
    rng = random.Random(0)
    for idx in data.batches(256, False, rng):
        batch, labels = data.tensors(idx, cfg["model"]["char_vocab_size"], device)
        out = model(*batch)
        beh_t, ident_t = model.decode(out)
        beh, ident = beh_t.tolist(), ident_t.tolist()
        local = out["behavior"].argmax(-1).tolist()
        for k, i in enumerate(idx):
            row = data.rows[i]
            b = BEHAVIORS[beh[k]]
            hate = "TRUE" if ident[k] else "FALSE"
            n_tok = int(batch[3][k].sum())
            s, e = best_span(out["trigger_start"][k, :n_tok], out["trigger_end"][k, :n_tok], cfg["training"]["max_span_tokens"])
            preds.append(
                {
                    "row": row,
                    "behavior": b,
                    "local_behavior": BEHAVIORS[local[k]],
                    "hate": hate,
                    "trigger_pred": (s, e),
                    "trigger_gold": tuple(labels["trigger"][k].tolist()),
                }
            )
    metrics = {}
    for src in sorted({p["row"]["source"] for p in preds}):
        ps = [p for p in preds if p["row"]["source"] == src]
        gold = [comment_behavior(p["row"]["events"]) for p in ps]
        m = f1_report(gold, [p["behavior"] for p in ps], BEHAVIORS)
        known = [p for p in ps if p["row"]["hate_derived"] in ("TRUE", "FALSE")]
        m["macro_f1_local_decode"] = f1_report(gold, [p["local_behavior"] for p in ps], BEHAVIORS)["macro_f1"]
        m["hate"] = f1_report([p["row"]["hate_derived"] for p in known], [p["hate"] for p in known], ("TRUE", "FALSE"))["per_class"]["TRUE"]
        overlap = []
        for p in ps:
            gs, ge = p["trigger_gold"]
            if gs in (IGNORE, 0):
                continue
            g, q = set(range(gs, ge + 1)), set(range(p["trigger_pred"][0], p["trigger_pred"][1] + 1))
            q.discard(0)
            tp = len(g & q)
            overlap.append(2 * tp / (len(g) + len(q)) if tp else 0.0)
        m["trigger_token_f1"] = sum(overlap) / len(overlap) if overlap else None
        metrics[src] = m
    model.train()
    return metrics, preds


def run(cfg: dict, out_dir: Path, limit: int | None = None) -> dict:
    set_seed(cfg["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(cfg["data"]["path"])
    rows = [json.loads(x) for x in data_path.read_text(encoding="utf-8").splitlines()]
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "dev", "test")}
    train_sources = cfg["data"].get("train_sources")
    if train_sources:
        split["train"] = [r for r in split["train"] if r["source"] in train_sources]
    if limit:
        split = {s: v[:limit] for s, v in split.items()}

    pre = cfg["model"].get("pretrained")
    if pre:
        rev = cfg["model"].get("pretrained_revision")
        tcfg_tok = cfg["tokenizer"]
        tok = ViToxicTokenizer.from_hub(
            pre, tcfg_tok["hub_file"], rev, id_offset=tcfg_tok["id_offset"],
            cls_id=tcfg_tok["cls_id"], eos_id=tcfg_tok["eos_id"], unk_id=tcfg_tok["unk_id"],
        )
        shutil.copy(tok.model_path, out_dir / "tokenizer.model")
    else:
        tok_path = train_tokenizer(
            [("train", r["text"]) for r in split["train"]],
            out_dir / "tokenizer",
            vocab_size=cfg["tokenizer"]["vocab_size"],
            model_type=cfg["tokenizer"]["model_type"],
        )
        tok = ViToxicTokenizer(tok_path)
    enc = {s: Encoded(v, tok, cfg["data"]["max_tokens"], cfg["data"]["max_chars"]) for s, v in split.items()}

    mcfg = DualSenseConfig(
        char_vocab_size=cfg["model"]["char_vocab_size"],
        subword_vocab_size=tok.vocab_size,
        d_model=cfg["model"]["d_model"],
        **{k: cfg["model"][k] for k in ("n_layers", "n_heads", "ffn_dim") if k in cfg["model"]},
        dropout=cfg["model"]["dropout"],
        max_tokens=cfg["data"]["max_tokens"],
        encoder_layer=cfg["model"].get("encoder_layer", -1),
        global_scoring=cfg["model"].get("global_scoring", False),
        pooling=cfg["model"].get("pooling", "cls"),
    )
    encoder = load_pretrained_encoder(pre, cfg["model"].get("pretrained_revision")) if pre else None
    model = DualSenseFS(mcfg, encoder).to(device)
    tcfg = cfg["training"]
    counts = torch.bincount(torch.tensor([x["labels"]["behavior"] for x in enc["train"].items]), minlength=len(BEHAVIORS)).float()
    class_w = (counts.sum() / counts.clamp(min=1)).sqrt()
    class_w = (class_w / class_w.mean()).to(device)

    if pre:
        old = [p for n, p in model.named_parameters() if n.startswith("subword_encoder.model.")]
        new = [p for n, p in model.named_parameters() if not n.startswith("subword_encoder.model.")]
        groups = [{"params": old, "lr": tcfg["encoder_lr"]}, {"params": new, "lr": tcfg["lr"]}]
    else:
        groups = model.parameters()
    opt = torch.optim.AdamW(groups, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    steps = tcfg["epochs"] * math.ceil(len(enc["train"].items) / tcfg["batch_size"])
    warm = max(1, int(steps * tcfg["warmup_ratio"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm))
    )
    select_source = cfg["training"].get("select_source", "REAL_VIHSD_VIHOS")
    smoothing = tcfg.get("label_smoothing", 0.0)
    strip_prob = tcfg.get("strip_diacritics_prob", 0.0)
    train_alt = None
    if strip_prob > 0:
        stripped_rows = [{**r, "text": strip_diacritics(r["text"])} for r in split["train"]]
        train_alt = Encoded(stripped_rows, tok, cfg["data"]["max_tokens"], cfg["data"]["max_chars"])
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = random.Random(cfg["seed"])
    log, best, best_epoch = [], -1.0, -1
    t0 = time.time()
    for epoch in range(1, tcfg["epochs"] + 1):
        total, nb = 0.0, 0
        for idx in enc["train"].batches(tcfg["batch_size"], True, rng):
            batch, labels = enc["train"].tensors(idx, mcfg.char_vocab_size, device, train_alt, strip_prob, rng)
            with torch.autocast(device.type, enabled=use_amp):
                out = model(*batch)
            out = {k: v.float() for k, v in out.items()}
            loss = masked_loss(
                out, labels, tcfg["loss_weights"], behavior_class_weight=class_w, label_smoothing=smoothing
            )["total"]
            if model.global_scorer is not None:
                loss = loss + tcfg.get("global_weight", 1.0) * model.global_scorer.loss(
                    out, labels, tcfg.get("global_margin", 0.0)
                )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, nb = total + loss.item(), nb + 1
        dev_metrics, dev_preds = evaluate(model, enc["dev"], cfg, device)
        dev_f1 = selection_macro_f1(dev_preds, select_source)
        entry = {"epoch": epoch, "train_loss": total / max(1, nb), "dev_macro_f1_all": dev_f1,
                 "dev": {s: {"macro_f1": m["macro_f1"], "trigger_token_f1": m["trigger_token_f1"]} for s, m in dev_metrics.items()},
                 "seconds": round(time.time() - t0, 1)}
        log.append(entry)
        print(json.dumps(entry))  # noqa: T201
        if dev_f1 > best:
            best, best_epoch = dev_f1, epoch
            torch.save(model.state_dict(), out_dir / "best.pt")

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    results = {
        "selected_epoch": best_epoch,
        "selection_metric": f"dev behavior macro-F1 ({select_source or 'all sources'})",
    }
    for s in ("dev", "test"):
        changed = [r for r in split[s] if strip_diacritics(r["text"]) != r["text"]]
        stripped = [{**r, "text": strip_diacritics(r["text"])} for r in changed]
        sets = {"original": changed, "stripped": stripped}
        results[f"{s}_diacritics_slice"] = {"n": len(changed)}
        for name, subset in sets.items():
            if subset:
                data = Encoded(subset, tok, cfg["data"]["max_tokens"], cfg["data"]["max_chars"])
                results[f"{s}_diacritics_slice"][name] = evaluate(model, data, cfg, device)[0]
    pred_rows = []
    for s in ("dev", "test"):
        metrics, preds = evaluate(model, enc[s], cfg, device)
        results[s] = metrics
        for p in preds:
            pred_rows.append({
                "example_id": p["row"]["id"], "gold_label": comment_behavior(p["row"]["events"]),
                "predicted_label": p["behavior"], "model_name": cfg["model_name"], "split": s, "seed": cfg["seed"],
                "source": p["row"]["source"], "gold_hate": p["row"]["hate_derived"], "predicted_hate": p["hate"],
            })
    with (out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pred_rows[0]))
        w.writeheader()
        w.writerows(pred_rows)
    meta = {
        "config": cfg,
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "rows": {s: len(v) for s, v in split.items()},
        "limit": limit,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "python": platform.python_version(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": round(time.time() - t0, 1),
        "log": log,
    }
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return results


def selection_macro_f1(preds: list[dict], source: str | None) -> float:
    chosen = [p for p in preds if source is None or p["row"]["source"] == source]
    gold = [comment_behavior(p["row"]["events"]) for p in chosen]
    return f1_report(gold, [p["behavior"] for p in chosen], BEHAVIORS)["macro_f1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", help="override data.path")
    ap.add_argument("--epochs", type=int, help="override training.epochs")
    ap.add_argument("--limit", type=int, help="smoke test: first N rows per split")
    ap.add_argument("--build-info", help="JSON with commit SHA etc., copied into run_meta.json")
    ap.add_argument("--require-gpu", action="store_true", help="fail instead of falling back to CPU")
    args = ap.parse_args()
    if args.require_gpu and not torch.cuda.is_available():
        raise SystemExit("--require-gpu set but torch.cuda.is_available() is False")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.data:
        cfg["data"]["path"] = args.data
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    out = Path(args.out)
    results = run(cfg, out, args.limit)
    if args.build_info:
        meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
        meta["build_info"] = json.loads(Path(args.build_info).read_text(encoding="utf-8"))
        (out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({s: {src: round(m["macro_f1"], 4) for src, m in results[s].items()} for s in ("dev", "test")}))  # noqa: T201


if __name__ == "__main__":
    main()
