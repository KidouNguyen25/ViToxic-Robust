"""Independent reproduction of ViHOS (EACL 2023) baselines.

Follows the paper's recipe: sequence tagging, XLM-R on syllables, PhoBERT on
VnCoreNLP-segmented words, BiLSTM-CRF; Adam/AdamW lr 2e-5, batch 8, 10 epochs,
character-level per-comment F1 (SemEval-2021 Task 5 style).
"""
import argparse, ast, json, os, random, re, subprocess, sys, time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

TAGS = ["O", "B-T", "I-T"]
T2I = {t: i for i, t in enumerate(TAGS)}
PLM = {
    "phobert_base": ("vinai/phobert-base", "word"),
    "phobert_large": ("vinai/phobert-large", "word"),
    "xlmr_base": ("xlm-roberta-base", "syllable"),
    "xlmr_large": ("xlm-roberta-large", "syllable"),
}


# ---------------------------------------------------------------- data
def load_split(data_dir, level, split):
    suf = "syllable" if level == "syllable" else "Word"
    bio = pd.read_csv(os.path.join(data_dir, f"{split}_BIO_{suf}.csv"), keep_default_na=False)
    raw = pd.read_csv(os.path.join(data_dir, f"{split}.csv"), keep_default_na=False)
    toks, tags = [], []
    for _, g in bio.groupby("sentence_id", sort=True):
        toks.append(g["Word"].astype(str).tolist())
        tags.append(g["Tag"].tolist())
    assert len(toks) == len(raw), (split, len(toks), len(raw))
    gold = [set(ast.literal_eval(s)) for s in raw["index_spans"]]
    return toks, tags, raw["content"].tolist(), gold


STRIP = ".,!?;:"


def tags_to_chars(content, tokens, tags, level):
    """Predicted tags -> character index set.

    Gold spans in ViHOS cover the token characters, drop edge punctuation and keep
    the space between two tokens of one span (B-T followed by I-T).
    """
    chars, cur, miss, prev_end, prev_tag = set(), 0, 0, None, "O"
    for tok, t in zip(tokens, tags):
        w = tok.replace("_", " ") if level == "word" else tok
        i = content.find(w, cur)
        if i < 0:
            m = re.compile(r"\s+".join(map(re.escape, w.split()))).search(content, cur) if w.strip() else None
            if m is None:
                miss += 1; prev_tag = "O"; continue
            i, e = m.start(), m.end()
        else:
            e = i + len(w)
        a, b = i, e
        while b > a and content[b - 1] in STRIP:
            b -= 1
        while a < b and content[a] in STRIP:
            a += 1
        if t != "O":
            chars |= {k for k in range(a, b) if not content[k].isspace()}
            if t == "I-T" and prev_tag != "O" and prev_end is not None:
                chars |= set(range(prev_end, a))
            prev_end = b
        prev_tag, cur = t, e
    return chars, miss


def char_f1(pred, gold):
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    inter = len(pred & gold)
    if inter == 0:
        return 0.0
    p, r = inter / len(pred), inter / len(gold)
    return 2 * p * r / (p + r)


def char_prf(pred, gold):
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    inter = len(pred & gold)
    p = inter / len(pred) if pred else 0.0
    r = inter / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(pred_chars, gold_chars, n_spans):
    """n_spans: number of gold spans per comment (B tags) for Single/Multiple buckets."""
    rows = [char_prf(p, g) for p, g in zip(pred_chars, gold_chars)]
    arr = np.array(rows)
    idx = {
        "all": np.arange(len(rows)),
        "clean": np.array([i for i, n in enumerate(n_spans) if n == 0]),
        "single": np.array([i for i, n in enumerate(n_spans) if n == 1]),
        "multi": np.array([i for i, n in enumerate(n_spans) if n >= 2]),
        "span_only": np.array([i for i, n in enumerate(n_spans) if n >= 1]),
    }
    res = {}
    for k, ii in idx.items():
        res[k] = {"n": int(len(ii)), "p": float(arr[ii, 0].mean()), "r": float(arr[ii, 1].mean()), "f1": float(arr[ii, 2].mean())}
    return res


def count_spans(tags):
    return sum(1 for t in tags if t == "B-T")


# ---------------------------------------------------------------- utils
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def prepare(data_dir, level):
    d = {}
    for sp in ["train", "dev", "test"]:
        toks, tags, content, gold = load_split(data_dir, level, sp)
        syl_tags = load_split(data_dir, "syllable", sp)[1]  # bucket by syllable-level span count (matches paper split sizes)
        d[sp] = dict(toks=toks, tags=tags, content=content, gold=gold, nspan=[count_spans(t) for t in syl_tags])
    return d


def decode_chars(split, pred_tags):
    out, miss = [], 0
    for content, toks, pt in zip(split["content"], split["toks"], pred_tags):
        c, m = tags_to_chars(content, toks, pt, split["_level"]); out.append(c); miss += m
    return out


# ---------------------------------------------------------------- PLM
class PLMData:
    def __init__(self, tok, split, max_len=256):
        self.items = []
        cls, sep, pad = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
        self.pad = pad
        for toks, tags in zip(split["toks"], split["tags"]):
            ids, labels, first = [cls], [-100], []
            for w, t in zip(toks, tags):
                pieces = tok.convert_tokens_to_ids(tok.tokenize(w)) or [tok.unk_token_id]
                if len(ids) + len(pieces) > max_len - 1:
                    first.append(None); continue
                first.append(len(ids))
                ids += pieces
                labels += [T2I[t]] + [-100] * (len(pieces) - 1)
            ids.append(sep); labels.append(-100)
            self.items.append((ids, labels, first))

    def batch(self, idxs):
        L = max(len(self.items[i][0]) for i in idxs)
        ids = torch.full((len(idxs), L), self.pad, dtype=torch.long)
        lab = torch.full((len(idxs), L), -100, dtype=torch.long)
        att = torch.zeros((len(idxs), L), dtype=torch.long)
        for r, i in enumerate(idxs):
            a, b, _ = self.items[i]
            ids[r, :len(a)] = torch.tensor(a); lab[r, :len(b)] = torch.tensor(b); att[r, :len(a)] = 1
        return ids, att, lab


@torch.no_grad()
def predict_plm(model, data, device, bs=64):
    model.eval()
    order = sorted(range(len(data.items)), key=lambda i: len(data.items[i][0]))
    preds = [None] * len(data.items)
    tot_loss, tot_n = 0.0, 0
    for s in range(0, len(order), bs):
        idxs = order[s:s + bs]
        ids, att, lab = data.batch(idxs)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            out = model(input_ids=ids.to(device), attention_mask=att.to(device))
        lg = out.logits.float()
        loss = nn.functional.cross_entropy(lg.view(-1, 3), lab.to(device).view(-1), ignore_index=-100, reduction="sum")
        tot_loss += loss.item(); tot_n += int((lab != -100).sum())
        am = lg.argmax(-1).cpu().tolist()
        for r, i in enumerate(idxs):
            first = data.items[i][2]
            preds[i] = [TAGS[am[r][f]] if f is not None else "O" for f in first]
    return preds, tot_loss / max(tot_n, 1)


def run_plm(name, seed, d, args, device):
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup
    mname, level = PLM[name]
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(mname)
    model = AutoModelForTokenClassification.from_pretrained(mname, num_labels=3).to(device)
    tr, dv, te = (PLMData(tok, d[s], args.max_len) for s in ["train", "dev", "test"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    n_steps = args.epochs * ((len(tr.items) + args.bs - 1) // args.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * n_steps), n_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    g = torch.Generator().manual_seed(seed)
    hist, best, best_state = [], -1.0, None
    t0 = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, args.epochs + 1):
        model.train(); te0 = time.time(); tl, tn = 0.0, 0
        perm = torch.randperm(len(tr.items), generator=g).tolist()
        for s in range(0, len(perm), args.bs):
            ids, att, lab = tr.batch(perm[s:s + args.bs])
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                out = model(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(out.loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            tl += out.loss.item(); tn += 1
        pt, dl = predict_plm(model, dv, device)
        m = evaluate(decode_chars(d["dev"], pt), d["dev"]["gold"], d["dev"]["nspan"])
        hist.append({"epoch": ep, "train_loss": tl / tn, "dev_loss": dl, "dev_all_f1": m["all"]["f1"],
                     "dev_single_f1": m["single"]["f1"], "dev_multi_f1": m["multi"]["f1"], "sec": time.time() - te0})
        print(name, seed, hist[-1], flush=True)
        if m["all"]["f1"] > best:
            best = m["all"]["f1"]; best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_sec = time.time() - t0
    vram = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0
    res = {"model": name, "hf_name": mname, "level": level, "seed": seed, "best_epoch": best_ep, "history": hist,
           "train_sec": train_sec, "peak_vram_mb": vram, "params": sum(p.numel() for p in model.parameters())}
    preds_out = {}
    for sel in ["last", "best_dev"]:
        if sel == "best_dev":
            model.load_state_dict(best_state)
        res[sel] = {}
        for sp, ds in [("dev", dv), ("test", te)]:
            pt, _ = predict_plm(model, ds, device)
            pc = decode_chars(d[sp], pt)
            res[sel][sp] = evaluate(pc, d[sp]["gold"], d[sp]["nspan"])
            if sp == "test":
                preds_out[sel] = [sorted(c) for c in pc]
    del model, opt, best_state
    torch.cuda.empty_cache()
    return res, preds_out


# ---------------------------------------------------------------- BiLSTM-CRF
class BiLSTMCRF(nn.Module):
    def __init__(self, vocab, emb, hid, drop, emb_init=None):
        super().__init__()
        from torchcrf import CRF
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        if emb_init is not None:
            self.emb.weight.data.copy_(torch.tensor(emb_init))
        self.d1, self.d2 = nn.Dropout(drop[0]), nn.Dropout(drop[1])
        self.lstm = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(2 * hid, 3)
        self.crf = CRF(3, batch_first=True)

    def emissions(self, x):
        return self.fc(self.d2(self.lstm(self.d1(self.emb(x)))[0]))

    def loss(self, x, y, mask):
        return -self.crf(self.emissions(x), y, mask=mask, reduction="mean")

    def decode(self, x, mask):
        return self.crf.decode(self.emissions(x), mask=mask)


def try_phow2v(level, vocab, dim=100):
    """Best effort PhoW2V load; returns (matrix or None, hits)."""
    import glob
    cands = glob.glob(f"/kaggle/input/**/*{'syllable' if level == 'syllable' else 'word'}*100*.txt", recursive=True)
    if not cands:
        return None, 0
    mat = np.random.uniform(-0.25, 0.25, (len(vocab), dim)).astype("float32"); hits = 0
    with open(cands[0], encoding="utf-8") as f:
        for line in f:
            p = line.rstrip().split(" ")
            if len(p) == dim + 1 and p[0] in vocab:
                mat[vocab[p[0]]] = np.asarray(p[1:], dtype="float32"); hits += 1
    return mat, hits


def run_bilstm(level, seed, d, args, device):
    set_seed(seed)
    cnt = Counter(w.lower() for t in d["train"]["toks"] for w in t)
    vocab = {"<pad>": 0, "<unk>": 1}
    for w in cnt:
        vocab[w] = len(vocab)
    mat, hits = try_phow2v(level, vocab)
    enc = lambda toks: [vocab.get(w.lower(), 1) for w in toks]
    model = BiLSTMCRF(len(vocab), 100, 60, (0.1, 0.1), mat).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def mk(sp, idxs):
        L = max(len(d[sp]["toks"][i]) for i in idxs)
        x = torch.zeros(len(idxs), L, dtype=torch.long); y = torch.zeros(len(idxs), L, dtype=torch.long); m = torch.zeros(len(idxs), L, dtype=torch.bool)
        for r, i in enumerate(idxs):
            e = enc(d[sp]["toks"][i]); n = len(e)
            x[r, :n] = torch.tensor(e); y[r, :n] = torch.tensor([T2I[t] for t in d[sp]["tags"][i]]); m[r, :n] = True
        return x.to(device), y.to(device), m.to(device)

    @torch.no_grad()
    def pred(sp):
        model.eval(); out = [None] * len(d[sp]["toks"])
        for s in range(0, len(out), 128):
            idxs = list(range(s, min(s + 128, len(out))))
            x, _, m = mk(sp, idxs)
            for i, p in zip(idxs, model.decode(x, m)):
                out[i] = [TAGS[k] for k in p]
        return out

    g = torch.Generator().manual_seed(seed)
    hist, best, best_state = [], -1.0, None
    t0 = time.time()
    for ep in range(1, 11):
        model.train(); tl = 0.0; nb = 0
        perm = torch.randperm(len(d["train"]["toks"]), generator=g).tolist()
        for s in range(0, len(perm), 64):
            x, y, m = mk("train", perm[s:s + 64])
            loss = model.loss(x, y, m)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tl += loss.item(); nb += 1
        m_ = evaluate(decode_chars(d["dev"], pred("dev")), d["dev"]["gold"], d["dev"]["nspan"])
        hist.append({"epoch": ep, "train_loss": tl / nb, "dev_all_f1": m_["all"]["f1"], "dev_single_f1": m_["single"]["f1"], "dev_multi_f1": m_["multi"]["f1"]})
        print("bilstm", level, seed, hist[-1], flush=True)
        if m_["all"]["f1"] > best:
            best, best_ep = m_["all"]["f1"], ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    res = {"model": f"bilstm_crf_{level}", "level": level, "seed": seed, "best_epoch": best_ep, "history": hist,
           "train_sec": time.time() - t0, "phow2v_hits": hits, "vocab": len(vocab), "params": sum(p.numel() for p in model.parameters())}
    preds_out = {}
    for sel in ["last", "best_dev"]:
        if sel == "best_dev":
            model.load_state_dict(best_state)
        res[sel] = {}
        for sp in ["dev", "test"]:
            pc = decode_chars(d[sp], pred(sp))
            res[sel][sp] = evaluate(pc, d[sp]["gold"], d[sp]["nspan"])
            if sp == "test":
                preds_out[sel] = [sorted(c) for c in pc]
    return res, preds_out


# ---------------------------------------------------------------- main
def oracle(d):
    out = {}
    for sp in ["train", "dev", "test"]:
        pc = decode_chars(d[sp], d[sp]["tags"])
        m = evaluate(pc, d[sp]["gold"], d[sp]["nspan"])
        out[sp] = {"all_f1": m["all"]["f1"], "span_only_f1": m["span_only"]["f1"], "n": m["all"]["n"]}
    return out


def env_info():
    import transformers
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", required=True)  # phobert_base xlmr_base ... bilstm_syllable bilstm_word
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="debug: truncate splits")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = {}
    for lv in ["syllable", "word"]:
        cache[lv] = prepare(args.data_dir, lv)
        for sp, s in cache[lv].items():
            s["_level"] = lv
            if args.limit:
                for k in ["toks", "tags", "content", "gold", "nspan"]:
                    s[k] = s[k][:args.limit]
    json.dump({"env": env_info(), "args": vars(args), "oracle": {lv: oracle(cache[lv]) for lv in cache}},
              open(os.path.join(args.out, "setup.json"), "w"), indent=1)
    print(open(os.path.join(args.out, "setup.json")).read(), flush=True)
    for name in args.models:
        for seed in args.seeds:
            fn = os.path.join(args.out, f"{name}_s{seed}.json")
            if os.path.exists(fn):
                continue
            try:
                if name.startswith("bilstm"):
                    lv = name.split("_")[1]
                    res, pr = run_bilstm(lv, seed, cache[lv], args, device)
                else:
                    res, pr = run_plm(name, seed, cache[PLM[name][1]], args, device)
            except Exception as e:  # keep going; record failure
                import traceback; traceback.print_exc()
                json.dump({"model": name, "seed": seed, "error": repr(e)}, open(fn + ".err", "w"))
                continue
            json.dump(res, open(fn, "w"), indent=1)
            json.dump(pr, open(os.path.join(args.out, f"{name}_s{seed}_test_preds.json"), "w"))
            print("DONE", name, seed, res["last"]["test"]["all"], res["best_dev"]["test"]["all"], flush=True)
