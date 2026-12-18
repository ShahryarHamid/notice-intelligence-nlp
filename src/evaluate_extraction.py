"""Evaluate rule-based extraction on the TEST split (needs outputs/corpus_with_splits.csv from train.py).
Dates: exact (month,day) set match -> P/R/F1. Action/audience: soft token-overlap P/R/F1 (+ hit rate @ F1>=0.5)."""
import json, re
import pandas as pd
from .extract import extract_all

def toks(s): return re.findall(r"[a-z0-9]+", str(s).lower())
def tok_prf(pred, ref):
    p, r = toks(pred), toks(ref)
    if not p or not r: return 0.0, 0.0, 0.0, 0, len(p), len(r)
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    pr, rc = common / len(p), common / len(r)
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0), common, len(p), len(r)

df = pd.read_csv("outputs/corpus_with_splits.csv")
te = df[df["split"] == "test"].fillna({"dates": "", "action": "", "audience": ""})
tp = fp = fn = 0; amb_total = amb_hit = 0; errors = []
A = dict(c=0, p=0, r=0, hit=0, n=0); U = dict(c=0, p=0, r=0, hit=0, n=0)
for _, row in te.iterrows():
    out = extract_all(row["text"])
    ref = {tuple(map(int, d.split("-")[1:])) for d in row["dates"].split("|") if d}
    pred = {(int(d["iso"][-5:-3]), int(d["iso"][-2:])) for d in out["dates"]}
    tp += len(ref & pred); fp += len(pred - ref); fn += len(ref - pred)
    if ref != pred: errors.append({"id": row["id"], "field": "dates", "ref": sorted(ref), "pred": sorted(pred)})
    if row["ambiguous"] == 1:
        amb_total += 1; amb_hit += bool(out["vague_time_phrases"])
    best = max(out["actions"], key=lambda a: tok_prf(a, row["action"])[2], default="")
    top_aud = out["audience"][0] if out["audience"] else ""
    for st, pred_text, ref_text, field in ((A, best, row["action"], "action"), (U, top_aud, row["audience"], "audience")):
        if not ref_text: continue   # no reference annotation for this field in this notice -> not scored
        _, _, f1, c, lp, lr = tok_prf(pred_text, ref_text)
        st["c"] += c; st["p"] += lp; st["r"] += lr; st["n"] += 1; st["hit"] += f1 >= 0.5
        if f1 < 0.5: errors.append({"id": row["id"], "field": field, "ref": ref_text, "pred": pred_text})
def prf(c, p, r):
    P, R = (c / p if p else 0), (c / r if r else 0); return round(P, 4), round(R, 4), round(2 * P * R / (P + R) if P + R else 0, 4)
res = {"n_test_notices": len(te),
       "dates": dict(zip(["precision", "recall", "f1"], prf(tp, tp + fp, tp + fn))),
       "action_token_level": dict(zip(["precision", "recall", "f1"], prf(A["c"], A["p"], A["r"]))) | {"hit_rate": round(A["hit"] / A["n"], 4)},
       "audience_token_level": dict(zip(["precision", "recall", "f1"], prf(U["c"], U["p"], U["r"]))) | {"hit_rate": round(U["hit"] / U["n"], 4)},
       "vague_phrase_flag_recall": round(amb_hit / amb_total, 4) if amb_total else None}
json.dump(res, open("outputs/extraction_eval.json", "w"), indent=2)
pd.DataFrame(errors).to_csv("outputs/extraction_errors.csv", index=False)
print(json.dumps(res, indent=2)); print("errors logged:", len(errors))
