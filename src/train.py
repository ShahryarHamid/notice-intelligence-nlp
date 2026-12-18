"""Train + compare: NB(BoW), NB(TF-IDF), LR(TF-IDF), each with unigram and uni+bigram.
Usage: python -m src.train --data data/notices_seed.csv"""
import argparse, json, os, warnings
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, f1_score)
from sklearn.metrics.pairwise import cosine_similarity
from .preprocess import preprocess
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/notices_seed.csv")
ap.add_argument("--near-dup", type=float, default=0.97, help="cosine threshold for near-duplicate removal")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
os.makedirs("outputs", exist_ok=True); os.makedirs("models", exist_ok=True)

# ---------- 1. load, clean, dedupe ----------
df = pd.read_csv(args.data).dropna(subset=["text", "category"]).reset_index(drop=True)
n_raw = len(df)
df["clean"] = df["text"].map(preprocess)
df = df.drop_duplicates(subset="clean").reset_index(drop=True)
X_tmp = TfidfVectorizer().fit_transform(df["clean"])
S = cosine_similarity(X_tmp); np.fill_diagonal(S, 0)
drop = set()
for i in range(len(df)):
    if i in drop: continue
    for j in np.where(S[i] >= args.near_dup)[0]:
        if j > i: drop.add(int(j))
df = df.drop(index=list(drop)).reset_index(drop=True)
print(f"raw={n_raw}  after dedupe={len(df)}")

dist = df["category"].value_counts()
pd.DataFrame({"count": dist, "percent": (dist / len(df) * 100).round(1)}).to_csv("outputs/category_distribution.csv")
print(dist)

# ---------- 2. stratified 70/15/15 ----------
tr, tmp = train_test_split(df, test_size=0.30, stratify=df["category"], random_state=args.seed)
va, te = train_test_split(tmp, test_size=0.50, stratify=tmp["category"], random_state=args.seed)
df.loc[tr.index, "split"], df.loc[va.index, "split"], df.loc[te.index, "split"] = "train", "val", "test"
df.drop(columns=["clean"]).to_csv("outputs/corpus_with_splits.csv", index=False)
print(f"train={len(tr)} val={len(va)} test={len(te)}")

# ---------- 3. experiments ----------
def make(feat, ngram, clf):
    V = CountVectorizer if feat == "BoW" else TfidfVectorizer
    kw = dict(ngram_range=ngram, min_df=2)
    if feat == "TF-IDF": kw["sublinear_tf"] = True
    return Pipeline([("vec", V(**kw)), ("clf", clf)])

EXPS = [("NB", "BoW", (1, 1)), ("NB", "BoW", (1, 2)), ("NB", "TF-IDF", (1, 1)),
        ("NB", "TF-IDF", (1, 2)), ("LR", "TF-IDF", (1, 1)), ("LR", "TF-IDF", (1, 2))]
GRID = {"NB": [("alpha", a) for a in (0.01, 0.05, 0.1, 0.3, 0.5, 1.0)],
        "LR": [("C", c) for c in (0.1, 0.5, 1, 5, 10, 50)]}
def clf_of(name, p, v):
    return MultinomialNB(**{p: v}) if name == "NB" else LogisticRegression(**{p: v}, max_iter=2000, random_state=args.seed)

results, fitted = [], {}
for name, feat, ng in EXPS:
    best = None
    for p, v in GRID[name]:  # tune on VALIDATION only
        pipe = make(feat, ng, clf_of(name, p, v)).fit(tr["clean"], tr["category"])
        f1v = f1_score(va["category"], pipe.predict(va["clean"]), average="macro")
        if best is None or f1v > best[0]: best = (f1v, p, v, pipe)
    f1v, p, v, pipe = best
    pred = pipe.predict(te["clean"])
    pm, rm, fm, _ = precision_recall_fscore_support(te["category"], pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(te["category"], pred, average="weighted", zero_division=0)
    cv = cross_val_score(make(feat, ng, clf_of(name, p, v)), pd.concat([tr, va])["clean"], pd.concat([tr, va])["category"],
                         cv=StratifiedKFold(5, shuffle=True, random_state=args.seed), scoring="f1_macro")
    key = f"{name} + {feat} {'uni' if ng == (1, 1) else 'uni+bi'}gram"
    results.append({"model": key, "best_param": f"{p}={v}", "val_macro_f1": round(f1v, 4),
                    "test_accuracy": round(accuracy_score(te["category"], pred), 4),
                    "macro_P": round(pm, 4), "macro_R": round(rm, 4), "macro_F1": round(fm, 4),
                    "weighted_P": round(pw, 4), "weighted_R": round(rw, 4), "weighted_F1": round(fw, 4),
                    "cv5_macroF1_mean": round(cv.mean(), 4), "cv5_macroF1_std": round(cv.std(), 4)})
    fitted[key] = (pipe, pred)
res = pd.DataFrame(results); res.to_csv("outputs/model_comparison.csv", index=False)
print(res[["model", "best_param", "val_macro_f1", "test_accuracy", "macro_F1", "cv5_macroF1_mean"]].to_string(index=False))

# ---------- 4. detailed reports + confusion matrices ----------
labels = sorted(df["category"].unique())
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
confused = {}
for ax, (key, (pipe, pred)) in zip(axes.ravel(), fitted.items()):
    cm = confusion_matrix(te["category"], pred, labels=labels)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set_title(key); ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.tick_params(axis="x", rotation=40)
    pairs = [(labels[i], labels[j], int(cm[i, j])) for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j] > 0]
    confused[key] = sorted(pairs, key=lambda x: -x[2])[:5]
plt.tight_layout(); plt.savefig("outputs/confusion_matrices.png", dpi=130); plt.close()

# bar chart: feature representation comparison
plt.figure(figsize=(9, 4.5)); sns.barplot(data=res, y="model", x="macro_F1", color="#4c72b0")
plt.xlim(0, 1.02); plt.title("Test macro-F1 by model / features"); plt.tight_layout(); plt.savefig("outputs/model_comparison.png", dpi=130); plt.close()

# ---------- 5. pick the final model (best validation macro-F1 among TF-IDF models) ----------
tfidf_rows = res[res["model"].str.contains("TF-IDF")].sort_values(["val_macro_f1", "cv5_macroF1_mean"], ascending=False)
final_key = tfidf_rows.iloc[0]["model"]
final_pipe, final_pred = fitted[final_key]
rep = classification_report(te["category"], final_pred, output_dict=True, zero_division=0)
with open("outputs/final_report.json", "w") as f:
    json.dump({"final_model": final_key, "classification_report": rep, "most_confused_pairs": confused,
               "corpus": {"raw": n_raw, "after_dedupe": len(df), "train": len(tr), "val": len(va), "test": len(te)}}, f, indent=2)
print("\nFINAL MODEL:", final_key); print(classification_report(te["category"], final_pred, zero_division=0))

# explainability: top terms per class (works for LR coefs and NB log-probs)
vec, clf = final_pipe.named_steps["vec"], final_pipe.named_steps["clf"]
names = np.array(vec.get_feature_names_out())
W = clf.coef_ if hasattr(clf, "coef_") and clf.coef_.shape[0] == len(clf.classes_) else clf.feature_log_prob_
top = {c: list(names[np.argsort(-W[i])[:12]]) for i, c in enumerate(clf.classes_)}
pd.DataFrame({"category": list(top), "top_terms": [", ".join(v) for v in top.values()]}).to_csv("outputs/top_terms_per_class.csv", index=False)

# misclassified test notices for error analysis
err = te.assign(predicted=final_pred)[lambda d: d["category"] != d["predicted"]][["id", "category", "predicted", "text"]]
err.to_csv("outputs/misclassified_test.csv", index=False); print("misclassified in test:", len(err))

joblib.dump({"pipeline": final_pipe, "labels": labels, "name": final_key}, "models/classifier.joblib")
