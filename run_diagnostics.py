"""Additional diagnostics for the direct logistic regression (CPU).

For the direct TF-IDF logistic regression trained on 2016-2022 and on 2016-2024 and tested on 2025:
  * confusion matrix and per-class precision / recall / F1
  * calibration: expected calibration error (15 equal-width bins) and reliability table
  * class composition of the records deferred at 50% coverage
  * paired bootstrap (1000 resamples of the 2025 test records) of the accuracy gain from the 2016-2024 window
  * class-weighted ('balanced') variant for the 2016-2024 window
Usage: python run_diagnostics.py [nvd_severity.csv] [results_diagnostics.json]
"""
import sys, json, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, f1_score

CSV = sys.argv[1] if len(sys.argv) > 1 else "nvd_severity.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results_diagnostics.json"
SEV = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]; IDX = {s: i for i, s in enumerate(SEV)}
df = pd.read_csv(CSV); df["y"] = df.severity.map(IDX)
test = df[df.year == 2025].reset_index(drop=True); y = test.y.values
rng = np.random.RandomState(5)

def fit(tr, cw=None):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True, lowercase=True, strip_accents="unicode")
    X = vec.fit_transform(tr.description.values)
    lr = LogisticRegression(C=16.0, max_iter=300, solver="saga", n_jobs=2, random_state=0, class_weight=cw).fit(X, tr.y.values)
    return lr.predict_proba(vec.transform(test.description.values))

def ece(conf, ok, bins=15):
    edges = np.linspace(0, 1, bins + 1); e = 0.0; rows = []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
            rows.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int(m.sum()), "mean_conf": float(conf[m].mean()), "accuracy": float(ok[m].mean())})
    return float(e), rows

def describe(P):
    p = P.argmax(1); conf = P.max(1); ok = (p == y).astype(float)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=[0, 1, 2, 3], zero_division=0)
    e, rel = ece(conf, ok)
    order = np.argsort(-conf); k = len(y) // 2
    kept = np.zeros(len(y), bool); kept[order[:k]] = True
    comp = lambda m: [float((y[m] == c).mean()) for c in range(4)]
    return {"accuracy": float(ok.mean()), "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
            "confusion_rows_true_cols_pred": confusion_matrix(y, p, labels=[0, 1, 2, 3]).tolist(),
            "per_class": {SEV[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support": int(sup[i])} for i in range(4)},
            "ece": e, "mean_confidence": float(conf.mean()), "reliability": rel,
            "coverage50": {"accuracy_answered": float(ok[kept].mean()), "accuracy_deferred": float(ok[~kept].mean()),
                           "class_share_all": comp(np.ones(len(y), bool)), "class_share_answered": comp(kept), "class_share_deferred": comp(~kept),
                           "deferral_rate_by_class": [float((~kept[y == c]).mean()) for c in range(4)]}}, ok

out = {"class_order": SEV}; oks = {}
for name, end, cw in [("LR_to2022", 2022, None), ("LR_to2024", 2024, None), ("LR_to2024_balanced", 2024, "balanced")]:
    t0 = time.time(); P = fit(df[df.year <= end], cw); out[name], oks[name] = describe(P)
    print(name, round(out[name]["accuracy"], 4), "ECE", round(out[name]["ece"], 4), f"{time.time()-t0:.0f}s", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)

def paired(a, b, B=1000):
    d = oks[a] - oks[b]; n = len(d)
    bs = [d[rng.randint(0, n, n)].mean() for _ in range(B)]
    return {"difference": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "resamples": B}
out["paired_bootstrap"] = {"to2024_minus_to2022": paired("LR_to2024", "LR_to2022"), "balanced_minus_plain_to2024": paired("LR_to2024_balanced", "LR_to2024")}
json.dump(out, open(OUT, "w"), indent=1); print("done", out["paired_bootstrap"])
