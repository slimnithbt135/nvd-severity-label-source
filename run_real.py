"""Temporal evaluation of severity triage on real NVD records.

Train: published <= 2022   | Validation: 2023 | Test: 2024 (secondary) and 2025 (primary)
All numbers written to results_real.json. Nothing here is estimated by hand.
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, json, time, random
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             precision_recall_fscore_support, confusion_matrix)
import cvss
from cyberonto_engine import RuleBasedEngine, KeywordClassifier, FastTextStyleClassifier

SEV = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
IDX = {s: i for i, s in enumerate(SEV)}
TITLE = {"CRITICAL": "Critical", "HIGH": "High", "MEDIUM": "Medium", "LOW": "Low"}
METRICS = ["attackVector", "attackComplexity", "privilegesRequired", "userInteraction",
           "scope", "confidentialityImpact", "integrityImpact", "availabilityImpact"]

rng = np.random.RandomState(7)
df = pd.read_csv(os.path.join(HERE, "nvd_severity.csv"))
train = df[df.year <= 2022].reset_index(drop=True)
val = df[df.year == 2023].reset_index(drop=True)
tests = {"test2024": df[df.year == 2024].reset_index(drop=True),
         "test2025": df[df.year == 2025].reset_index(drop=True)}
print("sizes", len(train), len(val), {k: len(v) for k, v in tests.items()}, flush=True)

out = {"sizes": {"train": len(train), "val": len(val), **{k: len(v) for k, v in tests.items()}}}


def boot(y, p, B=500):
    n = len(y)
    accs, f1s = [], []
    for _ in range(B):
        ix = rng.randint(0, n, n)
        accs.append(accuracy_score(y[ix], p[ix]))
        f1s.append(f1_score(y[ix], p[ix], average="macro", labels=list(range(4)), zero_division=0))
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))], \
           [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))]


def summarize(y, p, with_ci=True):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=list(range(4)), zero_division=0)
    r = {"accuracy": float(accuracy_score(y, p)),
         "macro_f1": float(f1_score(y, p, average="macro", labels=list(range(4)), zero_division=0)),
         "weighted_f1": float(f1_score(y, p, average="weighted", labels=list(range(4)), zero_division=0)),
         "kappa": float(cohen_kappa_score(y, p)),
         "within_one_level": float(np.mean(np.abs(y - p) <= 1)),
         "mean_abs_level_error": float(np.mean(np.abs(y - p))),
         "per_class": {SEV[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(4)},
         "confusion": confusion_matrix(y, p, labels=list(range(4))).tolist()}
    if with_ci:
        r["acc_ci95"], r["macro_f1_ci95"] = boot(y, p)
    return r


ytr = train.severity.map(IDX).values
print("train class dist", np.bincount(ytr, minlength=4) / len(ytr), flush=True)
majority = int(np.bincount(ytr).argmax())
out["majority_class_train"] = SEV[majority]

# ---------- original CyberOnto engines (unchanged code from the repository) ----------
engines = {"rule_based_original": RuleBasedEngine(), "keyword_original": KeywordClassifier(),
           "fasttext_style_original": FastTextStyleClassifier()}
TITLE_IDX = {TITLE[s]: IDX[s] for s in SEV}


def run_engine(e, texts):
    return np.array([TITLE_IDX[e.predict(t)] for t in texts])


# ---------- sklearn TF-IDF + LR (direct 4-class) ----------
t0 = time.time()
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True,
                      lowercase=True, strip_accents="unicode")
Xtr = vec.fit_transform(train.description.values)
Xva = vec.transform(val.description.values)
yva = val.severity.map(IDX).values
best = None
for C in (1.0, 4.0, 16.0):
    clf = LogisticRegression(C=C, max_iter=300, solver="saga", n_jobs=2)
    clf.fit(Xtr, ytr)
    a = f1_score(yva, clf.predict(Xva), average="macro")
    print("LR C", C, "val macro-F1", round(a, 4), round(time.time() - t0), "s", flush=True)
    if best is None or a > best[0]:
        best = (a, C, clf)
_, bestC, lr4 = best
out["lr_direct_bestC"] = bestC
out["lr_direct_val_macro_f1"] = float(best[0])

# ---------- metric-wise LR -> CVSS formula (explainable pipeline) ----------
metric_models, metric_val = {}, {}
for m in METRICS:
    ym = train[m].values
    cm = LogisticRegression(C=bestC, max_iter=300, solver="saga", n_jobs=2)
    cm.fit(Xtr, ym)
    metric_models[m] = cm
    metric_val[m] = float(np.mean(cm.predict(Xva) == val[m].values))
    print("metric", m, "val acc", round(metric_val[m], 4), flush=True)
out["metric_val_accuracy"] = metric_val


def metrics_pipeline(X):
    preds = {m: metric_models[m].predict(X) for m in METRICS}
    n = X.shape[0]
    sc = [cvss.base_score(*(preds[m][i] for m in METRICS)) for i in range(n)]
    sv = [cvss.severity(s) for s in sc]
    sv = ["LOW" if s == "NONE" else s for s in sv]
    return np.array([IDX[s] for s in sv]), preds


results = {}
for tname, tdf in tests.items():
    y = tdf.severity.map(IDX).values
    Xte = vec.transform(tdf.description.values)
    res = {}
    res["majority"] = summarize(y, np.full(len(y), majority))
    for en, e in engines.items():
        res[en] = summarize(y, run_engine(e, tdf.description.values))
        print(tname, en, round(res[en]["accuracy"], 4), flush=True)
    p_lr = lr4.predict(Xte)
    res["tfidf_lr_direct"] = summarize(y, p_lr)
    p_m, mp = metrics_pipeline(Xte)
    res["tfidf_lr_cvss_metrics"] = summarize(y, p_m)
    res["metric_test_accuracy"] = {m: float(np.mean(mp[m] == tdf[m].values)) for m in METRICS}
    res["metric_all_eight_correct"] = float(np.mean(np.all([mp[m] == tdf[m].values for m in METRICS], axis=0)))
    # subsets by label source
    for src in ("NVD", "CNA"):
        mask = (tdf.label_source == src).values
        if mask.sum() > 200:
            res[f"subset_{src}"] = {
                "n": int(mask.sum()),
                "majority": float(np.mean(y[mask] == majority)),
                "rule_based_original": float(np.mean(run_engine(engines['rule_based_original'], tdf.description.values[mask]) == y[mask])),
                "tfidf_lr_direct": float(np.mean(p_lr[mask] == y[mask])),
                "tfidf_lr_cvss_metrics": float(np.mean(p_m[mask] == y[mask])),
            }
    # abstention on direct LR and metric pipeline (max prob of direct model)
    prob = lr4.predict_proba(Xte)
    conf = prob.max(1)
    order = np.argsort(-conf)
    curve = []
    for cov in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        k = int(cov * len(y))
        sel = order[:k]
        curve.append({"coverage": cov, "accuracy": float(np.mean(p_lr[sel] == y[sel])),
                      "critical_recall": float(np.mean(p_lr[sel][y[sel] == 0] == 0)) if (y[sel] == 0).any() else None})
    res["abstention_direct_lr"] = curve
    # label-conflict analysis (NVD vs CNA disagreeing records)
    both = tdf[(tdf.nvd_severity.notna()) & (tdf.cna_severity.notna())]
    res["nvd_cna_both_present"] = int(len(both))
    res["nvd_cna_disagree"] = int(both.conflict.sum())
    results[tname] = res

out["results"] = results

# ---------- reproduce the paper's own synthetic benchmark + real(ish) held-out with the same engines ----------
syn = json.load(open(os.path.join(HERE, "data", "synthetic_1200.json")))
hold = json.load(open(os.path.join(HERE, "data", "real_cves_500.json")))
sy = np.array([TITLE_IDX[x["severity"]] for x in syn])
rep = {}
for en, e in engines.items():
    rep[en + "_on_synthetic"] = float(np.mean(run_engine(e, [x["description"] for x in syn]) == sy))
nv = [x for x in hold if x.get("source") == "nvd_api"]
tm = [x for x in hold if x.get("source") != "nvd_api"]
for en, e in engines.items():
    for nm, sub in (("nvd_api100", nv), ("template400", tm)):
        ys = np.array([TITLE_IDX[x["severity"]] for x in sub])
        rep[f"{en}_on_{nm}"] = float(np.mean(run_engine(e, [x["description"] for x in sub]) == ys))
out["paper_reproduction"] = rep

# train on synthetic, test on real NVD 2025 (cross-domain), proper TF-IDF+LR
vs = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
Xs = vs.fit_transform([x["description"] for x in syn])
lrs = LogisticRegression(C=10, max_iter=500).fit(Xs, sy)
rep["lr_trained_on_synthetic_in_sample"] = float(np.mean(lrs.predict(Xs) == sy))
y25 = tests["test2025"].severity.map(IDX).values
rep["lr_trained_on_synthetic_on_real2025"] = float(np.mean(lrs.predict(vs.transform(tests["test2025"].description.values)) == y25))
rep["lr_trained_on_synthetic_on_real2025_macro_f1"] = float(f1_score(y25, lrs.predict(vs.transform(tests["test2025"].description.values)), average="macro"))
# majority etc for the 500
json.dump(out, open(os.path.join(HERE, "results", "results_real.json"), "w"), indent=1)
print("done", round(time.time() - t0), "s", flush=True)
