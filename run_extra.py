"""Additional experiments for the label-source drift paper.

Reads nvd_severity.csv (built by build_dataset.py). Writes results_extra.json.
Usage: python run_extra.py [path/to/nvd_severity.csv] [output.json]

Experiments
  A1  Training label source: train on all records vs. NVD-labelled records only.
  A2  Training refresh: train through 2022 vs. through 2024, test on 2025.
  A3  Agreement analysis: on test records that carry both an NVD and a CNA
      assessment, accuracy against each label, split by whether the two agree.
  B1  Template-normalised duplicates: accuracy on test records whose
      normalised wording does not occur in the training years.
  B2  Naive Bayes baseline on the same TF-IDF features.
Nothing here is estimated by hand; every number comes from the fitted models.
"""
import sys, json, re, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

import os
HERE = os.path.dirname(os.path.abspath(__file__))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "nvd_severity.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results", "results_extra.json")
C = 16.0  # chosen on the 2023 validation year in run_real.py
SEV = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
IDX = {s: i for i, s in enumerate(SEV)}
rng = np.random.RandomState(11)

df = pd.read_csv(CSV)
df["y"] = df.severity.map(IDX)
for c in ("nvd_severity", "cna_severity"):
    df[c + "_y"] = df[c].map(IDX)
tests = {"test2024": df[df.year == 2024].reset_index(drop=True),
         "test2025": df[df.year == 2025].reset_index(drop=True)}
out = {}


def boot_acc(correct, B=500):
    n = len(correct)
    accs = [correct[rng.randint(0, n, n)].mean() for _ in range(B)]
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]


def fit(train_df, label):
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000,
                          sublinear_tf=True, lowercase=True, strip_accents="unicode")
    X = vec.fit_transform(train_df.description.values)
    lr = LogisticRegression(C=C, max_iter=300, solver="saga", n_jobs=2, random_state=0)
    lr.fit(X, train_df.y.values)
    print(f"fit {label}: n={len(train_df)} in {time.time() - t0:.0f}s", flush=True)
    return vec, lr, X


def evaluate(vec, lr, tdf, name):
    X = vec.transform(tdf.description.values)
    p = lr.predict(X)
    y = tdf.y.values
    ok = (p == y).astype(float)
    return p, {"n": int(len(y)), "accuracy": float(ok.mean()),
               "acc_ci95": boot_acc(ok),
               "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0))}


def by_source(tdf, p):
    r = {}
    for src in ("NVD", "CNA"):
        m = (tdf.label_source == src).values
        r[src] = {"n": int(m.sum()), "accuracy": float((p[m] == tdf.y.values[m]).mean())}
    return r


train22 = df[df.year <= 2022].reset_index(drop=True)
train24 = df[df.year <= 2024].reset_index(drop=True)
nvd_only = train22[train22.label_source == "NVD"].reset_index(drop=True)

# ---- baseline fit (same configuration as run_real.py) ----
vec0, lr0, X0 = fit(train22, "baseline train<=2022")
base_pred = {}
out["baseline_refit"] = {}
for tn, tdf in tests.items():
    p, r = evaluate(vec0, lr0, tdf, tn)
    r["by_label_source"] = by_source(tdf, p)
    out["baseline_refit"][tn] = r
    base_pred[tn] = p

# ---- A1: train on NVD-labelled records only ----
vec1, lr1, _ = fit(nvd_only, "NVD-labelled only")
out["A1_train_nvd_only"] = {"train_n": int(len(nvd_only))}
for tn, tdf in tests.items():
    p, r = evaluate(vec1, lr1, tdf, tn)
    r["by_label_source"] = by_source(tdf, p)
    out["A1_train_nvd_only"][tn] = r

# ---- A2: refresh the training window to include 2024 (test on 2025 only) ----
vec2, lr2, _ = fit(train24, "train<=2024")
p2, r2 = evaluate(vec2, lr2, tests["test2025"], "test2025")
r2["by_label_source"] = by_source(tests["test2025"], p2)
r2["train_n"] = int(len(train24))
r2["train_cna_share"] = float((train24.label_source == "CNA").mean())
out["A2_train_through_2024"] = {"test2025": r2}

# ---- A3: agreement analysis on records with both assessments ----
a3 = {}
for tn, tdf in tests.items():
    p = base_pred[tn]
    m = (tdf.nvd_severity_y.notna() & tdf.cna_severity_y.notna()).values
    sub = tdf[m]
    ps = p[m]
    agree = (sub.nvd_severity_y.values == sub.cna_severity_y.values)
    a3[tn] = {
        "n_both": int(m.sum()),
        "agree_n": int(agree.sum()), "disagree_n": int((~agree).sum()),
        "acc_vs_nvd_label_all": float((ps == sub.nvd_severity_y.values).mean()),
        "acc_vs_cna_label_all": float((ps == sub.cna_severity_y.values).mean()),
        "acc_vs_nvd_label_agree": float((ps[agree] == sub.nvd_severity_y.values[agree]).mean()),
        "acc_vs_nvd_label_disagree": float((ps[~agree] == sub.nvd_severity_y.values[~agree]).mean()),
        "acc_vs_cna_label_disagree": float((ps[~agree] == sub.cna_severity_y.values[~agree]).mean()),
    }
out["A3_agreement_analysis"] = a3


# ---- B1: template-normalised duplicates ----
def norm(t):
    t = t.lower()
    t = re.sub(r"https?://\S+", " url ", t)
    t = re.sub(r"\b[0-9a-f]{7,}\b", " hex ", t)
    t = re.sub(r"\d+(?:\.\d+)*", "0", t)
    t = re.sub(r"[^a-z0 ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


train_keys = set(norm(t) for t in train22.description.values)
out["B1_normalised_duplicates"] = {"train_unique_keys": len(train_keys), "train_n": int(len(train22))}
for tn, tdf in tests.items():
    keys = np.array([norm(t) for t in tdf.description.values])
    seen = np.array([k in train_keys for k in keys])
    p = base_pred[tn]
    ok = (p == tdf.y.values)
    out["B1_normalised_duplicates"][tn] = {
        "n": int(len(tdf)), "seen_share": float(seen.mean()),
        "acc_seen": float(ok[seen].mean()) if seen.any() else None,
        "acc_unseen": float(ok[~seen].mean()),
        "n_unseen": int((~seen).sum()),
        "acc_unseen_ci95": boot_acc(ok[~seen].astype(float)),
        "macro_f1_unseen": float(f1_score(tdf.y.values[~seen], p[~seen], average="macro",
                                          labels=[0, 1, 2, 3], zero_division=0)),
    }

# ---- B2: Naive Bayes on the same features ----
nb = MultinomialNB(alpha=0.1).fit(X0, train22.y.values)
out["B2_naive_bayes"] = {}
for tn, tdf in tests.items():
    p = nb.predict(vec0.transform(tdf.description.values))
    y = tdf.y.values
    out["B2_naive_bayes"][tn] = {"accuracy": float((p == y).mean()),
                                 "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0))}

json.dump(out, open(OUT, "w"), indent=1)
print("done", flush=True)
