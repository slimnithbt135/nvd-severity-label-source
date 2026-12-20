"""Separating wording drift from label-source drift (logistic regression, CPU).

Question: the 2016-2022 model scores 56.9% on 2025, the 2016-2024 model 65.3%.
Adding 2024 changes two things at once: newer wording and CNA-style labels.
Here we add 2024 records of only ONE label source to the 2016-2022 training set.
  D1  2016-2022 + 2024 records labelled by NVD only   (new wording, NVD convention)
  D2  2016-2022 + 2024 records labelled by CNA only   (new wording, CNA convention)
  D3  2016-2022 + 2023 + 2024 NVD-labelled only       (more recent wording, NVD convention)
  D4  2016-2022 + random 14,548 records from 2016-2022 again is NOT used; instead
      D4 = 2016-2023 + 2024 CNA-only  (all earlier data + CNA labels)
Test: 2025, reported overall and by label source, and on records with both labels.
Usage: python run_disentangle.py [nvd_severity.csv] [results_disentangle.json]
"""
import sys, json, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

CSV = sys.argv[1] if len(sys.argv) > 1 else "nvd_severity.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results_disentangle.json"
C = 16.0
SEV = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
IDX = {s: i for i, s in enumerate(SEV)}
rng = np.random.RandomState(11)
df = pd.read_csv(CSV)
df["y"] = df.severity.map(IDX)
for c in ("nvd_severity", "cna_severity"):
    df[c + "_y"] = df[c].map(IDX)
t25 = df[df.year == 2025].reset_index(drop=True)
base = df[df.year <= 2022]
y24 = df[df.year == 2024]; y23 = df[df.year == 2023]
setups = {
    "D0_train_to_2022": base,
    "D1_plus_2024_NVD_only": pd.concat([base, y24[y24.label_source == "NVD"]]),
    "D2_plus_2024_CNA_only": pd.concat([base, y24[y24.label_source == "CNA"]]),
    "D3_plus_2023_2024_NVD_only": pd.concat([base, y23[y23.label_source == "NVD"], y24[y24.label_source == "NVD"]]),
    "D4_to_2023_plus_2024_CNA_only": pd.concat([base, y23, y24[y24.label_source == "CNA"]]),
    "D5_train_to_2024_all": df[df.year <= 2024],
}
out = {}
for name, tr in setups.items():
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True, lowercase=True, strip_accents="unicode")
    X = vec.fit_transform(tr.description.values)
    lr = LogisticRegression(C=C, max_iter=300, solver="saga", n_jobs=2, random_state=0).fit(X, tr.y.values)
    p = lr.predict(vec.transform(t25.description.values))
    y = t25.y.values
    ok = (p == y).astype(float)
    boots = [ok[rng.randint(0, len(ok), len(ok))].mean() for _ in range(500)]
    r = {"train_n": int(len(tr)), "train_cna_share": float((tr.label_source == "CNA").mean()),
         "accuracy": float(ok.mean()), "acc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
         "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0))}
    for src in ("NVD", "CNA"):
        m = (t25.label_source == src).values
        r[f"accuracy_{src}"] = float(ok[m].mean()); r[f"n_{src}"] = int(m.sum())
    both = t25.nvd_severity_y.notna() & t25.cna_severity_y.notna()
    dis = both & (t25.nvd_severity_y != t25.cna_severity_y)
    r["n_disagree"] = int(dis.sum())
    r["disagree_matches_nvd"] = float((p[dis.values] == t25.nvd_severity_y[dis].values).mean())
    r["disagree_matches_cna"] = float((p[dis.values] == t25.cna_severity_y[dis].values).mean())
    out[name] = r
    print(name, round(r["accuracy"], 4), round(r["macro_f1"], 3), "NVD", round(r["accuracy_NVD"], 3), "CNA", round(r["accuracy_CNA"], 3), f"{time.time()-t0:.0f}s", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
print("done")
