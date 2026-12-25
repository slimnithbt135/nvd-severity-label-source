"""Paired comparison of the fine-tuned transformer and the direct logistic regression on identical test records.

Needs the *_probs.npz files written by run_transformer_v2.py (seed 0 runs).
Usage: python run_paired_comparison.py nvd_severity.csv tf_dir out.json
For each training window the logistic regression is refitted (same settings as run_diagnostics.py), aligned with the
transformer predictions by CVE id, and compared with a paired bootstrap (1,000 resamples) and an exact McNemar test.
"""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

CSV, TFDIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SEV = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]; IDX = {s: i for i, s in enumerate(SEV)}
df = pd.read_csv(CSV); df["y"] = df.severity.map(IDX)
rng = np.random.RandomState(5); res = {}
for end, tests in [(2022, [2024, 2025]), (2024, [2025])]:
    tf = np.load(f"{TFDIR}/tf_distilroberta-base_end{end}_seed0_probs.npz")
    tr = df[df.year <= end]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True, lowercase=True, strip_accents="unicode")
    lr = LogisticRegression(C=16.0, max_iter=300, solver="saga", n_jobs=2, random_state=0).fit(vec.fit_transform(tr.description.values), tr.y.values)
    for yr in tests:
        te = df[df.year == yr].reset_index(drop=True)
        assert (te.id.values.astype(str) == tf[f"test{yr}_ids"]).all() and (te.y.values == tf[f"test{yr}_y"]).all()
        y = te.y.values
        p_lr = lr.predict_proba(vec.transform(te.description.values)).argmax(1); p_tf = tf[f"test{yr}_probs"].argmax(1)
        a, b = (p_lr == y), (p_tf == y); d = b.astype(float) - a.astype(float); n = len(y)
        bs = [d[rng.randint(0, n, n)].mean() for _ in range(1000)]
        only_tf, only_lr = int((b & ~a).sum()), int((a & ~b).sum())
        res[f"window{end}_test{yr}"] = {"n": n, "acc_lr": float(a.mean()), "acc_transformer": float(b.mean()), "difference": float(d.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "only_transformer_correct": only_tf, "only_lr_correct": only_lr,
            "mcnemar_exact_p": float(binomtest(only_tf, only_tf + only_lr, 0.5).pvalue)}
        print(f"window {end} test {yr}", res[f"window{end}_test{yr}"], flush=True)
json.dump(res, open(OUT, "w"), indent=1)
