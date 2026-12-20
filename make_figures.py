"""Final journal figures (AJSE): Fig1..Fig5 as EPS, PDF and 600-dpi PNG.
Reads nvd_severity.csv and the result files in pkg/results. No titles inside the figures,
sans-serif lettering (Liberation Sans, metric-compatible with Arial), 7-8 pt, hatching so that
bars stay distinguishable in grayscale print.
Usage: python make_figures_final.py [outdir]
"""
import sys, os, json, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
os.makedirs(OUT, exist_ok=True)
R = "results"
res = json.load(open(f"{R}/results_real.json"))["results"]
tf0 = json.load(open(f"{R}/results_transformer.json"))
dis = json.load(open(f"{R}/results_disentangle.json"))
df = pd.read_csv("nvd_severity.csv")

INK, MUTED, GRID = "#191919", "#555555", "#e3e3e3"
BLUE, ORANGE, GREEN, PURPLE, GRAY = "#1f6fd0", "#e8651f", "#009b77", "#6a3fc4", "#8c8c8c"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "hatch.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "legend.fontsize": 7.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
MM = 1 / 25.4


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.eps", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------- Fig 1: label source over time ----------------
d = df[df.year <= 2025]
share = d.groupby("year").label_source.apply(lambda s: 100 * (s == "CNA").mean())
both = d[d.nvd_severity.notna() & d.cna_severity.notna()]
dg = both.groupby("year").conflict.mean() * 100
nb = both.groupby("year").size()
dg = dg[nb >= 200]
fig, ax = plt.subplots(figsize=(120 * MM, 68 * MM))
ax.axvspan(2022.5, 2025.5, color="#f1f1f1", zorder=0)
ax.plot(share.index, share.values, color=BLUE, lw=1.8, marker="o", ms=4.5, mfc="white", mew=1.4,
        label="Records labelled by a CNA (share of all records)")
ax.plot(dg.index, dg.values, color=ORANGE, lw=1.8, ls="--", marker="s", ms=4.5, mfc="white", mew=1.4,
        label="NVD and CNA severities differ (records with both)")
for x in (2024, 2025):
    ax.annotate(f"{share[x]:.1f}", (x, share[x]), textcoords="offset points", xytext=(-9, 5), ha="center", fontsize=7)
    ax.annotate(f"{dg[x]:.1f}", (x, dg[x]), textcoords="offset points", xytext=(9, -11), ha="center", fontsize=7)
ax.set_xlabel("Publication year"); ax.set_ylabel("Percent")
ax.set_xticks(range(2016, 2026)); ax.set_ylim(0, 76)
ax.legend(frameon=False, loc="upper left")
save(fig, "Fig1")

# ---------------- Fig 2: accuracy by method ----------------
methods = [("majority", "Train-\nmajority", GRAY, ""),
           ("rule_based_original", "Rule-\nbased", ORANGE, "//"),
           ("keyword_original", "Key-\nword", ORANGE, "\\\\"),
           ("fasttext_style_original", "N-gram\nmatcher", ORANGE, "xx"),
           ("tfidf_lr_direct", "LR\ndirect", BLUE, ""),
           ("tfidf_lr_cvss_metrics", "LR by\nmetric", GREEN, ".."),
           ("transformer", "Distil-\nRoBERTa", PURPLE, "")]
fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 72 * MM), sharey=True)
for ax, tn, lab in zip(axes, ("test2024", "test2025"), ("(a) Test 2024", "(b) Test 2025")):
    yr = int(tn[-4:])
    for i, (k, name, col, h) in enumerate(methods):
        if k == "transformer":
            r = tf0[tn]; a = 100 * r["accuracy"]; lo, hi = [100 * v for v in r["acc_ci95"]]
        else:
            r = res[tn][k]; a = 100 * r["accuracy"]; lo, hi = [100 * v for v in r["acc_ci95"]] if "acc_ci95" in r else (a, a)
        ax.bar(i, a, width=0.68, color=col, hatch=h, edgecolor="white", linewidth=0.6,
               yerr=[[a - lo], [hi - a]], error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 1.8})
        ax.text(i, hi + 1.2, f"{a:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(methods))); ax.set_xticklabels([m[1] for m in methods], fontsize=6.8)
    ax.set_ylim(0, 80)
    ms = 100 * (df[df.year == yr].severity == "MEDIUM").mean()
    ax.axhline(ms, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(-0.45, ms + 1.0, f"always Medium: {ms:.1f}", ha="left", fontsize=6.8, color=MUTED)
    ax.text(0.0, 1.02, lab, transform=ax.transAxes, fontsize=8, fontweight="bold")
axes[0].set_ylabel("Accuracy (%)")
fig.tight_layout()
save(fig, "Fig2")

# ---------------- Fig 3: coverage-accuracy ----------------
fig, ax = plt.subplots(figsize=(120 * MM, 76 * MM))
for tn, col, mk in (("test2024", BLUE, "o"), ("test2025", ORANGE, "s")):
    yr = tn[-4:]
    c = res[tn]["abstention_direct_lr"]
    ax.plot([100 * p["coverage"] for p in c], [100 * p["accuracy"] for p in c], color=col, lw=1.6, marker=mk,
            ms=4.2, mfc="white", mew=1.3, label=f"Direct LR, {yr}")
    c = tf0[tn]["abstention"]
    ax.plot([100 * p["coverage"] for p in c], [100 * p["accuracy"] for p in c], color=col, lw=1.6, ls="--",
            marker=mk, ms=4.2, mfc=col, mew=1.3, label=f"DistilRoBERTa, {yr}")
ax.set_xlabel("Coverage: share of records answered (most confident first), %")
ax.set_ylabel("Accuracy on answered records (%)")
ax.set_xlim(27, 103); ax.set_ylim(50, 95)
ax.legend(frameon=False, loc="upper right")
save(fig, "Fig3")

# ---------------- Fig 4: accuracy by label source ----------------
fig, ax = plt.subplots(figsize=(120 * MM, 72 * MM))
w = 0.19
bars = [("Direct LR, NVD-labelled", BLUE, "", "lr", "NVD"), ("Direct LR, CNA-labelled", BLUE, "//", "lr", "CNA"),
        ("DistilRoBERTa, NVD-labelled", PURPLE, "", "tf", "NVD"), ("DistilRoBERTa, CNA-labelled", PURPLE, "//", "tf", "CNA")]
for j, (lab, col, h, m, src) in enumerate(bars):
    vals = []
    for tn in ("test2024", "test2025"):
        vals.append(100 * (res[tn][f"subset_{src}"]["tfidf_lr_direct"] if m == "lr" else tf0[tn][f"accuracy_{src}"]))
    xs = np.arange(2) + (j - 1.5) * (w + 0.02)
    ax.bar(xs, vals, width=w, color=col, hatch=h, edgecolor="white", linewidth=0.6, label=lab)
    for x, v in zip(xs, vals):
        ax.text(x, v + 1, f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(range(2))
ax.set_xticklabels([f"Test 2024\n(NVD {res['test2024']['subset_NVD']['n']:,}, CNA {res['test2024']['subset_CNA']['n']:,})",
                    f"Test 2025\n(NVD {res['test2025']['subset_NVD']['n']:,}, CNA {res['test2025']['subset_CNA']['n']:,})"])
ax.set_ylim(0, 100); ax.set_ylabel("Accuracy (%)")
ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.0))
save(fig, "Fig4")

# ---------------- Fig 5: training data and label source (test 2025) ----------------
rows = [("Linear\n2016-2022", dis["D0_train_to_2022"]),
        ("Linear\n+2024 NVD only", dis["D1_plus_2024_NVD_only"]),
        ("Linear\n+2024 CNA only", dis["D2_plus_2024_CNA_only"]),
        ("Linear\n2016-2024", dis["D5_train_to_2024_all"])]
labels = [r[0] for r in rows]
nvd = [100 * r[1]["accuracy_NVD"] for r in rows]
cna = [100 * r[1]["accuracy_CNA"] for r in rows]
# transformer: seed 0 (2016-2022) from results_transformer.json plus seeds 1-2; refit from tf_results
s22 = [tf0["test2025"]] + [json.load(open(f))["test2025"] for f in sorted(glob.glob(f"{R}/tf_results/*end2022_seed*.json"))]
s24 = [json.load(open(f))["test2025"] for f in sorted(glob.glob(f"{R}/tf_results/*end2024_seed*.json"))]
labels += ["DistilRoBERTa\n2016-2022", "DistilRoBERTa\n2016-2024"]
nvd += [100 * np.mean([s["accuracy_NVD"] for s in s22]), 100 * np.mean([s["accuracy_NVD"] for s in s24])]
cna += [100 * np.mean([s["accuracy_CNA"] for s in s22]), 100 * np.mean([s["accuracy_CNA"] for s in s24])]
fig, ax = plt.subplots(figsize=(174 * MM, 74 * MM))
x = np.arange(len(labels)); w = 0.36
cols = [BLUE] * 4 + [PURPLE] * 2
for i in range(len(labels)):
    ax.bar(x[i] - w / 2 - 0.01, nvd[i], width=w, color=cols[i], edgecolor="white", linewidth=0.6,
           label="NVD-labelled test records" if i == 0 else None)
    ax.bar(x[i] + w / 2 + 0.01, cna[i], width=w, color=cols[i], hatch="//", edgecolor="white", linewidth=0.6,
           label="CNA-labelled test records" if i == 0 else None)
    ax.text(x[i] - w / 2 - 0.01, nvd[i] + 1, f"{nvd[i]:.1f}", ha="center", fontsize=7)
    ax.text(x[i] + w / 2 + 0.01, cna[i] + 1, f"{cna[i]:.1f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.8)
ax.set_ylim(0, 85); ax.set_ylabel("Accuracy on 2025 (%)")
ax.legend(frameon=False, loc="upper left", ncol=2, handles=[
    plt.Rectangle((0, 0), 1, 1, fc="#bbbbbb", ec="white"), plt.Rectangle((0, 0), 1, 1, fc="#bbbbbb", ec="white", hatch="//")],
    labels=["NVD-labelled test records", "CNA-labelled test records"])
fig.tight_layout()
save(fig, "Fig5")
print("done", OUT)
