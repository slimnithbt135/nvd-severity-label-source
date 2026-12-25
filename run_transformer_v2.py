"""Fine-tune a transformer with a chosen training window and seed (run on a free GPU).

Usage:
  python run_transformer_v2.py nvd_severity.csv out_dir TRAIN_END SEED [model] [max_train]
  TRAIN_END = 2022 -> train 2016-2022, tests 2024 and 2025
  TRAIN_END = 2024 -> train 2016-2024, test 2025 only
Settings are fixed for every run (no tuning on test data): 2 epochs, batch 32, lr 3e-5,
weight decay 0.01, 6% linear warm-up, max length 128; the model after epoch 2 is used.
Writes out_dir/tf_{model}_end{TRAIN_END}_seed{SEED}.json (skips if it already exists) and
out_dir/tf_{model}_end{TRAIN_END}_seed{SEED}_probs.npz with the record ids, labels and softmax probabilities of every
test record (arrays <test>_ids, <test>_y, <test>_probs), so calibration, confusion matrices and paired tests can be computed later.
"""
import os, sys, json, numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, precision_recall_fscore_support
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer,
                          DataCollatorWithPadding, set_seed)

CSV, OUTDIR, END, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
MODEL = sys.argv[5] if len(sys.argv) > 5 else "distilroberta-base"
MAXTRAIN = int(sys.argv[6]) if len(sys.argv) > 6 else 0
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, f"tf_{MODEL.replace('/', '_')}_end{END}_seed{SEED}.json")
if os.path.exists(OUT):
    print("exists, skipping", OUT); sys.exit(0)
SEV = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
IDX = {s: i for i, s in enumerate(SEV)}
set_seed(SEED)
df = pd.read_csv(CSV)
df["y"] = df.severity.map(IDX)
for c in ("nvd_severity", "cna_severity"):
    df[c + "_y"] = df[c].map(IDX)
train = df[df.year <= END]
if MAXTRAIN:
    train = train.sample(MAXTRAIN, random_state=0)
tests = {"test2025": df[df.year == 2025]} if END >= 2024 else {"test2024": df[df.year == 2024], "test2025": df[df.year == 2025]}
tok = AutoTokenizer.from_pretrained(MODEL)


class DS(torch.utils.data.Dataset):
    def __init__(self, d):
        self.enc = tok(list(d.description.values), truncation=True, max_length=128)
        self.y = d.y.values
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.y[i]); return item


model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=4)
steps = 2 * ((len(train) + 31) // 32)
args = TrainingArguments(output_dir="tf_tmp", num_train_epochs=2, per_device_train_batch_size=32, per_device_eval_batch_size=128,
                         learning_rate=3e-5, weight_decay=0.01, warmup_steps=int(0.06 * steps), eval_strategy="no",
                         save_strategy="no", fp16=torch.cuda.is_available(), seed=SEED, report_to="none")
tr = Trainer(model=model, args=args, train_dataset=DS(train), data_collator=DataCollatorWithPadding(tok))
tr.train()
out = {"model": MODEL, "train_end": END, "seed": SEED, "train_n": int(len(train)),
       "train_cna_share": float((train.label_source == "CNA").mean())}
rng = np.random.RandomState(5)
probs_store = {}
for name, tdf in tests.items():
    logits = tr.predict(DS(tdf)).predictions
    p = logits.argmax(-1); y = tdf.y.values
    ok = (p == y).astype(float)
    boots = [ok[rng.randint(0, len(ok), len(ok))].mean() for _ in range(500)]
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2, 3], zero_division=0)
    r = {"n": int(len(y)), "accuracy": float(ok.mean()), "acc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
         "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
         "kappa": float(cohen_kappa_score(y, p)),
         "per_class": {SEV[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(4)}}
    for src in ("NVD", "CNA"):
        m = (tdf.label_source == src).values
        r[f"accuracy_{src}"] = float(ok[m].mean()); r[f"n_{src}"] = int(m.sum())
    both = (tdf.nvd_severity_y.notna() & tdf.cna_severity_y.notna()).values
    dis = both & (tdf.nvd_severity_y != tdf.cna_severity_y).values
    r["n_disagree"] = int(dis.sum())
    r["disagree_matches_nvd"] = float((p[dis] == tdf.nvd_severity_y.values[dis]).mean())
    r["disagree_matches_cna"] = float((p[dis] == tdf.cna_severity_y.values[dis]).mean())
    prob = torch.softmax(torch.tensor(logits), -1).numpy()
    order = np.argsort(-prob.max(1))
    r["abstention"] = [{"coverage": c, "accuracy": float(ok[order[: int(c * len(y))]].mean())} for c in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
    # calibration (15 equal-width bins), confusion matrix, class composition of the deferred half
    conf = prob.max(1); edges = np.linspace(0, 1, 16); ece = 0.0; rel = []
    for b in range(15):
        m = (conf >= edges[b]) & (conf <= edges[b + 1]) if b == 0 else (conf > edges[b]) & (conf <= edges[b + 1])
        if m.sum():
            ece += m.mean() * abs(ok[m].mean() - conf[m].mean())
            rel.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()), "mean_conf": float(conf[m].mean()), "accuracy": float(ok[m].mean())})
    r["ece"] = float(ece); r["mean_confidence"] = float(conf.mean()); r["reliability"] = rel
    r["confusion_rows_true_cols_pred"] = [[int(((y == a) & (p == b2)).sum()) for b2 in range(4)] for a in range(4)]
    kept = np.zeros(len(y), bool); kept[order[: len(y) // 2]] = True
    r["coverage50"] = {"accuracy_answered": float(ok[kept].mean()), "accuracy_deferred": float(ok[~kept].mean()),
                       "class_share_all": [float((y == c).mean()) for c in range(4)],
                       "class_share_answered": [float((y[kept] == c).mean()) for c in range(4)],
                       "deferral_rate_by_class": [float((~kept[y == c]).mean()) for c in range(4)]}
    probs_store[name + "_ids"] = tdf.id.values.astype(str); probs_store[name + "_y"] = y.astype(np.int8); probs_store[name + "_probs"] = prob.astype(np.float32)
    out[name] = r
    print(name, round(r["accuracy"], 4), round(r["macro_f1"], 4), flush=True)
np.savez_compressed(OUT.replace(".json", "_probs.npz"), **probs_store)
json.dump(out, open(OUT, "w"), indent=1)
print("saved", OUT)
