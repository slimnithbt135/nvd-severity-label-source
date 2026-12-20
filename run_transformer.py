"""Transformer baseline for the severity-triage paper (run on YOUR machine or a free GPU).

Same data and same splits as run_real.py: train 2016-2022, validation 2023,
tests 2024 and 2025. Writes results_transformer.json in the same style.

Setup (a free Google Colab or Kaggle GPU is enough):
    pip install transformers datasets accelerate scikit-learn pandas torch
Usage:
    python run_transformer.py nvd_severity.csv results_transformer.json [model_name] [max_train]
Defaults: model_name = distilroberta-base, max_train = 0 (all 103,307 training records).
For a quick first check use max_train = 20000.  Roughly 1-2 hours on one T4 GPU for the full
training set with 2 epochs and max length 128. Pick the epoch by validation macro-F1, never by test.
"""
import os, sys, json, numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "nvd_severity.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results", "results_transformer.json")
MODEL = sys.argv[3] if len(sys.argv) > 3 else "distilroberta-base"
MAXTRAIN = int(sys.argv[4]) if len(sys.argv) > 4 else 0
SEV = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
IDX = {s: i for i, s in enumerate(SEV)}
torch.manual_seed(0); np.random.seed(0)

df = pd.read_csv(CSV)
df["y"] = df.severity.map(IDX)
train = df[df.year <= 2022]
if MAXTRAIN:
    train = train.sample(MAXTRAIN, random_state=0)  # random subsample, same seed every run
val = df[df.year == 2023]
tests = {"test2024": df[df.year == 2024], "test2025": df[df.year == 2025]}

tok = AutoTokenizer.from_pretrained(MODEL)


class DS(torch.utils.data.Dataset):
    def __init__(self, d):
        self.enc = tok(list(d.description.values), truncation=True, max_length=128)
        self.y = d.y.values

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.y[i])
        return item


def metrics(eval_pred):
    logits, y = eval_pred
    p = logits.argmax(-1)
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0)}


model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=4)
args = TrainingArguments(output_dir="tf_out", num_train_epochs=2, per_device_train_batch_size=32,
                         per_device_eval_batch_size=128, learning_rate=3e-5, weight_decay=0.01,
                         warmup_steps=int(0.06 * 2 * ((len(train) + 31) // 32)), eval_strategy="epoch", save_strategy="epoch",
                         load_best_model_at_end=True, metric_for_best_model="macro_f1",
                         fp16=torch.cuda.is_available(), seed=0, report_to="none")
tr = Trainer(model=model, args=args, train_dataset=DS(train), eval_dataset=DS(val), compute_metrics=metrics,
             data_collator=DataCollatorWithPadding(tok))
tr.train()

out = {"model": MODEL, "train_n": int(len(train)), "val": tr.evaluate()}
rng = np.random.RandomState(5)
for name, tdf in tests.items():
    logits = tr.predict(DS(tdf)).predictions
    p = logits.argmax(-1)
    y = tdf.y.values
    ok = (p == y).astype(float)
    boots = [ok[rng.randint(0, len(ok), len(ok))].mean() for _ in range(500)]
    r = {"accuracy": float(ok.mean()), "acc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
         "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0))}
    for src in ("NVD", "CNA"):
        m = (tdf.label_source == src).values
        r[f"accuracy_{src}"] = float(ok[m].mean())
    # abstention curve by softmax confidence
    prob = torch.softmax(torch.tensor(logits), -1).numpy()
    order = np.argsort(-prob.max(1))
    r["abstention"] = [{"coverage": c, "accuracy": float(ok[order[: int(c * len(y))]].mean())}
                       for c in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
    out[name] = r
    print(name, r["accuracy"], r["macro_f1"], flush=True)
json.dump(out, open(OUT, "w"), indent=1)
