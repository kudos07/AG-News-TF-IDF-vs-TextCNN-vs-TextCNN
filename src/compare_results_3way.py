# src/compare_results_3way.py
# Three-way comparison: Baseline (TF-IDF+LR) vs CNN vs CNN+
# Reads the artifacts produced by: baseline.py, train_cnn.py, train_cnn_plus.py

import os, json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc

OUT = "results"
os.makedirs(OUT, exist_ok=True)

# -------------------------
# Helpers
# -------------------------
def load_metrics(path_json):
    if not os.path.exists(path_json):
        return None
    with open(path_json) as f:
        return json.load(f)

def load_preds(path_csv):
    if not os.path.exists(path_csv):
        return None
    return pd.read_csv(path_csv)

def has_probs(df):
    return df is not None and any(c.startswith("p_") for c in df.columns)

def per_class_from_report(rep):
    # expected keys '0','1','2','3'
    classes = ['0','1','2','3']
    def safe_get(c, k):
        try: return rep[c][k]
        except: return np.nan
    prec = [safe_get(c, 'precision') for c in classes]
    rec  = [safe_get(c, 'recall')    for c in classes]
    f1   = [safe_get(c, 'f1-score')  for c in classes]
    return prec, rec, f1

# -------------------------
# Load all three
# -------------------------
models = [
    dict(key="baseline", name="Baseline (TF‑IDF+LR)",
         metrics=f"{OUT}/baseline_metrics.json",
         preds=f"{OUT}/preds_baseline.csv"),
    dict(key="cnn",      name="CNN",
         metrics=f"{OUT}/cnn_metrics.json",
         preds=f"{OUT}/preds_cnn.csv"),
    dict(key="cnn_plus", name="CNN+",
         metrics=f"{OUT}/cnn_plus_metrics.json",
         preds=f"{OUT}/preds_cnn_plus.csv"),
]

for m in models:
    m["m"] = load_metrics(m["metrics"])
    m["df"] = load_preds(m["preds"])

# Keep only available ones
models = [m for m in models if m["m"] is not None and m["df"] is not None]
if not models:
    raise SystemExit("No model artifacts found in results/. Train models first.")

# -------------------------
# Overall bar chart
# -------------------------
labels = [m["name"] for m in models]
accs   = [m["m"].get("accuracy", np.nan) for m in models]
f1s    = [m["m"].get("macro_f1", np.nan) for m in models]

fig = plt.figure(figsize=(7,4))
x = np.arange(len(labels))
w = 0.35
plt.bar(x - w/2, accs, width=w, label="Accuracy")
plt.bar(x + w/2, f1s,  width=w, label="Macro‑F1")
plt.xticks(x, labels, rotation=10)
plt.ylim(0, 1.0)
plt.title("Overall Metrics")
plt.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/cmp_overall_bar_3.png", dpi=150)
plt.close(fig)

# -------------------------
# Per‑class metrics (grouped bars)
# -------------------------
classes_readable = ["World", "Sports", "Business", "Sci/Tech"]

def grouped_plot(metric_key, fname, ylabel):
    fig = plt.figure(figsize=(8,4))
    K = 4
    x = np.arange(K)
    width = 0.8 / max(1, len(models))  # fit bars
    for i, m in enumerate(models):
        bprec, brec, bf1 = per_class_from_report(m["m"]["report"])
        vals = dict(precision=bprec, recall=brec, f1=bf1)[metric_key]
        plt.bar(x + i*width, vals, width=width, label=m["name"])
    plt.xticks(x + width*(len(models)-1)/2, classes_readable)
    plt.ylim(0, 1.0)
    plt.ylabel(ylabel); plt.title(f"Per‑class {ylabel}")
    plt.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}", dpi=150)
    plt.close(fig)

grouped_plot("precision", "cmp_perclass_precision_3.png", "Precision")
grouped_plot("recall",    "cmp_perclass_recall_3.png",    "Recall")
grouped_plot("f1",        "cmp_perclass_f1_3.png",        "F1‑score")

# -------------------------
# Confusion matrices (1 x N)
# -------------------------
def load_cm(df):
    y_true = df['y_true'].values
    y_pred = df['y_pred'].values
    return confusion_matrix(y_true, y_pred)

fig, axes = plt.subplots(1, len(models), figsize=(4*len(models), 4))
if len(models) == 1: axes = [axes]
for ax, m in zip(axes, models):
    cm = load_cm(m["df"])
    im = ax.imshow(cm)
    ax.set_title(f"Confusion Matrix — {m['name']}")
    ax.set_xlabel("Pred"); ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(f"{OUT}/cmp_confusions_3.png", dpi=150)
plt.close(fig)

# -------------------------
# Confidence histograms (each model)
# -------------------------
def conf_hist(df, model_name):
    if not has_probs(df): return
    probs = df[[c for c in df.columns if c.startswith('p_')]].values
    conf = probs.max(axis=1)
    correct = (df['y_true'] == df['y_pred']).values
    fig = plt.figure(figsize=(6,4))
    plt.hist(conf[correct], bins=20, alpha=0.7, label='Correct')
    plt.hist(conf[~correct], bins=20, alpha=0.7, label='Wrong')
    plt.title(f"Confidence Distribution — {model_name}")
    plt.xlabel("Max predicted probability"); plt.ylabel("Count")
    plt.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/conf_hist_{model_name.lower().replace(' ','_')}.png", dpi=150)
    plt.close(fig)

for m in models:
    conf_hist(m["df"], m["key"])

# -------------------------
# ROC curves (OvR) per model
# -------------------------
def roc_ovr(df, model_name):
    if not has_probs(df): return
    y_true = df['y_true'].values
    y_onehot = np.eye(4)[y_true]
    probs = df[[c for c in df.columns if c.startswith('p_')]].values

    fig = plt.figure(figsize=(6,5))
    for i, c in enumerate(classes_readable):
        fpr, tpr, _ = roc_curve(y_onehot[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{c} (AUC={roc_auc:.3f})")
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"One‑vs‑Rest ROC — {model_name}")
    plt.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/roc_{model_name.lower().replace(' ','_')}.png", dpi=150)
    plt.close(fig)

for m in models:
    roc_ovr(m["df"], m["key"])

# -------------------------
# Error overlap (pairwise + 3‑way)
# -------------------------
# Align by row index—assumes same test order/size (true for our scripts).
errs = {}
for m in models:
    idx = m["df"].index[m["df"].y_true != m["df"].y_pred]
    errs[m["key"]] = set(idx.tolist())

keys = [m["key"] for m in models]
txt = []
for i in range(len(keys)):
    for j in range(i+1, len(keys)):
        a, b = keys[i], keys[j]
        both = len(errs[a] & errs[b])
        only_a = len(errs[a] - errs[b])
        only_b = len(errs[b] - errs[a])
        txt.append(f"{a} vs {b}: both={both}, only_{a}={only_a}, only_{b}={only_b}")

if len(keys) == 3:
    a, b, c = keys
    all3 = len(errs[a] & errs[b] & errs[c])
    txt.append(f"All three wrong on same items: {all3}")

with open(f"{OUT}/cmp_error_overlap_3.txt", "w") as f:
    f.write("\n".join(txt))

print("Saved 3-way comparison figures in:", OUT)
