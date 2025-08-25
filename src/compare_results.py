import json, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, roc_curve, auc, confusion_matrix, precision_recall_fscore_support
from itertools import cycle

OUT = "results"  # folder where baseline/cnn dumps live
os.makedirs(OUT, exist_ok=True)

# Load metrics & predictions
with open(f"{OUT}/baseline_metrics.json") as f:
    base_metrics = json.load(f)
with open(f"{OUT}/cnn_metrics.json") as f:
    cnn_metrics  = json.load(f)

base_preds = pd.read_csv(f"{OUT}/preds_baseline.csv")
cnn_preds  = pd.read_csv(f"{OUT}/preds_cnn.csv")

# 1) Overall Accuracy & Macro-F1 (bar chart)
labels = ["Baseline (TF-IDF+LR)", "CNN"]
accs = [base_metrics["accuracy"], cnn_metrics["accuracy"]]
f1s  = [base_metrics["macro_f1"], cnn_metrics["macro_f1"]]

fig = plt.figure(figsize=(6,4))
x = np.arange(len(labels))
w = 0.35
plt.bar(x-w/2, accs, width=w, label="Accuracy")
plt.bar(x+w/2, f1s,  width=w, label="Macro-F1")
plt.xticks(x, labels, rotation=10)
plt.ylim(0,1.0)
plt.title("Overall Metrics")
plt.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/cmp_overall_bar.png", dpi=150)
plt.close(fig)

# 2) Per-class Precision/Recall/F1 (grouped bars)
def per_class_from_report(rep):
    # classes are "0","1","2","3"
    classes = ['0','1','2','3']
    prec = [rep[c]['precision'] for c in classes]
    rec  = [rep[c]['recall'] for c in classes]
    f1   = [rep[c]['f1-score'] for c in classes]
    return prec, rec, f1

b_prec, b_rec, b_f1 = per_class_from_report(base_metrics['report'])
c_prec, c_rec, c_f1 = per_class_from_report(cnn_metrics['report'])

def grouped_plot(values_a, values_b, ylabel, fname):
    fig = plt.figure(figsize=(7,4))
    idx = np.arange(4)
    w = 0.35
    plt.bar(idx-w/2, values_a, width=w, label="Baseline")
    plt.bar(idx+w/2, values_b, width=w, label="CNN")
    plt.xticks(idx, ["World","Sports","Business","Sci/Tech"])
    plt.ylim(0,1.0)
    plt.ylabel(ylabel); plt.title(f"Per-class {ylabel}")
    plt.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}", dpi=150)
    plt.close(fig)

grouped_plot(b_prec, c_prec, "Precision", "cmp_perclass_precision.png")
grouped_plot(b_rec,  c_rec,  "Recall",    "cmp_perclass_recall.png")
grouped_plot(b_f1,   c_f1,   "F1-score",  "cmp_perclass_f1.png")

# 3) Confusion matrices side-by-side
def load_cm(df):
    y_true = df['y_true'].values
    y_pred = df['y_pred'].values
    return confusion_matrix(y_true, y_pred)

cm_b = load_cm(base_preds)
cm_c = load_cm(cnn_preds)

fig, axes = plt.subplots(1,2, figsize=(9,4))
for ax, cm, title in zip(axes, [cm_b, cm_c], ["Baseline", "CNN"]):
    im = ax.imshow(cm)
    ax.set_title(f"Confusion Matrix - {title}")
    ax.set_xlabel("Pred"); ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(f"{OUT}/cmp_confusions.png", dpi=150)
plt.close(fig)

# 4) Confidence histograms: correct vs wrong (model calibration feel)
def conf_hist(df, model_name):
    probs = df[[c for c in df.columns if c.startswith('p_')]].values
    conf = probs.max(axis=1)
    correct = (df['y_true'] == df['y_pred']).values

    fig = plt.figure(figsize=(6,4))
    plt.hist(conf[correct], bins=20, alpha=0.7, label='Correct')
    plt.hist(conf[~correct], bins=20, alpha=0.7, label='Wrong')
    plt.title(f"Confidence Distribution — {model_name}")
    plt.xlabel("Max predicted probability")
    plt.ylabel("Count")
    plt.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/conf_hist_{model_name.lower()}.png", dpi=150)
    plt.close(fig)

conf_hist(base_preds, "Baseline")
conf_hist(cnn_preds,  "CNN")

# 5) ROC curves (one-vs-rest) if probs available (they are)
def multiclass_roc(df, model_name):
    y_true = df['y_true'].values
    y_onehot = np.eye(4)[y_true]
    probs = df[[c for c in df.columns if c.startswith('p_')]].values

    fig = plt.figure(figsize=(6,5))
    for i, c in enumerate(["World","Sports","Business","Sci/Tech"]):
        fpr, tpr, _ = roc_curve(y_onehot[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{c} (AUC={roc_auc:.3f})")
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title(f"One-vs-Rest ROC — {model_name}")
    plt.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/roc_{model_name.lower()}.png", dpi=150)
    plt.close(fig)

multiclass_roc(base_preds, "Baseline")
multiclass_roc(cnn_preds,  "CNN")

# 6) Error overlap (who fails where)
b_err = set(base_preds.index[base_preds.y_true != base_preds.y_pred].tolist())
c_err = set(cnn_preds.index[cnn_preds.y_true != cnn_preds.y_pred].tolist())
both  = b_err & c_err
only_b = b_err - c_err
only_c = c_err - b_err

with open(f"{OUT}/cmp_error_overlap.txt","w") as f:
    f.write(f"Baseline-only errors: {len(only_b)}\n")
    f.write(f"CNN-only errors: {len(only_c)}\n")
    f.write(f"Both error on same items: {len(both)}\n")

print("Saved comparison figures in:", OUT)
