import argparse, os, json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
from data import load_ag_news

parser = argparse.ArgumentParser()
parser.add_argument('--train_n', type=int, default=12000)
parser.add_argument('--test_n', type=int, default=4000)
parser.add_argument('--out', type=str, default='results')
args = parser.parse_args()

os.makedirs(args.out, exist_ok=True)
X_train, y_train, X_test, y_test = load_ag_news(args.train_n, args.test_n)

pipe = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=50000, ngram_range=(1,2)) ),
    ('clf', LogisticRegression(max_iter=1000))
])
pipe.fit(X_train, y_train)

from sklearn.metrics import classification_report

pred = pipe.predict(X_test)
proba = pipe.predict_proba(X_test)

acc = accuracy_score(y_test, pred)
macro_f1 = f1_score(y_test, pred, average='macro')
cm = confusion_matrix(y_test, pred)
report = classification_report(y_test, pred, output_dict=True)

# metrics
with open(f"{args.out}/baseline_metrics.json", 'w') as f:
    json.dump({'accuracy': acc, 'macro_f1': macro_f1, 'report': report}, f, indent=2)

# confusion matrix plot
fig = plt.figure()
plt.imshow(cm, interpolation='nearest')
plt.title('Confusion Matrix - TFIDF+LR')
plt.colorbar(); plt.ylabel('True'); plt.xlabel('Pred')
fig.savefig(f"{args.out}/confusion_matrix_baseline.png", bbox_inches='tight')
plt.close(fig)

# per-example predictions (needed for comparisons)
pd.DataFrame({
    'text': X_test,
    'y_true': y_test,
    'y_pred': pred,
    **{f'p_{i}': proba[:, i] for i in range(proba.shape[1])}
}).to_csv(f"{args.out}/preds_baseline.csv", index=False)

# hardest confident errors (keep)
conf = proba.max(axis=1)
rows = []
for i,(yt, yp) in enumerate(zip(y_test, pred)):
    if yt!=yp:
        rows.append({'text': X_test[i], 'true': int(yt), 'pred': int(yp), 'pred_conf': float(conf[i])})
rows = sorted(rows, key=lambda r: r['pred_conf'], reverse=True)
pd.DataFrame(rows[:100]).to_csv(f"{args.out}/worst_examples_baseline.csv", index=False)

print({'accuracy': acc, 'macro_f1': macro_f1})
