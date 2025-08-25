import argparse, os, json
from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchtext.data.utils import get_tokenizer
from data import load_ag_news
from model import TextCNN


class TextDS(Dataset):
    def __init__(self, texts, labels, vocab, tokenizer, max_len=80, pad=0, unk=1):
        self.texts, self.labels = texts, labels
        self.vocab, self.tok = vocab, tokenizer
        self.max_len, self.pad, self.unk = max_len, pad, unk
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        ids = [self.vocab.get(t, self.unk) for t in self.tok(self.texts[i])][:self.max_len]
        ids += [self.pad]*(self.max_len-len(ids))
        return torch.tensor(ids), torch.tensor(self.labels[i])

def build_vocab(texts, tokenizer, min_freq=1):
    cnt = Counter()
    for t in texts: cnt.update(tokenizer(t))
    vocab = {"<pad>":0, "<unk>":1}
    for tok, c in cnt.most_common():
        if c>=min_freq and tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab

parser = argparse.ArgumentParser()
parser.add_argument('--train_n', type=int, default=12000)
parser.add_argument('--test_n', type=int, default=4000)
parser.add_argument('--max_len', type=int, default=80)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--epochs', type=int, default=5)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--emb_dim', type=int, default=100)
parser.add_argument('--out', type=str, default='results')
args = parser.parse_args()

os.makedirs(args.out, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
X_train, y_train, X_test, y_test = load_ag_news(args.train_n, args.test_n)

tok = get_tokenizer('basic_english')
vocab = build_vocab(X_train, tok)
train_ds = TextDS(X_train, y_train, vocab, tok, max_len=args.max_len)
test_ds  = TextDS(X_test, y_test, vocab, tok, max_len=args.max_len)
train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=args.batch_size)

model = TextCNN(vocab_size=len(vocab), emb_dim=args.emb_dim).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
crit = nn.CrossEntropyLoss()

for epoch in range(1, args.epochs+1):
    model.train()
    for xb, yb in tqdm(train_loader, desc=f"epoch {epoch}"):
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()

# Evaluate
from sklearn.metrics import classification_report
import torch.nn.functional as F
import pandas as pd

model.eval()
all_logits, all_pred, all_true, all_text = [], [], [], []

with torch.no_grad():
    for (xb, yb), start in zip(test_loader, range(0, len(test_ds), args.batch_size)):
        logits = model(xb.to(device))
        probs = F.softmax(logits, dim=1).cpu()
        preds = probs.argmax(1)

        all_logits.append(probs)
        all_pred += preds.tolist()
        all_true += yb.tolist()
        # grab the original texts for analysis
        batch_texts = test_ds.texts[start:start+len(yb)]
        all_text += batch_texts

probs = torch.cat(all_logits, dim=0).numpy()

acc = accuracy_score(all_true, all_pred)
macro_f1 = f1_score(all_true, all_pred, average='macro')
report = classification_report(all_true, all_pred, output_dict=True)

with open(f"{args.out}/cnn_metrics.json", 'w') as f:
    json.dump({'accuracy': acc, 'macro_f1': macro_f1, 'report': report}, f, indent=2)

cm = confusion_matrix(all_true, all_pred)
fig = plt.figure()
plt.imshow(cm); plt.title('Confusion Matrix - CNN'); plt.colorbar(); plt.ylabel('True'); plt.xlabel('Pred')
fig.savefig(f"{args.out}/confusion_matrix_cnn.png", bbox_inches='tight')
plt.close(fig)

# per-example predictions
df = pd.DataFrame({
    'text': all_text,
    'y_true': all_true,
    'y_pred': all_pred,
})
for i in range(probs.shape[1]):
    df[f'p_{i}'] = probs[:, i]
df.to_csv(f"{args.out}/preds_cnn.csv", index=False)

print({'accuracy': acc, 'macro_f1': macro_f1})
