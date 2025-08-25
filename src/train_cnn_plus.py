# src/train_cnn_plus.py
# Improved TextCNN training with val split, AdamW, OneCycleLR, optional GloVe init, and richer logging.
import argparse, os, json, math, random
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from torchtext.data.utils import get_tokenizer

# local imports
from data import load_ag_news          # returns X_train, y_train, X_test, y_test
from model import TextCNN              # same as your model.py

# -----------------------------
# Repro
# -----------------------------
def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# -----------------------------
# Dataset & Vocab
# -----------------------------
class TextDS(Dataset):
    def __init__(self, texts, labels, vocab, tokenizer, max_len=120, pad=0, unk=1):
        self.texts, self.labels = texts, labels
        self.vocab, self.tok = vocab, tokenizer
        self.max_len, self.pad, self.unk = max_len, pad, unk
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        ids = [self.vocab.get(t, self.unk) for t in self.tok(self.texts[i])][:self.max_len]
        ids += [self.pad] * (self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(self.labels[i], dtype=torch.long)

def build_vocab(texts, tokenizer, min_freq=1):
    cnt = Counter()
    for t in texts:
        cnt.update(tokenizer(t))
    vocab = {"<pad>":0, "<unk>":1}
    for tok, c in cnt.most_common():
        if c >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab

# -----------------------------
# Optional: GloVe init
# -----------------------------
def maybe_load_glove(vocab, dim=100):
    """
    Returns an embedding matrix [|vocab|, dim] initialized from GloVe if available.
    Falls back to None if torchtext GloVe isn't present.
    """
    try:
        # torchtext 0.18 still ships GloVe vectors
        from torchtext.vocab import GloVe
        glove = GloVe(name="6B", dim=dim)  # downloads to ~/.vector_cache on first call
        emb = torch.randn(len(vocab), dim) * 0.02
        emb[0] = torch.zeros(dim)  # pad idx
        # map tokens that exist
        for tok, idx in vocab.items():
            if tok in glove.stoi:
                emb[idx] = glove.vectors[glove.stoi[tok]]
        return emb
    except Exception as e:
        print(f"[warn] GloVe init skipped: {e}")
        return None

# -----------------------------
# Train / Eval
# -----------------------------
def train_one_epoch(model, loader, opt, crit, device, scheduler=None, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        logits = model(xb)
        loss = crit(logits, yb)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, device, texts_ref=None, out_pred_path=None):
    model.eval()
    all_pred, all_true = [], []
    prob_chunks = []
    all_texts = []
    for i, (xb, yb) in enumerate(loader):
        xb = xb.to(device)
        logits = model(xb)
        probs = F.softmax(logits, dim=1).cpu()
        preds = probs.argmax(1)
        all_pred += preds.tolist()
        all_true += yb.tolist()
        prob_chunks.append(probs)
        if texts_ref is not None:
            # Align to slice using batch index * batch_size; safer: accumulate direct
            start = i * loader.batch_size
            all_texts += texts_ref[start:start+len(yb)]

    # concat probs without numpy dependency
    probs = torch.cat(prob_chunks, dim=0)

    acc = accuracy_score(all_true, all_pred)
    macro_f1 = f1_score(all_true, all_pred, average='macro')
    report = classification_report(all_true, all_pred, output_dict=True)
    cm = confusion_matrix(all_true, all_pred)

    # Optional: save per-example predictions
    if out_pred_path is not None and texts_ref is not None:
        df = pd.DataFrame({
            "text": all_texts,
            "y_true": all_true,
            "y_pred": all_pred
        })
        for i in range(probs.shape[1]):
            df[f"p_{i}"] = probs[:, i].tolist()
        df.to_csv(out_pred_path, index=False)

    return {"acc": acc, "macro_f1": macro_f1, "report": report, "cm": cm}

# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_n', type=int, default=12000)
    parser.add_argument('--test_n', type=int, default=4000)
    parser.add_argument('--val_size', type=int, default=1000, help="size taken from end of train as validation")
    parser.add_argument('--max_len', type=int, default=120)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--lr', type=float, default=8e-4)
    parser.add_argument('--emb_dim', type=int, default=200)
    parser.add_argument('--kernel_sizes', type=str, default="3,4,5,7")
    parser.add_argument('--num_filters', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=str, default='results')
    parser.add_argument('--use_glove', action='store_true', help='initialize embeddings with GloVe (6B)')
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load data
    X_train, y_train, X_test, y_test = load_ag_news(args.train_n, args.test_n)
    tok = get_tokenizer('basic_english')

    # Build vocab on full train
    vocab = build_vocab(X_train, tok)
    pad_idx, unk_idx = 0, 1

    # Split val from end of train (simple & deterministic)
    val_size = min(args.val_size, len(X_train)//10) if args.val_size > 0 else 0
    if val_size > 0:
        X_tr, y_tr = X_train[:-val_size], y_train[:-val_size]
        X_val, y_val = X_train[-val_size:], y_train[-val_size:]
    else:
        X_tr, y_tr = X_train, y_train
        X_val, y_val = [], []

    # Datasets & loaders
    train_ds = TextDS(X_tr, y_tr, vocab, tok, max_len=args.max_len, pad=pad_idx, unk=unk_idx)
    test_ds  = TextDS(X_test, y_test, vocab, tok, max_len=args.max_len, pad=pad_idx, unk=unk_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    if val_size > 0:
        val_ds = TextDS(X_val, y_val, vocab, tok, max_len=args.max_len, pad=pad_idx, unk=unk_idx)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)
    else:
        val_loader = None

    # Model
    ks = tuple(int(k.strip()) for k in args.kernel_sizes.split(',') if k.strip())
    model = TextCNN(
        vocab_size=len(vocab),
        emb_dim=args.emb_dim,
        num_classes=4,
        kernel_sizes=ks,
        num_filters=args.num_filters,
        pad_idx=pad_idx,
        dropout=args.dropout
    ).to(device)

    # Optional GloVe init
    if args.use_glove:
        emb = maybe_load_glove(vocab, dim=args.emb_dim)
        if emb is not None and emb.shape[1] == args.emb_dim:
            with torch.no_grad():
                model.embedding.weight[:emb.shape[0]].copy_(emb)
            print(f"[info] Initialized embeddings from GloVe 6B.{args.emb_dim}d")
        else:
            print("[warn] GloVe dim mismatch or unavailable; skipping init")

    # Optimizer, scheduler, loss
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_epoch
    )
    crit = nn.CrossEntropyLoss()

    # Training loop with val tracking + early stopping
    best_val_f1 = -1.0
    best_state = None
    patience, bad_epochs = 3, 0

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, opt, crit, device, scheduler=sched, grad_clip=1.0)

        msg = f"epoch {epoch:02d} | train_loss={tr_loss:.4f}"

        if val_loader is not None:
            val_stats = evaluate(model, val_loader, device)
            msg += f" | val_acc={val_stats['acc']:.4f} val_f1={val_stats['macro_f1']:.4f}"
            # early stopping on val F1
            if val_stats['macro_f1'] > best_val_f1:
                best_val_f1 = val_stats['macro_f1']
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
        print(msg)

        if val_loader is not None and bad_epochs >= patience:
            print(f"[info] Early stopping at epoch {epoch} (patience={patience})")
            break

    # Restore best (if we tracked val)
    if best_state is not None:
        model.load_state_dict(best_state)

    # Final test evaluation (+ save per-example preds)
    test_stats = evaluate(
        model, test_loader, device,
        texts_ref=test_ds.texts,
        out_pred_path=f"{args.out}/preds_cnn_plus.csv"
    )

    # Save metrics JSON
    with open(f"{args.out}/cnn_plus_metrics.json", "w") as f:
        json.dump(
            {"accuracy": test_stats["acc"], "macro_f1": test_stats["macro_f1"], "report": test_stats["report"]},
            f, indent=2
        )

    # Save confusion matrix image
    cm = test_stats["cm"]
    fig = plt.figure()
    plt.imshow(cm)
    plt.title('Confusion Matrix - CNN+')
    plt.colorbar(); plt.ylabel('True'); plt.xlabel('Pred')
    fig.savefig(f"{args.out}/confusion_matrix_cnn_plus.png", bbox_inches='tight')
    plt.close(fig)

    # Save model weights
    torch.save(model.state_dict(), f"{args.out}/textcnn_plus.pt")

    print({"accuracy": test_stats["acc"], "macro_f1": test_stats["macro_f1"]})
    print(f"[done] Saved: cnn_plus_metrics.json, preds_cnn_plus.csv, confusion_matrix_cnn_plus.png, textcnn_plus.pt in {args.out}/")

if __name__ == "__main__":
    main()
