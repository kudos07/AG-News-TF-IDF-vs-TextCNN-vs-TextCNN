import torch
import torch.nn as nn

class TextCNN(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, num_classes=4, kernel_sizes=(3,4,5), num_filters=64, pad_idx=0, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters*len(kernel_sizes), num_classes)
    def forward(self, x):
        emb = self.embedding(x).transpose(1,2)
        feats = [torch.relu(conv(emb)).max(dim=2).values for conv in self.convs]
        out = self.dropout(torch.cat(feats, dim=1))
        return self.fc(out)