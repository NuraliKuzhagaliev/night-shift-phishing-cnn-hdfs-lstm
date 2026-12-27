"""Shared code of the two detectors: encoding, models, training and metrics.

The notebooks and predict.py import this file, so a model is always built and
fed in exactly the same way during training and in production.
"""

import copy
import random
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

ROOT = Path(__file__).resolve().parent
DATA, MODELS, RESULTS, FIGURES = (ROOT / name for name in ("data", "models", "results", "figures"))
SEED = 42
PAD, UNKNOWN = 0, 1


def set_seed(seed=SEED):
    """Fix every random generator that the project uses."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- encoding
def normalise_url(url):
    """Remove the format of a URL: case, scheme, leading www. and trailing /."""
    url = re.sub(r"^https?://", "", url.lower())
    return re.sub(r"^www\.", "", url).rstrip("/")


def parse_events(text):
    """'[E5,E22]' or 'e5 e22' -> ['E5', 'E22']."""
    return re.findall(r"E\d+", str(text).upper())


def build_vocab(sequences):
    """Map every token of the training sequences to 2, 3, ... (0 = pad, 1 = unknown)."""
    tokens = sorted({token for sequence in sequences for token in sequence})
    return {token: index for index, token in enumerate(tokens, start=2)}


def encode(sequences, vocab, max_len):
    """Turn sequences into a padded index matrix and the true lengths.

    Longer sequences are cut at max_len. The length is at least 1 because an
    RNN cannot read an empty sequence.
    """
    matrix = np.full((len(sequences), max_len), PAD, dtype=np.int64)
    lengths = np.ones(len(sequences), dtype=np.int64)
    for row, sequence in enumerate(sequences):
        indices = [vocab.get(token, UNKNOWN) for token in sequence[:max_len]]
        matrix[row, : len(indices)] = indices
        lengths[row] = max(len(indices), 1)
    return torch.from_numpy(matrix), torch.from_numpy(lengths)


# ------------------------------------------------------------------ models
class CharCNN(nn.Module):
    """Embedding -> Conv1d -> ReLU -> global max pooling -> dropout -> logit."""

    def __init__(self, vocab_size, embedding=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding, padding_idx=PAD)
        self.conv = nn.Conv1d(embedding, filters, kernel)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(filters, 1)

    def forward(self, x, lengths=None):
        x = self.embedding(x).transpose(1, 2)  # (batch, embedding, characters)
        x = torch.relu(self.conv(x))
        x = x.max(dim=2).values  # strongest match of every filter
        return self.output(self.dropout(x)).squeeze(1)


class LogLSTM(nn.Module):
    """Embedding -> one LSTM layer -> last hidden state -> logit."""

    def __init__(self, vocab_size, embedding=16, hidden=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding, padding_idx=PAD)
        self.lstm = nn.LSTM(embedding, hidden, batch_first=True)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embedding(x), lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)  # hidden state after the last real event
        return self.output(hidden[-1]).squeeze(1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------- training
@torch.no_grad()
def predict_scores(model, x, lengths, batch_size=2048):
    """Probability of class 1 for every row."""
    model.eval()
    parts = [
        torch.sigmoid(model(x[i : i + batch_size], lengths[i : i + batch_size]).double())
        for i in range(0, len(x), batch_size)
    ]
    return torch.cat(parts).numpy()


def train_model(model, train, val, epochs=10, batch_size=256, lr=1e-3, patience=2):
    """Train with early stopping on validation PR-AUC and restore the best epoch.

    train and val are tuples (x, lengths, y) of tensors.
    """
    x, lengths, y = train
    pos_weight = (y == 0).sum() / (y == 1).sum()
    loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history, best_score, best_state = [], -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(x)).split(batch_size):
            optimizer.zero_grad()
            loss = loss_function(model(x[batch], lengths[batch]), y[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        val_loss, val_pr_auc = validate(model, val, loss_function)
        history.append({"epoch": epoch, "train_loss": total / len(x), "val_loss": val_loss, "val_pr_auc": val_pr_auc})
        print(
            "epoch {epoch:2d}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  val PR-AUC {val_pr_auc:.5f}".format(
                **history[-1]
            )
        )
        if val_pr_auc > best_score:
            best_score, best_epoch = val_pr_auc, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            print(f"early stop, best epoch: {best_epoch}")
            break
    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def validate(model, val, loss_function, batch_size=2048):
    """Weighted loss and PR-AUC on the validation split."""
    model.eval()
    x, lengths, y = val
    logits = torch.cat(
        [model(x[i : i + batch_size], lengths[i : i + batch_size]) for i in range(0, len(x), batch_size)]
    )
    return loss_function(logits, y).item(), float(average_precision_score(y.numpy(), logits.numpy()))


# ----------------------------------------------------------------- metrics
def best_f1_threshold(y, score):
    """Score threshold with the highest F1 (call it on validation only)."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


def evaluate(y, score, threshold):
    """PR-AUC and the metrics at a fixed threshold."""
    y, alert = np.asarray(y), np.asarray(score) >= threshold
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, alert, labels=[0, 1]).ravel())
    return {
        "PR-AUC": float(average_precision_score(y, score)),
        "F1": 2 * tp / max(2 * tp + fp + fn, 1),
        "Precision": tp / max(tp + fp, 1),
        "Recall": tp / max(tp + fn, 1),
        "FPR": fp / max(fp + tn, 1),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Alerts per 10,000": 1e4 * float(alert.mean()),
    }
