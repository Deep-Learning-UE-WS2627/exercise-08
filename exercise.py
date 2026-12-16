import bz2
import re
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score

N_TRAIN = 200_000   # Trainingsmenge; für einen ersten Testlauf z. B. 12_000
N_TEST = 12_000
N_VAL = 5_000       # vom Training abgezweigt, um die beste Epoche zu wählen
VOCAB_SIZE = 20_000
MAX_LEN = 100       # feste Sequenzlänge in Tokens
EMB_DIM = 50
EPOCHS = 8
BATCH_SIZE = 64

PAD, UNK = 0, 1     # reservierte IDs
TOKEN_RE = re.compile(r"[a-z0-9']+")
device = "cuda" if torch.cuda.is_available() else "cpu"


def get_labels_and_texts(file, n=12000):
    labels = []
    texts = []
    with bz2.open(file, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            labels.append(int(line[9]) - 1)
            texts.append(line[10:].strip())
    return np.array(labels), texts


#Schritt 3: Preprocessing
def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def build_vocab(texts, size=VOCAB_SIZE):
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    # IDs 0 und 1 sind für Padding und unbekannte Wörter reserviert
    return {word: i for i, (word, _) in enumerate(counts.most_common(size - 2), start=2)}


def encode(texts, vocab, max_len=MAX_LEN):
    # Matrix ist mit PAD vorbelegt; lange Texte werden abgeschnitten
    x = torch.full((len(texts), max_len), PAD, dtype=torch.long)
    for row, text in enumerate(texts):
        ids = [vocab.get(tok, UNK) for tok in tokenize(text)[:max_len]]
        x[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return x


#Schritt 4: Embedding
def make_model(vocab_size, max_len=MAX_LEN, emb_dim=EMB_DIM):
    return nn.Sequential(
        nn.Embedding(vocab_size, emb_dim, padding_idx=PAD),  # (batch, max_len, emb_dim)
        nn.Flatten(),                                        # (batch, max_len * emb_dim)
        nn.Dropout(0.5),
        nn.Linear(max_len * emb_dim, 64),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(64, 1),
        nn.Sigmoid(),
    )


def predict(model, x):
    model.eval()
    with torch.no_grad():
        # in Batches, damit auch große Datenmengen in den Speicher passen
        preds = [(model(batch.to(device)) > 0.5).int().cpu() for batch in x.split(1024)]
    return torch.cat(preds).numpy().ravel()


def evalu(model, x, y):
    y_pred = predict(model, x)
    print("precision:", precision_score(y, y_pred))
    print("recall:", recall_score(y, y_pred))
    print("f1:", f1_score(y, y_pred))


def train(model, loader, x_val, y_val, epochs=EPOCHS):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCELoss()
    best_f1, best_state = -1.0, None
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        val_f1 = f1_score(y_val, predict(model, x_val))
        print(f"Epoche {epoch + 1}: Loss {total_loss / len(loader):.4f} | Val-F1 {val_f1:.3f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)  # Stand der besten Epoche wiederherstellen
    return model


def main():
    torch.manual_seed(42)
    test_labels, test_texts = get_labels_and_texts("data/test.ft.txt.bz2", N_TEST)
    labels, texts = get_labels_and_texts("data/train.ft.txt.bz2", N_TRAIN + N_VAL)

    val_labels, val_texts = labels[:N_VAL], texts[:N_VAL]
    train_labels, train_texts = labels[N_VAL:], texts[N_VAL:]

    # Vokabular nur auf den Trainingsdaten lernen
    vocab = build_vocab(train_texts)
    x_train = encode(train_texts, vocab)
    x_val = encode(val_texts, vocab)
    x_test = encode(test_texts, vocab)
    y_train = torch.tensor(train_labels, dtype=torch.float32).unsqueeze(1)
    print(x_train.shape, x_val.shape, x_test.shape)

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    model = make_model(len(vocab) + 2).to(device)
    train(model, loader, x_val, val_labels)

    print("--- Test ---")
    evalu(model, x_test, test_labels)


if __name__ == "__main__":
    main()