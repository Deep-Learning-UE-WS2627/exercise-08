import argparse
import bz2
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PAD = 0
UNK = 1
MAX_LENGTH = 100
MAX_VOCAB = 10000
EMBEDDING_DIM = 32
BATCH_SIZE = 128
SEED = 42


def get_labels_and_texts(file, n=5000):
    labels = []
    texts = []
    with bz2.BZ2File(file) as data:
        for i, line in enumerate(data):
            if i >= n:
                break
            x = line.decode("utf-8")
            labels.append(int(x[9]) - 1)
            texts.append(x[10:].strip())
    return np.array(labels), texts


# Step 3: Tokenization and preprocessing (as in the session example).
def tokenize(text):
    return re.findall(r"[\w']+", text.lower())


def build_vocabulary(tokenized_texts):
    counts = Counter(word for words in tokenized_texts for word in words)
    # Reserve 0 for padding and 1 for words unseen during training.
    return {
        word: idx
        for idx, (word, _) in enumerate(
            counts.most_common(MAX_VOCAB - 2), start=2
        )
    }


def encode_texts(tokenized_texts, word_index):
    sequences = []
    for words in tokenized_texts:
        ids = [word_index.get(word, UNK) for word in words[:MAX_LENGTH]]
        ids += [PAD] * (MAX_LENGTH - len(ids))
        sequences.append(ids)
    # nn.Embedding expects integer indices, not floating-point features.
    return torch.tensor(sequences, dtype=torch.long)


# Step 4: Learn embeddings jointly with the sentiment classifier.
def create_model(vocab_size):
    return nn.Sequential(
        nn.Embedding(vocab_size, EMBEDDING_DIM, padding_idx=PAD),
        nn.Flatten(),
        nn.Linear(MAX_LENGTH * EMBEDDING_DIM, 100),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(100, 1),
    )


def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            total_loss += loss_fn(logits, yb).item() * len(yb)
            # sigmoid(logit) > 0.5 is equivalent to logit > 0.
            correct += ((logits > 0) == yb.bool()).sum().item()
            total += len(yb)
    return total_loss / total, correct / total


def experiment(train_labels, train_texts, test_labels, test_texts, epochs):
    torch.manual_seed(SEED)
    train_tokens = [tokenize(text) for text in train_texts]
    test_tokens = [tokenize(text) for text in test_texts]

    # Fit the vocabulary on training reviews ONLY.
    word_index = build_vocabulary(train_tokens)
    x_train = encode_texts(train_tokens, word_index)
    x_test = encode_texts(test_tokens, word_index)
    y_train = torch.tensor(train_labels, dtype=torch.float32).reshape(-1, 1)
    y_test = torch.tensor(test_labels, dtype=torch.float32).reshape(-1, 1)

    train_data = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    train_eval_loader = DataLoader(train_data, batch_size=BATCH_SIZE)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=BATCH_SIZE)

    model = create_model(len(word_index) + 2)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"\nTraining reviews: {len(train_data)}, vocabulary: {len(word_index) + 2}", flush=True)
    print(model, flush=True)
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(yb)
            correct += ((logits.detach() > 0) == yb.bool()).sum().item()
        print(
            f"Epoch {epoch + 1:02d}/{epochs}: "
            f"loss={running_loss / len(train_data):.4f}, "
            f"accuracy={correct / len(train_data):.4f}", flush=True
        )

    train_loss, train_accuracy = evaluate(model, train_eval_loader, loss_fn)
    test_loss, test_accuracy = evaluate(model, test_loader, loss_fn)
    print(f"Final train loss: {train_loss:.4f}, accuracy: {train_accuracy:.4f}", flush=True)
    print(f"Test loss: {test_loss:.4f}, accuracy: {test_accuracy:.4f}", flush=True)
    return train_accuracy, test_accuracy, test_loss


def main():
    parser = argparse.ArgumentParser(description="Exercise 8: Embeddings")
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--train-sizes", nargs="+", type=int, default=[5000, 50000])
    parser.add_argument("--test-size", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(*args.train_sizes, args.test_size, args.epochs, args.threads) <= 0:
        parser.error("Sizes, epochs and threads must be positive.")
    torch.set_num_threads(args.threads)

    train_labels, train_texts = get_labels_and_texts(
        args.data_dir / "train.ft.txt.bz2", n=max(args.train_sizes)
    )
    test_labels, test_texts = get_labels_and_texts(
        args.data_dir / "test.ft.txt.bz2", n=args.test_size
    )
    if len(train_texts) < max(args.train_sizes) or len(test_texts) < args.test_size:
        parser.error("Not enough reviews for the requested sample sizes.")

    results = []
    for n in args.train_sizes:
        scores = experiment(
            train_labels[:n], train_texts[:n], test_labels, test_texts, args.epochs
        )
        results.append((n, *scores))

    print("\nSummary")
    print("Train size | Train accuracy | Test accuracy | Test loss")
    for n, train_acc, test_acc, loss in results:
        print(f"{n:10d} | {train_acc:14.4f} | {test_acc:13.4f} | {loss:.4f}")


if __name__ == "__main__":
    main()
