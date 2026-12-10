import bz2
import gzip
import re
from collections import Counter

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader


def get_labels_and_texts(file, n=5000):
    labels = []
    texts = []
    i = 0
    for line in bz2.BZ2File(file):
        x = line.decode("utf-8")
        labels.append(int(x[9]) - 1)
        texts.append(x[10:].strip())
        i = i + 1
        if i >= n:
          return np.array(labels), texts
    return np.array(labels), texts


train_labels, train_texts = get_labels_and_texts('data/train.ft.txt.bz2')
test_labels, test_texts = get_labels_and_texts('data/test.ft.txt.bz2')

# So geht's auch:
# variable = get_labels_and_texts('data/test.ft.txt.bz2')
# test_labels = variable[0]
# test_texts = variable[1]

def tokenize(text):
    return re.findall(r"[\w']+", text.lower())


tokenized_train = [tokenize(text) for text in train_texts]
word_counts = Counter(word for words in tokenized_train for word in words)
word_index = {
    word: idx
    for idx, (word, _) in enumerate(word_counts.most_common(), start=1)
}
vocab_size = len(word_index) + 1

encoded_train = [
    [word_index[word] for word in words]
    for words in tokenized_train
]
MAX_LENGTH = max(len(sequence) for sequence in encoded_train)

def pad_and_encode(texts):
    encoded = [
        [word_index.get(word, 0) for word in tokenize(text)[:MAX_LENGTH]]
        for text in texts
    ]
    return torch.tensor(
        [sequence + [0] * (MAX_LENGTH - len(sequence)) for sequence in encoded],
        dtype=torch.long,
    )


x_train_t = pad_and_encode(train_texts)
x_test_t = pad_and_encode(test_texts)
y_train = train_labels
y_test = test_labels
y_train_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
y_test_t = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)
loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=5, shuffle=True)

def load_pretrained_embeddings(file, word_index):
    embeddings = torch.zeros((len(word_index) + 1, 50), dtype=torch.float32)
    with gzip.open(file, "rt", encoding="utf-8") as vector_file:
        next(vector_file)
        for line in vector_file:
            word, *values = line.rstrip().split(" ")
            if word in word_index:
                embeddings[word_index[word]] = torch.tensor(
                    [float(value) for value in values],
                    dtype=torch.float32,
                )
    return embeddings


pretrained_embeddings = load_pretrained_embeddings(
    "data/glove-wiki-gigaword-50.gz",
    word_index,
)
embedding_dim = pretrained_embeddings.shape[1]

################
# Base variant #
################

model = torch.nn.Sequential(
    nn.Embedding.from_pretrained(
        pretrained_embeddings,
        freeze=True,
        padding_idx=0,
    ),
    nn.Flatten(),
    nn.Linear(MAX_LENGTH * embedding_dim, 100),
    nn.Sigmoid(),
    nn.Linear(100, 1),
    nn.Sigmoid(),
)

loss_fn = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for epoch in range(25):
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    predictions = torch.cat([model(batch) for batch in x_test_t.split(100)])
    y_pred = (predictions > 0.5).reshape(-1)

accuracy = (y_pred == y_test_t.reshape(-1)).float().mean().item()
print(f"Test accuracy: {accuracy:.4f}")
