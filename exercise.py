import bz2

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import precision_score, recall_score, f1_score
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader


def get_labels_and_texts(file, n=500000):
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


vocab = {}
for text in train_texts:
    for word in text.split():
        if word not in vocab:
            vocab[word] = len(vocab) 

max_length = 50
x_train_tok = torch.zeros((len(train_texts), max_length), dtype=torch.long)
x_test_tok = torch.zeros((len(test_texts), max_length), dtype=torch.long)

for i, text in enumerate(train_texts):
    tokens = [vocab.get(word,0) for word in text.split()[:max_length]]
    x_train_tok[i, :len(tokens)] = torch.tensor(tokens)

for i, text in enumerate(test_texts):
    tokens = [vocab.get(word,0) for word in text.split()[:max_length]]
    x_test_tok[i, :len(tokens)] = torch.tensor(tokens)




vectorizer = CountVectorizer(max_features=5000)
vectorizer.fit(train_texts)

train_texts_vec = vectorizer.transform(train_texts)
test_texts_vec = vectorizer.transform(test_texts)

x_train = train_texts_vec
y_train = train_labels

x_test = test_texts_vec
y_test = test_labels

x_train_t = torch.tensor(x_train.toarray(), dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
x_test_t = torch.tensor(x_test.toarray(), dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)
loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=5, shuffle=True)

################
# Base variant #
################

model = torch.nn.Sequential(
    nn.Linear(5000, 100),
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
