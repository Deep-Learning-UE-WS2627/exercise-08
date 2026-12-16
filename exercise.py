import bz2
import re   
from collections import Counter
import numpy as np 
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


train_labels, train_texts = get_labels_and_texts('data/train.ft.txt.bz2', n=5000)
test_labels, test_texts = get_labels_and_texts('data/test.ft.txt.bz2', n=5000)

#step 3 

def tokenize(text):
    return re.findall(r"[\w']+", text.lower())

train_tokens = [tokenize(text) for text in train_texts]
test_tokens = [tokenize(text) for text in test_texts]

word_counts = Counter(word for words in train_tokens for word in words)
word_index = {word: idx for idx, (word, _) in enumerate(word_counts.most_common(1000), start=1)}
vocab_size = len(word_index) + 1

train_sequences = [[word_index.get[word] for word in tokens] for tokens in train_tokens]
test_sequences = [[word_index.get(word, 0) for word in tokens] for tokens in test_tokens]

max_length = 100

def pad_sequences(sequences, max_length):
    padded = []
    for seq in sequences:
        turncated = seq[:max_length]
        padded_seq = turncated + [0] * (max_length - len(turncated))
        padded.append(padded_seq)
        return torch.tensor(padded, dtype=torch.long)

x_train = pad_sequences(train_sequences, max_length)
y_train = torch.tensor(train_labels, dtype=torch.long)
x_test = pad_sequences(test_sequences, max_length)
y_test = torch.tensor(test_labels, dtype=torch.long)

loader = DataLoader(TensorDataset(x_train, y_train_), batch_size=32, shuffle=True)