import re
from collections import Counter

import numpy as np
import torch
from torch import nn

train_texts = ['Well done!', 'Good work', 'Awesome', 'Great effort', 'nice work', 'Excellent!', 'The very best movie', 'Weak', 'Poor effort!', 'not good', 'great failure', 'poor work', 'Could have done better.']
train_y = np.array([1,1,1,1,1,1,1,0,0,0,0,0,0])

def tokenize(text):
    return re.findall(r"[\w']+", text.lower())


tokenized_texts = [tokenize(text) for text in train_texts]
word_counts = Counter(word for words in tokenized_texts for word in words)
word_index = {word: idx for idx, (word, _) in enumerate(word_counts.most_common(), start=1)}
vocab_size = len(word_index) + 1
train_texts = [[word_index[word] for word in words] for words in tokenized_texts]

MAX_LENGTH = max(len(train_ex) for train_ex in train_texts)

train_texts = torch.tensor(
    [seq + [0] * (MAX_LENGTH - len(seq)) for seq in train_texts],
    dtype=torch.long,
)
train_y = torch.tensor(train_y, dtype=torch.float32)

model = nn.Sequential(
    nn.Embedding(vocab_size, 200, padding_idx=0),
    nn.Flatten(),
    nn.Linear(MAX_LENGTH * 200, 10),
    nn.Sigmoid(),
    nn.Dropout(0.5),
    nn.Linear(10, 1),
    nn.Sigmoid(),
)

print(model)
print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))