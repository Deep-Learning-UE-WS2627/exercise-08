# Exercise 8: Embeddings

## Preprocessing (Step 3)

The reviews are read directly from the compressed Amazon review files. A regular
expression tokenizes the lowercased texts. The 9,998 most frequent training words
are assigned integer IDs starting at 2; 0 is reserved for padding and 1 for
unknown words. Each sequence is truncated or right-padded to 100 tokens and
converted to a `torch.long` tensor. The test data uses the training vocabulary.

## Embeddings (Step 4)

The model learns 32-dimensional word embeddings with `nn.Embedding` and
`padding_idx=0`. The embedding output is flattened, followed by a hidden layer
with 100 units, ReLU, dropout (0.3), and a single output logit. We use
`BCEWithLogitsLoss` and Adam (learning rate 0.001). Both experiments use 10 epochs,
batch size 128 and random seed 42.

## Experiment: increasing the training set

The first 5,000 and the first 50,000 training reviews were used in separate
runs with a freshly initialized model and training vocabulary for each run.
Both runs use the same first 5,000 reviews from the separate test file.

| Training reviews | Final train accuracy | Test accuracy | Test loss |
|---:|---:|---:|---:|
| 5,000 | 100.00% | 62.40% | 1.3990 |
| 50,000 | 99.95% | 83.82% | 0.7628 |

Increasing the training set improves test accuracy by 21.42 percentage points
and reduces test loss. Both models still overfit, although the gap between
training and test accuracy becomes smaller with more data. These are results
for the selected subsets and one seed, not for the entire Amazon dataset.
The embeddings are learned from scratch rather than pre-trained.

## Reproduction

Copy `train.ft.txt.bz2` and `test.ft.txt.bz2` from exercise 7 into the `data`
directory. The original compressed files do not need to be unpacked.

```bash
python -m pip install -r requirements.txt
python exercise.py
```

The default command runs both training sizes. Optional arguments include
`--train-sizes 5000 50000`, `--test-size 5000`, `--epochs 10`, and `--threads 2`.
The recorded training output was obtained using the same functions on the
original data streamed directly from the exercise 7 ZIP archive. Results may
vary slightly across PyTorch versions and hardware.
