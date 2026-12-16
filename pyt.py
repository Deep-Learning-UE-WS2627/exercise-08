import bz2
#from zipfile import Path
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


test_file = "Data/test.ft.txt.bz2"
train_file = "Data/train.ft.txt.bz2"

def get_labels_and_texts(file, n=12000):
    if not Path(file).exists():
        raise FileNotFoundError(f"Datei nicht da: {file}")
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

def test_output(train_path, test_path, n_train=12000, n_test=3000, max_features=1000):
    train_labels, train_texts = get_labels_and_texts(train_path, n=n_train)
    test_labels, test_texts = get_labels_and_texts(test_path, n=n_test)

    vectorizer = CountVectorizer(max_features=max_features)
    train_vectors = vectorizer.fit_transform(train_texts)
    test_vectors = vectorizer.transform(test_texts)

    return train_vectors, train_labels, test_vectors, test_labels, vectorizer

X_train, y_train, X_test, y_test, vec = test_output(
    train_path=train_file,
    test_path=test_file,
    n_train=12000,
    n_test=3000,
    max_features=1000
)

print("X_train :", X_train.shape)
print("X_test :", X_test.shape)



X_train_dense = X_train.toarray()
X_test_dense = X_test.toarray()

def train_and_evaluate(name, l2_rate=0.0, dropout_rate=0.0, epochs=12):
    model = models.Sequential()
    model.add(layers.Dense(64, activation='relu', input_shape=(X_train_dense.shape[1],),
                           kernel_regularizer=regularizers.l2(l2_rate)))
    if dropout_rate > 0.0:
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(l2_rate)))
    if dropout_rate > 0.0:
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(4, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    history = model.fit(X_train_dense, y_train, epochs=epochs, batch_size=32,
                        validation_split=0.2, verbose=1)
    
    train_accuracy = history.history['accuracy'][-1]
    test_loss, test_accuracy = model.evaluate(X_test_dense, y_test)
    print(f"[{name}] Train accuracy: {train_accuracy:.4f} | Test accuracy: {test_accuracy:.4f}")

    return history, train_accuracy, test_accuracy

hist_base, train_base, test_base = train_and_evaluate("Basis_NN")
hist_l2, train_l2, test_l2 = train_and_evaluate("L2_Regularisierung", l2_rate=0.01)
hist_drop, train_drop, test_drop = train_and_evaluate("Dropout_NN", dropout_rate=0.5)
print(f"Base NN:           Train = {train_base:.4f} | Test = {test_base:.4f}")
print(f"L2-Regul: Train = {train_l2:.4f} | Test = {test_l2:.4f}")
print(f"Dp (0.5):      Train = {train_drop:.4f} | Test = {test_drop:.4f}")