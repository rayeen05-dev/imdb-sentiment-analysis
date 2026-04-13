import json
import tensorflow as tf
from datapro import get_sets
from vect import vectorizer

def build_vocab():
    train_set, _, _ = get_sets()

    train_text = train_set.map(lambda x, y: x)
    vectorizer.adapt(train_text)

    vocab = vectorizer.get_vocabulary()

    with open("vocab.json", "w") as f:
        json.dump(vocab, f)

    print("vocab generated")


if __name__ == "__main__":
    build_vocab()