import tensorflow as tf
import json
from datapro import get_sets
from vect import vectorizer
from embedding import build_model

train_set, val_set, _ = get_sets()

# load vocab (must exist already)
with open("vocab.json") as f:
    vocab = json.load(f)

vectorizer.set_vocabulary(vocab)

def vectorize(text, y):
    return vectorizer(text), y


model = build_model()

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
train_ds = train_set.map(vectorize) 
val_ds = val_set.map(vectorize)
model.fit(train_ds, validation_data=val_ds, epochs=5)

model.save("model.keras")