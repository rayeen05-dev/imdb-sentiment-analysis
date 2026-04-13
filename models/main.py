import tensorflow as tf
import json
from vect import vectorizer

model = tf.keras.models.load_model("model.keras")

with open("vocab.json") as f:
    vocab = json.load(f)

vectorizer.set_vocabulary(vocab)

def predict(text):
    tokens = vectorizer([text])
    prob = model.predict(tokens, verbose=0)[0][0]

    label = "positive" if prob >= 0.5 else "negative"
    confidence = prob if prob >= 0.5 else 1 - prob

    return label, float(confidence)

#debuggin because of getting always negative 
def debug(text) : 
    tokens = vectorizer([text])
    prob = model.predict(tokens, verbose=0)[0][0]
    print("RAW PROB:", prob)
    return prob

if __name__ == "__main__":
    while True:
        text = input("Enter review: ")
        if text == "exit":
            break

        label, conf = predict(text)
        print(label, conf)
    """debug("the movie is good")
    debug("the movie is bad")"""
#model have low probs even on good review due to its weakness