import tensorflow as tf 
from tensorflow import keras


def build_model(vocab_size=20000,embed_dim=128,seq_len=200) :
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=embed_dim,
            input_length=seq_len,
            embeddings_regularizer="l2"
        ),
        
        tf.keras.layers.Bidirectional(tf.keras.layers.GRU(64)),
        tf.keras.layers.Dense(64,activation="relu"),
        tf.keras.layers.Dense(32,activation="relu"),
        tf.keras.layers.Dense(1,activation="sigmoid")
    ])
    return model
