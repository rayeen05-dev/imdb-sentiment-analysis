import tensorflow as tf

max_tokens = 20000
seq_len = 200

vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=max_tokens,
    output_mode="int",
    output_sequence_length=seq_len
)