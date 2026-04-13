import tensorflow as tf

def get_sets() : 
    train_set = tf.keras.utils.text_dataset_from_directory(
        "../data/aclImdb/train",
        labels="inferred",
        label_mode="int",
        class_names=["neg", "pos"],
        batch_size=32,
        shuffle=True,
        seed=42,
        validation_split=0.2,
        subset="training"
    )

    val_set = tf.keras.utils.text_dataset_from_directory(
        "../data/aclImdb/train",
        labels="inferred",
        label_mode="int",
        class_names=["neg", "pos"],
        batch_size=32,
        shuffle=True,
        seed=42,
        validation_split=0.2,
        subset="validation"
    )
    test_set = tf.keras.utils.text_dataset_from_directory(
        "../data/aclImdb/test",
        labels="inferred",
        label_mode="int",
        class_names=["neg", "pos"],
        batch_size=32,
        shuffle=False
    )
    """for x,y in test_set.take(1) : 
        print(x.shape)
        print(y.shape)
        print(x[0].numpy()[:200])
        print(y[0].numpy()) """

    #right now the dataset is just rawtext and labled 0 if bad review and 1 if good review 
    train_set = (train_set.prefetch(tf.data.AUTOTUNE))
    test_set = (test_set.prefetch(tf.data.AUTOTUNE))
    val_set = (val_set.prefetch(tf.data.AUTOTUNE))

    return train_set,test_set,val_set