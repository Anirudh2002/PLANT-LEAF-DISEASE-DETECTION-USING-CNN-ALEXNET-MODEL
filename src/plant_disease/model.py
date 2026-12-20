"""The custom CNN from the training notebook, built in one function."""

from . import config

# (filters per convolution) for each of the five convolutional blocks
CONV_BLOCKS = (32, 64, 128, 256, 512)


def build_model(num_classes=config.NUM_CLASSES, learning_rate=config.LEARNING_RATE):
    """Build and compile the 5 block CNN (about 7.8M parameters).

    Each block has two 3x3 convolutions (the first padded) and a 2x2 max pool,
    followed by dropout 0.25, a 1,500 unit dense layer, dropout 0.4 and a
    softmax over the classes.
    """
    import tensorflow as tf

    layers = tf.keras.layers
    model = tf.keras.models.Sequential([layers.Input(shape=config.INPUT_SHAPE)])
    for filters in CONV_BLOCKS:
        model.add(layers.Conv2D(filters, 3, padding="same", activation="relu"))
        model.add(layers.Conv2D(filters, 3, activation="relu"))
        model.add(layers.MaxPool2D(pool_size=2, strides=2))
    model.add(layers.Dropout(0.25))
    model.add(layers.Flatten())
    model.add(layers.Dense(1500, activation="relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_trained_model(path=config.MODEL_PATH):
    """Load the model saved by train.py or the training notebook."""
    import tensorflow as tf

    return tf.keras.models.load_model(path)
