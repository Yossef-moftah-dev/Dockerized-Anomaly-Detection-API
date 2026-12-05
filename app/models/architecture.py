"""Faithful definition of the original notebook CNN architecture."""

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D


def build_original_model() -> Sequential:
    model = Sequential()
    model.add(Conv2D(16, (7, 7), strides=2, activation="relu", padding="same", input_shape=(300, 300, 1)))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=2))
    model.add(Conv2D(32, (3, 3), strides=1, activation="relu", padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=2))
    model.add(Conv2D(64, (3, 3), strides=1, activation="relu", padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=2))
    model.add(Flatten())
    model.add(Dense(224, activation="relu"))
    model.add(Dropout(0.2))
    model.add(Dense(1, activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model
