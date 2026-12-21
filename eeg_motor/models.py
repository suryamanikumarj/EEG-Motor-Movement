"""RNN, LSTM and Bi-LSTM classifiers, as in our project notebooks.

Raw input:  (timesteps=320, channels)   the recurrent layers read the window in time
DE input:   (1, 5 bands x channels)     one step per window, as we used it

`size` scales every layer (1.0 = the notebook models, tests use 0.1).
"""
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (LSTM, BatchNormalization, Bidirectional, Dense,
                                     Dropout, Input, SimpleRNN)

MODELS = ("rnn", "lstm", "bilstm", "lstm_small", "bilstm_small")


def _n(units, size):
    return max(4, int(round(units * size)))


def build_model(name, input_shape, n_classes, size=1.0, recurrent_dropout=0.2):
    """Compiled Keras model. name: one of MODELS."""
    n = lambda u: _n(u, size)  # noqa: E731
    rd = recurrent_dropout
    layers = [Input(shape=input_shape)]

    if name == "rnn":
        layers += [SimpleRNN(n(128), return_sequences=True, recurrent_dropout=rd), Dropout(0.3),
                   SimpleRNN(n(128), return_sequences=True, recurrent_dropout=rd), Dropout(0.3),
                   SimpleRNN(n(64), recurrent_dropout=rd), Dropout(0.3),
                   Dense(n(256), activation="relu"), Dropout(0.5),
                   Dense(n(128), activation="relu"), Dropout(0.5),
                   Dense(n(64), activation="relu")]
    elif name == "lstm":
        layers += [LSTM(n(128), return_sequences=True, recurrent_dropout=rd), Dropout(0.3),
                   LSTM(n(128), return_sequences=True, recurrent_dropout=rd), Dropout(0.3),
                   LSTM(n(128), return_sequences=True, recurrent_dropout=rd), Dropout(0.3),
                   LSTM(n(256), recurrent_dropout=rd), Dropout(0.3),
                   Dense(n(512), activation="relu"), Dropout(0.5),
                   Dense(n(256), activation="relu"), Dropout(0.5),
                   Dense(n(64), activation="relu")]
    elif name == "bilstm":
        layers += [Bidirectional(LSTM(n(128), return_sequences=True)), Dropout(0.3),
                   Bidirectional(LSTM(n(128), return_sequences=True)), Dropout(0.3),
                   Bidirectional(LSTM(n(128), return_sequences=True)), Dropout(0.3),
                   Bidirectional(LSTM(n(256))), Dropout(0.3),
                   Dense(n(512), activation="relu"), Dropout(0.5),
                   Dense(n(256), activation="relu"), Dropout(0.5),
                   Dense(n(128), activation="relu")]
    elif name == "lstm_small":
        # the smaller LSTM we used on the Emotiv recordings
        layers += [LSTM(n(128), return_sequences=True, dropout=0.3, recurrent_dropout=rd),
                   BatchNormalization(),
                   LSTM(n(64), dropout=0.3, recurrent_dropout=rd),
                   Dense(n(128), activation="relu"), Dropout(0.5)]
    elif name == "bilstm_small":
        # the same with bidirectional layers: our best model on the Emotiv recordings
        layers += [Bidirectional(LSTM(n(128), return_sequences=True, dropout=0.3,
                                      recurrent_dropout=rd)),
                   BatchNormalization(),
                   Bidirectional(LSTM(n(64), dropout=0.3, recurrent_dropout=rd)),
                   Dense(n(128), activation="relu"), Dropout(0.5)]
    else:
        raise ValueError(f"unknown model '{name}', choose from {MODELS}")

    model = Sequential(layers + [Dense(n_classes, activation="softmax")], name=name)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model
