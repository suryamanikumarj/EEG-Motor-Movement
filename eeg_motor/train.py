"""Train one model and score it on the held-out test windows."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

from .models import build_model


def fit_and_score(name, data, n_classes, epochs=30, batch_size=32, size=1.0,
                  patience=8, verbose=0, seed=42, callbacks=()):
    """data: dict with X_train, y_train, X_val, y_val, X_test, y_test.

    Returns a dict with test accuracy, balanced accuracy, confusion matrix
    and the training history.
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping

    tf.keras.utils.set_random_seed(seed)
    model = build_model(name, data["X_train"].shape[1:], n_classes, size=size)
    stop = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    hist = model.fit(data["X_train"], data["y_train"],
                     validation_data=(data["X_val"], data["y_val"]),
                     epochs=epochs, batch_size=batch_size, callbacks=[stop, *callbacks],
                     verbose=verbose)
    pred = np.argmax(model.predict(data["X_test"], verbose=0), axis=1)
    y = data["y_test"]
    return {
        "model": name,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "confusion": confusion_matrix(y, pred, labels=list(range(n_classes))).tolist(),
        "epochs_run": len(hist.history["loss"]),
        "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
    }
