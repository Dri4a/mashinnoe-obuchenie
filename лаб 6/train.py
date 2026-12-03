import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["KERAS_HOME"] = str(ROOT / "data")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import keras
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "cifar10_cnn.keras"
CLASS_NAMES = ("самолёт", "автомобиль", "птица", "кошка", "олень",
               "собака", "лягушка", "лошадь", "корабль", "грузовик")
CLASS_IDS = ("airplane", "automobile", "bird", "cat", "deer",
             "dog", "frog", "horse", "ship", "truck")


def build_model():
    model = keras.Sequential([
        keras.layers.Input(shape=(32, 32, 3)),
        keras.layers.Rescaling(1.0 / 255),
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(2),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(10, activation="softmax"),
    ], name="cifar10_cnn")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def save_results(history, labels, predictions, images):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history["loss"]) + 1)
    for ax, metric in zip(axes, ("accuracy", "loss")):
        ax.plot(epochs, history[metric], label="train")
        ax.plot(epochs, history["val_" + metric], label="validation")
        ax.set(xlabel="Epoch", ylabel=metric)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "learning_curves.png")
    plt.close(fig)

    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (labels, predictions), 1)
    (ARTIFACTS / "confusion_matrix.json").write_text(
        json.dumps(matrix.tolist()), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9, 8))
    chart = ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASS_IDS,
           yticklabels=CLASS_IDS, xlabel="Predicted", ylabel="True")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for row in range(10):
        for col in range(10):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                    color="white" if matrix[row, col] > matrix.max() / 2 else "black")
    fig.colorbar(chart, ax=ax)
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "confusion_matrix.png")
    plt.close(fig)

    examples = ARTIFACTS / "examples"
    examples.mkdir(exist_ok=True)
    for label, name in enumerate(CLASS_IDS):
        index = int(np.flatnonzero(labels == label)[0])
        Image.fromarray(images[index]).save(examples / f"{label}_{name}.png")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Нужно положительное целое число.")
    return number


def main():
    parser = argparse.ArgumentParser(description="Лабораторная №6: загрузка CIFAR-10, обучение CNN и сохранение модели.")
    parser.add_argument("--epochs", type=positive, default=15)
    parser.add_argument("--batch-size", type=positive, default=128)
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    keras.utils.set_random_seed(42)

    (images, labels), (test_images, test_labels) = keras.datasets.cifar10.load_data()
    labels, test_labels = labels.ravel(), test_labels.ravel()
    order = np.random.default_rng(42).permutation(len(labels))
    val_ids, train_ids = order[:5000], order[5000:]
    model = build_model()
    model.summary()
    with (ARTIFACTS / "model_summary.txt").open("w", encoding="utf-8") as file:
        model.summary(print_fn=lambda text: file.write(text + "\n"))
    started = time.perf_counter()
    history = model.fit(
        images[train_ids], labels[train_ids],
        validation_data=(images[val_ids], labels[val_ids]),
        epochs=args.epochs, batch_size=args.batch_size, verbose=2,
        callbacks=[
            keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=3),
        ],
    )
    seconds = time.perf_counter() - started
    model = keras.models.load_model(MODEL_PATH)
    loss, accuracy = model.evaluate(test_images, test_labels, batch_size=128, verbose=0)
    predictions = model.predict(test_images, batch_size=128, verbose=0).argmax(axis=1)
    metrics = {
        "dataset": "CIFAR-10", "dataset_choice": "chosen by student; variant mapping unavailable",
        "train_size": len(train_ids), "validation_size": len(val_ids), "test_size": len(test_labels),
        "seed": 42, "batch_size": args.batch_size, "epochs_requested": args.epochs,
        "epochs_completed": len(history.history["loss"]),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "test_loss": float(loss), "test_accuracy": float(accuracy),
        "test_correct": int((predictions == test_labels).sum()),
        "training_seconds": round(seconds, 2), "parameters": model.count_params(),
        "keras": keras.__version__, "classes": list(CLASS_NAMES),
    }
    for filename, content in (("metrics.json", metrics), ("history.json", history.history)):
        (ARTIFACTS / filename).write_text(
            json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
    save_results(history.history, test_labels, predictions, test_images)
    print(f"Test accuracy: {accuracy:.4%} ({metrics['test_correct']}/{len(test_labels)})")
    print(f"Model saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
