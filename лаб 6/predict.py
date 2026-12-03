import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["KERAS_HOME"] = str(ROOT / "data")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import keras
import numpy as np
from PIL import Image, ImageOps

MODEL_PATH = ROOT / "artifacts" / "cifar10_cnn.keras"
CLASS_NAMES = ("самолёт", "автомобиль", "птица", "кошка", "олень",
               "собака", "лягушка", "лошадь", "корабль", "грузовик")


def prepare_image(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image).convert("RGB")
        image = image.resize((32, 32), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype="uint8")[None, ...]


def load_classifier(path):
    if not path.is_file():
        raise ValueError(f"Модель не найдена: {path}. Сначала запустите train.py.")
    model = keras.models.load_model(path, compile=False, safe_mode=True)
    if model.input_shape != (None, 32, 32, 3) or model.output_shape != (None, 10):
        raise ValueError("Ожидается модель CIFAR-10 с входом 32×32×3 и 10 выходами.")
    return model


def classify(model, path):
    probabilities = np.asarray(model(prepare_image(path), training=False))[0]
    return int(probabilities.argmax()), probabilities


def choose_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        try:
            return filedialog.askopenfilename(
                title="Выберите изображение объекта CIFAR-10",
                filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.webp"), ("Все файлы", "*.*")],
            )
        finally:
            root.destroy()
    except Exception as error:
        raise ValueError("Не удалось открыть окно выбора. Используйте --image путь_к_файлу.") from error


def main():
    parser = argparse.ArgumentParser(description="Проверка CIFAR-10: загрузить готовую модель и изображение или весь тестовый набор.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="Изображение одного объекта из 10 классов")
    source.add_argument("--evaluate", action="store_true", help="Точность на 10 000 тестовых изображениях")
    parser.add_argument("--label", type=int, choices=range(10), help="Правильный номер класса, см. README.md")
    parser.add_argument("--json", type=Path, help="Сохранить результат в JSON")
    args = parser.parse_args()
    if args.evaluate and args.label is not None:
        parser.error("--label применяется только к одному изображению")
    try:
        model = load_classifier(args.model)
        if args.evaluate:
            (_, _), (images, labels) = keras.datasets.cifar10.load_data()
            labels = labels.ravel()
            predictions = model.predict(images, batch_size=128, verbose=0).argmax(axis=1)
            correct = int((predictions == labels).sum())
            result = {"correct": correct, "total": len(labels), "accuracy": correct / len(labels)}
            print(f"Test accuracy: {result['accuracy']:.4%} ({correct}/{len(labels)})")
        else:
            path = args.image
            if path is None:
                selected = choose_file()
                if not selected:
                    print("Выбор отменён.")
                    return 0
                path = Path(selected)
            label, probabilities = classify(model, path)
            result = {"image": str(path), "class_id": label, "class_name": CLASS_NAMES[label],
                      "confidence": float(probabilities[label]), "probabilities": probabilities.tolist()}
            print(f"Предсказанный класс: {label} — {CLASS_NAMES[label]}")
            print("Три наиболее вероятных класса (оценки не гарантируют правильность):")
            for index in probabilities.argsort()[-3:][::-1]:
                print(f"  {index} — {CLASS_NAMES[index]}: {probabilities[index]:.2%}")
            if args.label is not None:
                result.update(label=args.label, correct=label == args.label)
                print("Верно." if label == args.label else f"Ошибка. Правильный класс: {CLASS_NAMES[args.label]}.")
            else:
                print("Без правильной метки точность на этом изображении определить нельзя.")
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
