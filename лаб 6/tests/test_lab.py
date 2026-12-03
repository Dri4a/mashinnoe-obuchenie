import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import train
import predict
import keras
import numpy as np
from PIL import Image


class ImageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_rgb_preserves_channels_and_range(self):
        path = self.folder / "red.png"
        Image.new("RGB", (80, 40), (255, 0, 64)).save(path)
        result = predict.prepare_image(path)
        self.assertEqual(result.shape, (1, 32, 32, 3))
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result[0, 0, 0], [255, 0, 64])

    def test_grayscale_becomes_rgb(self):
        path = self.folder / "gray.png"
        Image.new("L", (32, 32), 120).save(path)
        result = predict.prepare_image(path)
        self.assertTrue(np.all(result == 120))
        self.assertEqual(result.shape, (1, 32, 32, 3))

    def test_transparency_uses_white_background(self):
        path = self.folder / "alpha.png"
        Image.new("RGBA", (32, 32), (255, 0, 0, 0)).save(path)
        self.assertTrue(np.all(predict.prepare_image(path) == 255))

    def test_invalid_image_and_missing_file(self):
        path = self.folder / "invalid.txt"
        path.write_text("not an image", encoding="utf-8")
        for file in (path, self.folder / "missing.png"):
            with self.subTest(file=file), self.assertRaises(OSError):
                predict.prepare_image(file)


class ModelTests(unittest.TestCase):
    def test_architecture_normalization_save_reload(self):
        keras.utils.set_random_seed(42)
        model = train.build_model()
        self.assertEqual(model.count_params(), 122570)
        self.assertEqual(model.input_shape, (None, 32, 32, 3))
        self.assertEqual(sum(isinstance(layer, keras.layers.Conv2D) for layer in model.layers), 3)
        white = np.full((1, 32, 32, 3), 255, dtype="uint8")
        np.testing.assert_allclose(model.layers[0](white), 1, atol=1e-6)
        image = np.random.default_rng(42).integers(0, 256, (2, 32, 32, 3), dtype="uint8")
        before = np.asarray(model(image, training=False))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.keras"
            model.save(path)
            restored = predict.load_classifier(path)
            np.testing.assert_allclose(before, restored(image, training=False), atol=1e-6)
        np.testing.assert_allclose(before.sum(axis=1), 1, atol=1e-6)

    def test_wrong_model_shape_rejected(self):
        model = keras.Sequential([keras.layers.Input((28, 28, 1)), keras.layers.Flatten(),
                                  keras.layers.Dense(10, activation="softmax")])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.keras"
            model.save(path)
            with self.assertRaisesRegex(ValueError, "CIFAR-10"):
                predict.load_classifier(path)

    def test_missing_model(self):
        with self.assertRaisesRegex(ValueError, "Модель не найдена"):
            predict.load_classifier(Path("missing.keras"))

    def test_same_class_names(self):
        self.assertEqual(train.CLASS_NAMES, predict.CLASS_NAMES)
        self.assertEqual(predict.CLASS_NAMES[3], "кошка")
        self.assertEqual(predict.CLASS_NAMES[9], "грузовик")

    def test_file_selection_cancelled(self):
        with patch.object(predict, "choose_file", return_value=""), \
             patch("sys.argv", ["predict.py"]), contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(predict.main(), 0)
        self.assertIn("Выбор отменён.", output.getvalue())

    def test_cli_invalid_image_returns_error(self):
        with patch("sys.argv", ["predict.py", "--image", "missing.png"]), \
             contextlib.redirect_stderr(io.StringIO()) as output:
            self.assertEqual(predict.main(), 1)
        self.assertIn("Ошибка:", output.getvalue())


class SavedModelTests(unittest.TestCase):
    def test_exported_images_match_direct_inputs(self):
        model = predict.load_classifier(predict.MODEL_PATH)
        for label, name in enumerate(train.CLASS_IDS):
            path = train.ARTIFACTS / "examples" / f"{label}_{name}.png"
            with self.subTest(label=label), Image.open(path) as image:
                pixels = np.asarray(image)[None, ...]
                expected = np.asarray(model(pixels, training=False))[0]
                result, probabilities = predict.classify(model, path)
                np.testing.assert_allclose(probabilities, expected, atol=1e-6)
                self.assertEqual(result, int(expected.argmax()))
                self.assertEqual(probabilities.shape, (10,))
                self.assertTrue(np.all(np.isfinite(probabilities)))
                self.assertAlmostEqual(float(probabilities.sum()), 1, places=5)


if __name__ == "__main__":
    unittest.main()
