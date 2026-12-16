"""Проверки загрузки фото и подсчёта мест без полного датасета PKLot."""
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import analyze_parking, read_upload
from src.vehicle_layout import assign_vehicles

ROOT = Path(__file__).resolve().parents[1]


class ParkingTests(unittest.TestCase):
    def test_one_vehicle_cannot_occupy_two_spaces(self):
        boxes = [[0, 0, 40, 60], [20, 0, 60, 60]]
        matches = assign_vehicles(boxes, np.array([[10, 5, 40, 55]]))
        self.assertEqual([label for label, _ in matches], [1, 0])

    def test_degenerate_space_does_not_shift_vehicle_matches(self):
        boxes = [[0, 0, 0, 60], [0, 0, 40, 60]]
        with np.errstate(divide="raise", invalid="raise"):
            matches = assign_vehicles(boxes, np.array([[0, 5, 40, 55]]))
        self.assertEqual([label for label, _ in matches], [0, 1])

    def test_cars_outside_the_parking_area_do_not_create_spaces(self):
        cars = np.array([[x, 5, x + 20, 45] for x in range(50, 250, 35)])
        with patch("app.load_model"), patch("app.vehicle_detector"), \
                patch("app.find_spaces", return_value=([[0, 0, 40, 60]], [.05])), \
                patch("app.detect_vehicles", return_value=(cars, np.full(len(cars), 3))):
            boxes, labels, _, types = analyze_parking(Image.new("RGB", (300, 90)))
        self.assertEqual(boxes, [[0, 0, 40, 60]])
        self.assertEqual(labels, [0])
        self.assertEqual(len(types), len(cars))

    def test_upload_limits(self):
        for size, fmt, error in [((31, 32), "PNG", "32 пикселей"),
                                 ((4001, 4000), "PNG", "16 мегапикселей"),
                                 ((50, 50), "GIF", "JPEG и PNG")]:
            file = io.BytesIO()
            Image.new("1", size).save(file, format=fmt)
            file.size = file.tell()
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, error):
                read_upload(file)
        file.size = 10 * 1024 * 1024 + 1
        with self.assertRaisesRegex(ValueError, "10 МБ"):
            read_upload(file)

    def test_model_error_visible_and_recoverable(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        with patch("src.vehicle_layout.detect_vehicles", side_effect=RuntimeError("test")):
            app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("Проверьте", app.error[0].value)
        app.button[0].click().run()
        self.assertFalse(app.metric)
        self.assertFalse(app.error)

    def test_demo_and_upload(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertTrue(app.button[1].disabled)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        demo = {m.label: int(m.value) for m in app.metric}
        self.assertGreater(demo["Всего мест"], 0)
        self.assertEqual(demo["Всего мест"], demo["Свободно"] + demo["Занято"])
        vehicle_count = sum(demo[name] for name in ("Легковые", "Мотоциклы", "Автобусы", "Грузовики"))
        self.assertGreater(vehicle_count, 0)
        app.radio[0].set_value("Транспорт").run()
        self.assertFalse(app.exception)
        self.assertEqual(demo, {m.label: int(m.value) for m in app.metric})
        app.button[0].click().run()
        self.assertFalse(app.metric)
        # В старых версиях Streamlit AppTest не поддерживает загрузку файлов.
        if hasattr(app, "file_uploader"):
            uploader = app.file_uploader[0]
            uploader.upload("bad.jpg", b"broken", "image/jpeg").run()
            self.assertTrue(app.error)
            self.assertTrue(app.button[1].disabled)
            photo = (ROOT / "examples/parking/parking.jpg").read_bytes()
            app.file_uploader[0].upload("parking.jpg", photo, "image/jpeg").run()
            self.assertFalse(app.error)
            self.assertFalse(app.button[1].disabled)
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(demo, {m.label: int(m.value) for m in app.metric})
            app.file_uploader[0].clear().run()
            self.assertFalse(app.metric)
            self.assertTrue(app.button[1].disabled)


if __name__ == "__main__":
    unittest.main()
