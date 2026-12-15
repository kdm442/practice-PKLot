"""Проверки загрузки фото и подсчёта мест без полного датасета PKLot."""
import unittest
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from src.vehicle_layout import assign_vehicles, recover_occupied_spaces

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

    def test_repeated_detections_recover_only_one_space(self):
        cars = np.array([[44, 10, 64, 40], [55, 15, 78, 50]])
        boxes, scores = recover_occupied_spaces([[0, 0, 40, 60]], [.05], cars, (95, 90))
        self.assertEqual(len(boxes), 2)
        self.assertEqual(scores, [.05, 1.])

    def test_demo_and_upload(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertTrue(app.button[1].disabled)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual([metric.value for metric in app.metric], ["40", "33", "7"])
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
            self.assertEqual([metric.value for metric in app.metric], ["40", "33", "7"])
            app.file_uploader[0].clear().run()
            self.assertFalse(app.metric)
            self.assertTrue(app.button[1].disabled)


if __name__ == "__main__":
    unittest.main()
