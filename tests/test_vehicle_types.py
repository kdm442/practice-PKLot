"""Подсчёт транспорта независимо от числа размеченных мест."""
import unittest

import numpy as np
import torch
from PIL import Image

from src.vehicle_layout import count_vehicles, detect_vehicles


class VehicleTypeTests(unittest.TestCase):
    def test_counts_include_missing_classes_and_ignore_other_objects(self):
        counts = count_vehicles([3, 3, 4, 6, 8, 8, 8, 1])
        self.assertEqual(counts, {3: 2, 4: 1, 6: 1, 8: 3})
        self.assertEqual(count_vehicles([]), {3: 0, 4: 0, 6: 0, 8: 0})

    def test_empty_frame(self):
        def detector(tiles):
            return [dict(boxes=torch.empty((0, 4)), scores=torch.empty(0),
                         labels=torch.empty(0, dtype=torch.long)) for _ in tiles]

        image = Image.new("RGB", (240, 160))
        boxes, labels = detect_vehicles(detector, image, return_labels=True)
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(labels.shape, (0,))
        self.assertTrue(np.issubdtype(labels.dtype, np.integer))
        self.assertEqual(sum(count_vehicles(labels).values()), 0)

    def test_nms_preserves_winning_label_across_views(self):
        image = Image.new("RGB", (100, 100))
        image.putpixel((0, 0), (255, 255, 255))

        def detector(tiles):
            outputs = []
            for tile in tiles:
                # The flipped view calls the same vehicle a truck with higher confidence.
                if tile[0, 0, 0] == 0:
                    outputs.append(dict(boxes=torch.tensor([[70., 10., 90., 40.]]),
                                        scores=torch.tensor([.95]), labels=torch.tensor([8])))
                else:
                    outputs.append(dict(
                        boxes=torch.tensor([[10., 10., 30., 40.], [50., 50., 90., 90.],
                                            [0., 50., 15., 80.], [70., 0., 90., 20.]]),
                        scores=torch.tensor([.6, .8, .99, .1]), labels=torch.tensor([3, 6, 1, 4])))
            return outputs

        boxes, labels = detect_vehicles(detector, image, return_labels=True)
        np.testing.assert_array_equal(boxes, [[10, 10, 30, 40], [50, 50, 90, 90]])
        np.testing.assert_array_equal(labels, [8, 6])
        self.assertEqual(count_vehicles(labels), {3: 0, 4: 0, 6: 1, 8: 1})
        np.testing.assert_array_equal(detect_vehicles(detector, image), boxes)


if __name__ == "__main__":
    unittest.main()
