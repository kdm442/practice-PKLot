"""Проверки объединения предсказаний на разных масштабах фотографии."""
import unittest

import torch
from PIL import Image, ImageDraw

from src.painted_rows import marked_spaces
from src.space_detector import merge_spaces


class LayoutTests(unittest.TestCase):
    def merge(self, boxes, views, occupied=None):
        return merge_spaces(
            torch.tensor(boxes, dtype=torch.float32),
            torch.full((len(boxes),), .5),
            torch.tensor(occupied if occupied is not None else [.5] * len(boxes)),
            torch.tensor(views), (640, 640),
        )

    def test_multiple_peaks_in_one_view_do_not_count_as_multiple_views(self):
        box = [0, 0, 50, 80]
        self.assertEqual(self.merge([box] * 4, [0, 0, 0, 1]), ([], []))

    def test_tiny_boxes_need_support_at_the_coarsest_scale(self):
        tiny = [10, 10, 30, 50]
        self.assertEqual(self.merge([tiny] * 3, [3, 5, 7]), ([], []))
        boxes, _ = self.merge([tiny] * 3, [0, 3, 5])
        self.assertEqual(boxes, [tiny])

    def test_consistent_boxes_are_averaged_and_probabilities_stay_aligned(self):
        right = [60, 0, 110, 80]
        left = [[offset, 0, offset + 50, 80] for offset in range(3)]
        boxes, scores = self.merge([right] * 3 + left, [2, 4, 6] * 2, [.8] * 3 + [.1, .2, .3])
        self.assertEqual(boxes, [[1, 0, 51, 80], right])
        self.assertAlmostEqual(scores[0], .2, places=6)
        self.assertAlmostEqual(scores[1], .8, places=6)

    def test_empty_frame(self):
        self.assertEqual(self.merge([], []), ([], []))

    def test_isolated_strip_does_not_override_detection_on_the_whole_frame(self):
        image = Image.new("RGB", (280, 640), "gray")
        draw = ImageDraw.Draw(image)
        for x in range(10, 260, 30):
            draw.line((x, 16, x, 80), "white", 2)
        self.assertFalse(marked_spaces(image))
        row = image.crop((0, 0, 280, 100))
        self.assertEqual(len(marked_spaces(row)), 8)
        self.assertEqual(len(marked_spaces(row.transpose(Image.Transpose.ROTATE_90))), 8)
