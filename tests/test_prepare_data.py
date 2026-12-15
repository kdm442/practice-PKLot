"""Небольшой искусственный COCO: тесты не требуют скачивания PKLot."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src/prepare_data.py"


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for part, source in enumerate(("train", "valid", "test")):
            folder = self.root / "data/pklot" / source
            folder.mkdir(parents=True)
            images, annotations = [], []
            for i in range(4):
                name = f"2020-01-{part*4+i+1:02d}_frame.jpg"
                Image.new("RGB", (32, 24), (part*60, i*40, 100)).save(folder / name)
                images.append(dict(id=i, file_name=name, width=32, height=24))
                for cls in (0, 1):
                    annotations.append(dict(id=i*2+cls, image_id=i, category_id=cls+1,
                                            bbox=[cls*12+.4, 1.2, 12, 20]))
            payload = dict(images=images, annotations=annotations, categories=[
                dict(id=1, name="space-empty"), dict(id=2, name="space-occupied")])
            (folder / "_annotations.coco.json").write_text(json.dumps(payload), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def run_prepare(self, output, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root),
             "--output", output, *args], capture_output=True, text=True)

    def test_crops_labels_and_grouping(self):
        result = self.run_prepare("data/out")
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.root / "data/out/manifest.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 24)
        self.assertEqual({r["split"] for r in rows}, {"train", "valid", "test"})
        for key in ("date", "source_image"):
            memberships = {}
            for row in rows:
                memberships.setdefault(row[key], set()).add(row["split"])
            self.assertTrue(all(len(parts) == 1 for parts in memberships.values()))
        for row in rows:
            self.assertEqual(int(row["label"]), int(row["class_name"] == "space-occupied"))
            with Image.open(self.root / row["crop_path"]) as im:
                self.assertEqual((im.size, im.mode), ((128, 128), "RGB"))
        self.assertEqual(self.run_prepare("data/second").returncode, 0)
        first = json.loads((self.root / "data/out/split_by_day_config.json").read_text())
        second = json.loads((self.root / "data/second/split_by_day_config.json").read_text())
        self.assertEqual(first, second)

    def test_existing_output_is_not_overwritten(self):
        self.assertEqual(self.run_prepare("data/out", "--split-only").returncode, 0)
        path = self.root / "data/out/split_by_day_config.json"
        original = path.read_bytes()
        result = self.run_prepare("data/out")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Output exists", result.stderr)
        self.assertEqual(path.read_bytes(), original)

    def test_split_only_does_not_create_crops(self):
        result = self.run_prepare("data/split", "--split-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.root / "data/split"
        self.assertTrue((output / "frames_by_day.csv").is_file())
        self.assertFalse((output / "manifest.csv").exists())
        self.assertFalse(list(output.rglob("*.jpg")))

    def test_bad_boxes_are_reported_without_losing_valid_crops(self):
        source = self.root / "data/pklot/train/_annotations.coco.json"
        data = json.loads(source.read_text())
        boxes = [None, [1, 2, 3], [0, 0, 0, 8], [40, 0, 2, 2], [-2, 0, 10, 10]]
        for ann, box in zip(data["annotations"], boxes):
            ann["bbox"] = box
        source.write_text(json.dumps(data))
        result = self.run_prepare("data/out")
        self.assertEqual(result.returncode, 0, result.stderr)
        out = self.root / "data/out"
        config = json.loads((out / "preparation_config.json").read_text())
        self.assertEqual((config["saved"], config["skipped"], config["clipped"]), (20, 4, 1))
        with (out / "issues.csv").open(encoding="utf-8-sig") as file:
            reasons = [row["reason"] for row in csv.DictReader(file)]
        self.assertCountEqual(reasons, ["invalid_bbox"] * 3 + ["bbox_outside_image"])

    def test_no_annotations_fails_clearly(self):
        for source in (self.root / "data/pklot").glob("*/_annotations.coco.json"):
            data = json.loads(source.read_text())
            data["annotations"] = []
            source.write_text(json.dumps(data))
        result = self.run_prepare("data/out")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No valid parking space annotations", result.stderr)
        self.assertFalse((self.root / "data/out/manifest.csv").exists())


if __name__ == "__main__":
    unittest.main()
