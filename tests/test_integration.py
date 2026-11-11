"""Проверка реальных сохранённых материалов, без повторного чтения JPEG."""
import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class IntegrationTests(unittest.TestCase):
    def test_results_and_splits(self):
        audit_path = ROOT / "reports/data_audit/audit.json"
        if not audit_path.exists():
            self.skipTest("Сначала выполните src/run_task02.py")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit["status"], "passed")
        self.assertEqual(audit["source_frames"], 12416)
        self.assertEqual(audit["annotations"], 711856)
        self.assertEqual(audit["prepared_crops"], 30000)
        self.assertEqual(audit["unlabeled_frames"], 274)
        self.assertTrue(audit["seeded_annotation_sampling_reproduced"])
        self.assertTrue(all(r["overlap"] == 0 for r in audit["overlaps"]))
        with (ROOT / "reports/data_audit/manifest.csv").open(encoding="utf-8-sig") as f:
            manifest = list(csv.DictReader(f))
        memberships = {key: {} for key in ("date", "source_image")}
        all_keys = set()
        for split, count in (("train", 20000), ("valid", 5000), ("test", 5000)):
            with (ROOT / f"data/splits/{split}.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), count)
            self.assertEqual(rows, [r for r in manifest if r["split"] == split])
            for row in rows:
                key = (row["source_split"], row["image_id"], row["annotation_index"])
                self.assertNotIn(key, all_keys)
                all_keys.add(key)
                self.assertTrue(row["crop_path"].startswith("data/prepared/"))
                for field, mapping in memberships.items():
                    mapping.setdefault(row[field], set()).add(split)
        self.assertTrue(all(len(v) == 1 for m in memberships.values() for v in m.values()))
        self.assertEqual(len(all_keys), 30000)

    def test_notebook_and_structure(self):
        notebook = json.loads((ROOT / "notebooks/02_data.ipynb").read_text(encoding="utf-8"))
        code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        self.assertTrue(code)
        for cell in code:
            self.assertIsNotNone(cell["execution_count"])
            self.assertFalse(any(o.get("output_type") == "error" for o in cell["outputs"]))
        for rel in ("src/prepare_data.py", "src/run_task02.py", "src/package_task02.py",
                    "docs/data_split.md", "docs/task02_report.md"):
            self.assertTrue((ROOT / rel).is_file(), rel)
        self.assertFalse((ROOT / "submission_02").exists())
        self.assertFalse(list(ROOT.glob("*.zip")))
        self.assertEqual(len(list((ROOT / "reports/figures").glob("figure_*.png"))), 6)


if __name__ == "__main__":
    unittest.main()
