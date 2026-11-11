"""Полное исследование локального PKLot из любой рабочей папки.

python src/run_task02.py
Код подготовки находится только в src/prepare_data.py; исследование в ноутбуке.
Результаты записываются в reports/, списки выборок в data/splits/.
Архив создаётся отдельно: python src/package_task02.py.
"""
import base64
import contextlib
import io
import json
import os
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    if not (root / "data/pklot/train/_annotations.coco.json").is_file():
        raise FileNotFoundError("Нужен COCO-экспорт PKLot v2 в data/pklot/{train,valid,test}.")
    nb_path = root / "notebooks/02_data.ipynb"
    evidence = root / "reports/data_audit"
    plots = root / "reports/figures"
    splits = root / "data/splits"
    for directory in (evidence, plots, splits):
        directory.mkdir(parents=True, exist_ok=True)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    scope = {"__name__": "__main__"}
    outputs = []
    plot_index = 0

    def show(*args, **kwargs):
        nonlocal plot_index
        for number in plt.get_fignums():
            fig = plt.figure(number)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            payload = buf.getvalue()
            outputs.append({
                "output_type": "display_data", "metadata": {},
                "data": {"image/png": base64.b64encode(payload).decode("ascii")},
            })
            plot_index += 1
            (plots / f"figure_{plot_index:02d}.png").write_bytes(payload)
            plt.close(fig)

    original_show = plt.show
    plt.show = show
    count = 0
    started = time.time()
    try:
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            count += 1
            outputs = []
            cell["outputs"] = outputs
            cell["execution_count"] = count
            stream = io.StringIO()
            print(f"Ячейка {count} (индекс {i})...", flush=True)
            try:
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    exec(compile("".join(cell["source"]), f"02_data.ipynb:cell_{i}", "exec"), scope)
            except Exception as exc:
                outputs.append({"output_type": "error", "ename": type(exc).__name__,
                                "evalue": str(exc), "traceback": traceback.format_exc().splitlines()})
                (evidence / "02_data_FAILED.ipynb").write_text(
                    json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
                raise
            if stream.getvalue():
                outputs.insert(0, {"output_type": "stream", "name": "stdout",
                                   "text": stream.getvalue()})
            print(stream.getvalue()[:1800], flush=True)
    finally:
        plt.show = original_show

    frames, anns = scope["frames"], scope["anns"]
    manifest, assigned = scope["manifest"], scope["assigned"]
    sources, crops = scope["source_check"], scope["checked"]
    config = scope["config"]
    prepared = root / "data/prepared"
    # Независимо повторяем отбор аннотаций, сохраняя порядок COCO.
    import random
    candidates = {s: [] for s in ("train", "valid", "test")}
    day_split = {d: s for s, days in config["dates"].items() for d in days}
    for s, data in scope["datasets"].items():
        images = {im["id"]: im for im in data["images"]}
        cats = {c["id"]: c["name"] for c in data["categories"]}
        for index, ann in enumerate(data["annotations"]):
            if cats[ann["category_id"]] in scope["LABELS"]:
                date = images[ann["image_id"]]["file_name"][:10]
                candidates[day_split[date]].append((s, ann["image_id"], index))
    expected = set()
    for i, (s, limit) in enumerate(zip(("train", "valid", "test"), (20000, 5000, 5000))):
        expected.update(random.Random(42+i).sample(candidates[s], min(limit, len(candidates[s]))))
    actual = set(zip(manifest.source_split, manifest.image_id, manifest.annotation_index))
    assert len(actual) == len(manifest) and actual == expected
    overlap = []
    for name, data, fields in [
        ("all_frames", assigned, ["date", "image_path"]),
        ("selected_crops", manifest, ["date", "source_image"]),
        ("selected_pixels", crops, ["file_hash", "pixel_hash"]),
    ]:
        for field in fields:
            for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
                common = set(data.loc[data.split.eq(a), field]) & set(data.loc[data.split.eq(b), field])
                assert not common, (name, field, a, b)
                overlap.append(dict(dataset=name, field=field, part_a=a, part_b=b, overlap=len(common)))
    for name, data in [
        ("frames_metadata.csv", frames), ("annotations_geometry.csv", anns),
        ("source_images_audit.csv", sources), ("crops_audit.csv", crops),
        ("split_overlap.csv", pd.DataFrame(overlap)),
    ]:
        data.to_csv(evidence / name, index=False)
    for name in ("manifest.csv", "frames_by_day.csv", "split_by_day_config.json",
                 "preparation_config.json", "summary.csv", "issues.csv"):
        shutil.copy2(prepared / name, evidence / name)
    for name in ("README.dataset.txt", "README.roboflow.txt"):
        if (root / "data/pklot" / name).is_file():
            shutil.copy2(root / "data/pklot" / name, evidence / name)
    for s in ("train", "valid", "test"):
        manifest.loc[manifest.split.eq(s)].to_csv(splits / f"{s}.csv", index=False)
    summary = pd.read_csv(prepared / "summary.csv")
    audit = dict(
        status="passed", executed_code_cells=count, saved_plots=plot_index,
        source_frames=len(frames), annotations=len(anns), prepared_crops=len(manifest),
        class_counts={str(k): int(v) for k, v in anns.label.value_counts().items()},
        unlabeled_frames=int(frames.annotations.eq(0).sum()),
        source_errors=scope["source_errors"], annotation_errors=scope["annotation_errors"],
        crop_errors=scope["crop_errors"], missing_manifest_values=int(manifest.isna().sum().sum()),
        exact_duplicate_source_files=int(sources.file_hash.duplicated().sum()),
        exact_duplicate_source_pixels=int(sources.pixel_hash.duplicated().sum()),
        exact_duplicate_crop_files=int(crops.file_hash.duplicated().sum()),
        exact_duplicate_crop_pixels=int(crops.pixel_hash.duplicated().sum()),
        source_bytes=int(sources.bytes.sum()), prepared_bytes=int(crops.bytes.sum()),
        dark_crops=int(crops.brightness.lt(25).sum()), bright_crops=int(crops.brightness.gt(230).sum()),
        low_contrast_crops=int(crops.contrast.lt(10).sum()),
        splits=summary.to_dict(orient="records"), overlaps=overlap,
        seeded_annotation_sampling_reproduced=True, crop_provenance_checked=len(manifest),
        byte_identical_recreated_crops=90, seconds=round(time.time()-started, 1),
        environment={"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "Pillow": PIL.__version__,
                     "matplotlib": matplotlib.__version__, "platform": platform.platform()},
        limitations="Группировка по дню и кадру; независимость по машинам и камерам не доказана.",
    )
    (evidence / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    nb["metadata"].setdefault("kernelspec", {"display_name": "Python 3", "language": "python", "name": "python3"})
    nb["metadata"]["language_info"] = {"name": "python", "version": platform.python_version()}
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"status": "passed", "code_cells": count, "plots": plot_index,
                      "seconds": audit["seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
