"""Подготовка PKLot: разделение по дням и вырезки парковочных мест.

Запуск из practice: .venv/bin/python src/prepare_data.py
Вход: data/pklot. Результат: data/prepared.

"""
import argparse
import collections
import csv
import json
import math
import random
import re
from pathlib import Path

from PIL import Image

SPLITS = ("train", "valid", "test")
LABELS = {"space-empty": 0, "space-occupied": 1}
LIMITS = {"train": 20000, "valid": 5000, "test": 5000}


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--output", type=Path, default=Path("data/prepared"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-only", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.output if args.output.is_absolute() else root / args.output
    # Защита от смешивания результатов разных запусков
    if out.exists():
        raise FileExistsError(f"Output exists; use a new directory: {out}")
    # Читаем COCO и сохраняем связь «кадр -> дата -> количество мест»
    frames, datasets = [], {}
    for source_split in SPLITS:
        p = root / f"data/pklot/{source_split}/_annotations.coco.json"
        data = json.loads(p.read_text())
        datasets[source_split] = data
        cats = {c["id"]: c["name"] for c in data["categories"]}
        ims = {im["id"]: im for im in data["images"]}
        if len(ims) != len(data["images"]):
            raise ValueError(f"Duplicate image IDs in {source_split}")
        counts = collections.defaultdict(collections.Counter)
        for ann in data["annotations"]:
            if ann["image_id"] not in ims:
                raise ValueError("Annotation without source image")
            counts[ann["image_id"]][cats[ann["category_id"]]] += 1
        for im in data["images"]:
            match = re.match(r"^(\d{4}-\d{2}-\d{2})", im["file_name"])
            if match is None:
                raise ValueError(f"Unknown capture date: {im['file_name']}")
            rel = f"data/pklot/{source_split}/{im['file_name']}"
            if not (root / rel).is_file():
                raise FileNotFoundError(rel)
            frames.append(dict(source_split=source_split, image_id=im["id"],
                               file_name=im["file_name"], date=match[1],
                               image_path=rel, empty=counts[im["id"]]["space-empty"],
                               occupied=counts[im["id"]]["space-occupied"]))
    # Делим целые дни, а не отдельные кадры или места
    dates = sorted({f["date"] for f in frames})
    random.Random(args.seed).shuffle(dates)
    nv = max(1, round(len(dates)*0.15))
    nt = max(1, round(len(dates)*0.15))
    if nv+nt >= len(dates):
        raise ValueError("Not enough dates for three nonempty splits")
    ds = {"valid": dates[:nv], "test": dates[nv:nv+nt], "train": dates[nv+nt:]}
    lookup = {d: s for s, days in ds.items() for d in days}
    for f in frames:
        f["split"] = lookup[f["date"]]
    frame_lookup = {(f["source_split"],f["image_id"]): f for f in frames}
    # Все места одного кадра наследуют выборку своего дня
    candidates = collections.defaultdict(list)
    for source_split in SPLITS:
        data = datasets[source_split]
        cats = {c["id"]: c["name"] for c in data["categories"]}
        for i, ann in enumerate(data["annotations"]):
            name = cats[ann["category_id"]]
            if name not in LABELS:
                continue
            f = frame_lookup[(source_split,ann["image_id"])]
            candidates[f["split"]].append(dict(
                source_split=source_split, image_id=ann["image_id"],
                annotation_index=i, date=f["date"], image_path=f["image_path"],
                split=f["split"], label=LABELS[name], class_name=name, bbox=ann.get("bbox")))
    out.mkdir(parents=True)
    write_csv(out/"frames_by_day.csv", frames, list(frames[0]))
    config = dict(seed=args.seed, grouping="calendar_date_from_filename",
                  target_day_fractions=dict(train=.7, valid=.15, test=.15),
                  dates={s:sorted(ds[s]) for s in SPLITS})
    (out/"split_by_day_config.json").write_text(json.dumps(config,indent=2))
    if args.split_only:
        print("Split metadata saved to",out)
        return
    # Ограничиваем объём, чтобы дальнейшие эксперименты были доступны на ноутбуке
    selected = []
    for i,s in enumerate(SPLITS):
        selected.extend(random.Random(args.seed+i).sample(
            candidates[s], min(LIMITS[s],len(candidates[s]))))
        for cls in ("free","busy"):
            (out/s/cls).mkdir(parents=True)
    grouped = collections.defaultdict(list)
    for r in selected:
        grouped[r["image_path"]].append(r)
    # Один раз открываем кадр и вырезаем все выбранные на нём места
    manifest, issues = [], []
    for rel, rows in sorted(grouped.items()):
        try:
            with Image.open(root/rel) as im:
                im = im.convert("RGB")
                width,height = im.size
                for r in rows:
                    box = r["bbox"]
                    if (not isinstance(box, list) or len(box) != 4
                            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
                            or box[2] <= 0 or box[3] <= 0):
                        issues.append(dict(source_image=rel,annotation_index=r["annotation_index"],
                                           split=r["split"],reason="invalid_bbox"))
                        continue
                    x,y,w,h = box
                    original = (math.floor(x),math.floor(y),math.ceil(x+w),math.ceil(y+h))
                    left,top,right,bottom = max(0,original[0]),max(0,original[1]),min(width,original[2]),min(height,original[3])
                    if right <= left or bottom <= top:
                        issues.append(dict(source_image=rel,annotation_index=r["annotation_index"],
                                           split=r["split"],reason="bbox_outside_image"))
                        continue
                    dest = out/r["split"]/("busy" if r["label"] else "free")/(
                        f"{r['source_split']}_{r['image_id']}_{r['annotation_index']}.jpg")
                    im.crop((left,top,right,bottom)).resize(
                        (128,128),Image.Resampling.BILINEAR).save(dest,quality=95)
                    try:
                        crop_path = dest.relative_to(root).as_posix()
                    except ValueError:
                        crop_path = str(dest)
                    manifest.append(dict(
                        crop_path=crop_path,split=r["split"],label=r["label"],
                        class_name=r["class_name"],date=r["date"],source_image=rel,
                        source_split=r["source_split"],image_id=r["image_id"],
                        annotation_index=r["annotation_index"],left=left,top=top,
                        right=right,bottom=bottom,
                        bbox_clipped=(left,top,right,bottom)!=original))
        except (OSError,ValueError) as e:
            # При ошибке чтения останавливаемся: неполный набор не выдаём за готовый
            raise RuntimeError(f"Failed source {rel}: {e}") from e
    write_csv(out/"issues.csv",issues,["source_image","annotation_index","split","reason"])
    if not manifest:
        raise ValueError(f"No valid parking space annotations. Check the COCO labels and {out/'issues.csv'}")
    write_csv(out/"manifest.csv",manifest,list(manifest[0]))
    summary = []
    for s in SPLITS:
        c = collections.Counter(r["label"] for r in manifest if r["split"]==s)
        summary.append(dict(split=s,free=c[0],busy=c[1],total=c[0]+c[1]))
    write_csv(out/"summary.csv",summary,["split","free","busy","total"])
    config.update(size=[128,128],labels=LABELS,limits=LIMITS,
                  resize_filter="BILINEAR",format="JPEG",jpeg_quality=95,
                  saved=len(manifest),skipped=len(issues),
                  clipped=sum(r["bbox_clipped"] for r in manifest))
    (out/"preparation_config.json").write_text(json.dumps(config,indent=2))
    print(json.dumps(summary,indent=2))
    print("Saved to",out)


if __name__ == "__main__":
    main()
