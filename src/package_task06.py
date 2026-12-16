"""Собрать итоговый комплект практики с моделями, отчётом и примерами."""
import argparse
import hashlib
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "README.md", "requirements.txt", "app.py", ".gitignore", "Шаблон.txt",
    "data/README.md", "data/splits/train.csv", "data/splits/valid.csv", "data/splits/test.csv",
    "examples/parking/parking.jpg", "examples/parking/free.jpg",
    "examples/parking/occupied.jpg", "examples/parking/spaces.json",
    "output/pdf/parking_report.pdf", "output/presentation/parking_defense.pptx",
    "reports/final/frames.csv", "reports/final/frames.json",
    "reports/experiments/test_occupancy.json", "reports/baseline/model.joblib",
    "reports/experiments/cnn.pt", "reports/experiments/spaces.pt", "reports/experiments/vehicles.pth",
)
PATTERNS = (
    "src/*.py", "tests/*.py", "docs/*.md", "docs/*.docx", "notebooks/*.ipynb",
    "reports/**/*", "data/splits/*.csv", "examples/parking/example_*.jpg",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("exports/Задание_06_PKLot.zip"))
    parser.add_argument("--force", action="store_true", help="Заменить существующий архив")
    args = parser.parse_args()
    out = ROOT / args.output
    if out.exists() and not args.force:
        parser.error(f"Архив уже существует. Выберите другой путь или укажите --force для {out}")
    missing = [name for name in REQUIRED if not (ROOT / name).is_file()]
    if missing:
        parser.error("В комплекте отсутствуют " + ", ".join(missing))

    files = set(REQUIRED)
    for pattern in PATTERNS:
        for path in ROOT.glob(pattern):
            rel = path.relative_to(ROOT)
            if any(part.startswith(".") or part == "__pycache__" or "FAILED" in part for part in rel.parts):
                continue
            if path.is_file() and path != out:
                files.add(rel.as_posix())

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        temp = Path(work) / "practice.zip"
        checksums = []
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in sorted(files):
                content = (ROOT / name).read_bytes()
                archive.writestr("practice/" + name, content)
                checksums.append(f"{hashlib.sha256(content).hexdigest()}  {name}\n")
            archive.writestr("practice/CHECKSUMS.sha256", "".join(checksums))
        with zipfile.ZipFile(temp) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"Ошибка проверки файла {bad} в архиве")
        if args.force:
            temp.replace(out)
        else:
            # Не заменять файл, даже если он появился во время сборки.
            out.hardlink_to(temp)
    print(f"Готово: {out} ({out.stat().st_size:,} байт, {len(files)} файлов и контрольные суммы)")


if __name__ == "__main__":
    main()
