"""Создать комплект задания 02 из единой структуры без датасета и окружения."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("exports/Задание_02_PKLot.zip"))
    parser.add_argument("--force", action="store_true", help="Заменить существующий архив")
    args = parser.parse_args()
    out = args.output if args.output.is_absolute() else root / args.output
    if out.exists() and not args.force:
        raise FileExistsError(f"Архив уже существует: {out}. Укажите новый путь или --force.")
    # Код и тесты следующих этапов требуют моделей, которых в комплекте 02 нет.
    required = ("README.md", "requirements.txt", ".gitignore", "data/README.md",
                "notebooks/02_data.ipynb", "src/prepare_data.py", "src/run_task02.py",
                "src/package_task02.py", "docs/data_split.md", "docs/task02_report.md",
                "docs/integration.md", "tests/test_prepare_data.py", "tests/test_integration.py",
                "reports/data_audit/audit.json", "reports/data_audit/manifest.csv",
                "data/splits/train.csv", "data/splits/valid.csv", "data/splits/test.csv")
    paths = [root / rel for rel in required]
    for pattern in ("reports/data_audit/*.csv", "reports/data_audit/*.json",
                    "reports/data_audit/README*.txt", "reports/figures/figure_*.png"):
        paths.extend(root.glob(pattern))
    for rel in required:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"В комплекте задания 02 отсутствует {rel}.")
    audit = json.loads((root / "reports/data_audit/audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        raise ValueError("Последний аудит не завершился успешно.")
    nb = json.loads((root / "notebooks/02_data.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            if cell.get("execution_count") is None or any(
                x.get("output_type") == "error" for x in cell.get("outputs", [])
            ):
                raise ValueError("Ноутбук не выполнен полностью или содержит ошибку.")
    paths = sorted(set(paths))
    # Сначала читаем и проверяем всё, затем атомарно заменяем готовый архив.
    payloads = [(p.relative_to(root).as_posix(), p.read_bytes()) for p in paths]
    checksums = "".join(f"{hashlib.sha256(content).hexdigest()}  {rel}\n"
                        for rel, content in payloads)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(out.suffix + ".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for rel, content in payloads:
            archive.writestr("practice/" + rel, content)
        archive.writestr("practice/CHECKSUMS.sha256", checksums)
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise ValueError("Ошибка проверки ZIP")
    temp.replace(out)
    print(f"Готово: {out} ({out.stat().st_size:,} байт, {len(payloads)} файлов)")


if __name__ == "__main__":
    main()
