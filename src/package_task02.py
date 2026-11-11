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
    paths = [root / p for p in ("README.md", "requirements.txt", ".gitignore")]
    for folder in ("src", "notebooks", "docs", "tests", "reports/data_audit",
                   "reports/figures", "data/splits"):
        paths.extend(p for p in (root / folder).rglob("*")
                     if p.is_file() and not any(x.startswith(".") or x == "__pycache__"
                                               for x in p.relative_to(root / folder).parts))
    required = ("notebooks/02_data.ipynb", "src/prepare_data.py", "docs/data_split.md",
                "reports/data_audit/audit.json", "data/splits/train.csv",
                "data/splits/valid.csv", "data/splits/test.csv")
    for rel in required:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"Отсутствует {rel}; сначала выполните src/run_task02.py.")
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
