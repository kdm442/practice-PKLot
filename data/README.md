# Данные проекта

Для демонстрации и автоматических тестов достаточно файлов репозитория. Полный датасет PKLot и набор из 30 000 фрагментов хранятся отдельно. В проект включены примеры, списки выборок и результаты проверок.

## Как повторить подготовку

1. Скачайте [PKLot v2 (640) на Roboflow](https://universe.roboflow.com/brad-dwyer/pklot-1tros/dataset/2) в формате COCO.
2. Поместите папки `train`, `valid` и `test` в `data/pklot/`. Проверьте, что в каждой папке есть снимки и файл `_annotations.coco.json`.
3. Установите зависимости по [инструкции запуска](../README.md#запуск-приложения). В активированном окружении из папки с `app.py` выполните `python src/prepare_data.py`. Скрипт создаст `data/prepared/`. Если эта папка уже существует, для отдельного запуска укажите `--output data/prepared_v2`.

## Состав данных

- В `pklot/` находятся 12 416 снимков размером 640 × 640 пикселей. Roboflow скорректировал ориентацию и размер кадров и преобразовал разметку в прямоугольные рамки. В каждой из папок `train`, `valid` и `test` есть JPEG и `_annotations.coco.json`.
- В `prepared/` лежат 30 000 фрагментов RGB размером 128 × 128 пикселей. Скрипт `src/prepare_data.py` распределил кадры по датам и вырезал места по разметке. Для обучения выделено 20 000 фрагментов, для валидации и теста по 5 000.
- В `splits/` находятся списки `train.csv`, `valid.csv` и `test.csv`. Они задают выборки проекта независимо от исходных папок Roboflow.

Все пути в CSV отсчитываются от корня проекта. [Описание разбиения и ограничений](../docs/data_split.md).

## Источник и лицензия

База [PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) предоставлена Федеральным университетом Параны. В проекте использован [экспорт Roboflow v2](https://universe.roboflow.com/brad-dwyer/pklot-1tros/dataset/2). Для изображений и подготовленных фрагментов действует лицензия [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

P. R. L. de Almeida, L. S. Oliveira, A. S. Britto Jr., E. J. Silva Jr., A. L. Koerich. [PKLot – A robust dataset for parking lot classification](https://doi.org/10.1016/j.eswa.2015.02.009). Expert Systems with Applications, 42(11), 4937–4949, 2015.
