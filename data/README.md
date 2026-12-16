# Данные проекта

В [выпуске v1.0.0](https://github.com/kdm442/practice-PKLot/releases/tag/v1.0.0) доступны [все кадры PKLot v2 в формате COCO](https://github.com/kdm442/practice-PKLot/releases/download/v1.0.0/pklot-v2-coco.zip) и [подготовленные изображения](https://github.com/kdm442/practice-PKLot/releases/download/v1.0.0/pklot-prepared.zip). Распакуйте оба архива в корень проекта рядом с `app.py`. Списки `splits/` уже входят в репозиторий.

- В `pklot/` находятся 12 416 снимков размером 640 × 640 пикселей. Roboflow скорректировал ориентацию и размер кадров и преобразовал разметку в прямоугольные рамки. В каждой из папок `train`, `valid` и `test` есть JPEG и `_annotations.coco.json`.
- В `prepared/` лежат 30 000 фрагментов RGB размером 128 × 128 пикселей. Скрипт `src/prepare_data.py` распределил кадры по датам и вырезал места по разметке. Для обучения выделено 20 000 фрагментов, для валидации и теста по 5 000.
- В `splits/` находятся списки `train.csv`, `valid.csv` и `test.csv`. Они задают выборки проекта независимо от исходных папок Roboflow.

Все пути в CSV отсчитываются от корня проекта. [Описание разбиения и ограничений](../docs/data_split.md).

## Источник и лицензия

База [PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) предоставлена Федеральным университетом Параны. В проекте использован [экспорт Roboflow v2](https://universe.roboflow.com/brad-dwyer/pklot-1tros/dataset/2). Для изображений и подготовленных фрагментов действует лицензия [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

P. R. L. de Almeida, L. S. Oliveira, A. S. Britto Jr., E. J. Silva Jr., A. L. Koerich. [PKLot – A robust dataset for parking lot classification](https://doi.org/10.1016/j.eswa.2015.02.009). Expert Systems with Applications, 42(11), 4937–4949, 2015.
