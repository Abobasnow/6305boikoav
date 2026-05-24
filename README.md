# MetETL
Проект для скачивания и обработки изображений из The Met.

## Установка
pip install -i https://test.pypi.org/simple/ metetl-boikoA-6305==0.1.3 --no-deps

## Использование
metetl --help
metetl prepare --csv data/MetObjects.csv --output data/to_download.json --num 5
metetl process --input data/to_download.json --output images --num 5
metetl analyze --csv data/MetObjects.csv --output-dir data/plots
python -m build


