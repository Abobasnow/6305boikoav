import csv
import random
import json
import requests
from metetl.logging_config import setup_logger
from metetl.decorators import time_it

logger = setup_logger()

def read_painting_ids(csv_path):
    ids = []
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('Classification') == 'Paintings':
                ids.append(row['Object ID'])
    if not ids:
        raise ValueError("В CSV нет картин (Classification == 'Paintings').")
    return ids

def fetch_metadata(object_id, api_base="https://collectionapi.metmuseum.org/public/collection/v1/objects"):
    url = f"{api_base}/{object_id}"
    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        else:
            logger.warning(f"HTTP {resp.status_code} для объекта {object_id}")
    except Exception as e:
        logger.warning(f"Ошибка запроса API для {object_id}: {e}")
    return None


@time_it
def prepare_download_json(csv_path, output_json, num_items=10,
                          api_base="https://collectionapi.metmuseum.org/public/collection/v1/objects"):
    all_ids = read_painting_ids(csv_path)
    available_ids = all_ids.copy()
    random.shuffle(available_ids)

    logger.info(f"Подготовка метаданных для {num_items} объектов (всего в CSV: {len(all_ids)})")

    metadata_list = []
    attempts = 0
    max_attempts = num_items * 10

    while len(metadata_list) < num_items and attempts < max_attempts and available_ids:
        obj_id = available_ids.pop()
        attempts += 1
        logger.debug(f"Попытка {attempts}: запрос объекта {obj_id}")

        data = fetch_metadata(obj_id, api_base)
        if data and data.get('primaryImage'):
            metadata_list.append(data)
            logger.info(f"Найдено {len(metadata_list)}/{num_items}: ID={obj_id} — {data.get('title', 'Без названия')}")

    if len(metadata_list) < num_items:
        logger.warning(f"Удалось найти только {len(metadata_list)} из {num_items} объектов с изображениями")

    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(metadata_list, f, indent=2, ensure_ascii=False)

    logger.info(f"Метаданные сохранены в {output_json} (всего {len(metadata_list)} объектов)")