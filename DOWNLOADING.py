import csv
import random
import requests
import os
import json
import sys
import cv2
import numpy as np

CSV_FILE = "MetObjects.csv"
PAINTINGS_DIR = "paintings"
API_BASE = "https://collectionapi.metmuseum.org/public/collection/v1/objects"
MAX_ATTEMPTS = 20
TIMEOUT = 30
MAX_DIMENSION = 800


def resize_image_manual(image, new_w, new_h):
    """
    Ручная реализация изменения размера изображения с помощью билинейной интерполяции.
    Поддерживает как grayscale (2D), так и цветные (3D) изображения.
    """
    h, w = image.shape[:2]
    if len(image.shape) == 2:
        resized = np.zeros((new_h, new_w), dtype=np.float32)
    else:
        resized = np.zeros((new_h, new_w, 3), dtype=np.float32)

    scale_x = w / new_w
    scale_y = h / new_h

    for i in range(new_h):
        for j in range(new_w):
            x = j * scale_x
            y = i * scale_y
            x1 = int(x)
            y1 = int(y)
            x2 = min(x1 + 1, w - 1)
            y2 = min(y1 + 1, h - 1)
            dx = x - x1
            dy = y - y1

            if len(image.shape) == 2:
                top = image[y1, x1] * (1 - dx) + image[y1, x2] * dx
                bottom = image[y2, x1] * (1 - dx) + image[y2, x2] * dx
                resized[i, j] = top * (1 - dy) + bottom * dy
            else:
                for c in range(3):
                    top = image[y1, x1, c] * (1 - dx) + image[y1, x2, c] * dx
                    bottom = image[y2, x1, c] * (1 - dx) + image[y2, x2, c] * dx
                    resized[i, j, c] = top * (1 - dy) + bottom * dy
    return np.clip(resized, 0, 255).astype(np.uint8)


def resize_image(image, max_dim=MAX_DIMENSION):
    """
    Уменьшает изображение так, чтобы большая сторона стала не больше max_dim.
    Сохраняет пропорции. Использует ручную билинейную интерполяцию.
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image
    if h > w:
        new_h = max_dim
        new_w = int(w * max_dim / h)
    else:
        new_w = max_dim
        new_h = int(h * max_dim / w)
    resized = resize_image_manual(image, new_w, new_h)
    print(f"Уменьшено: {w}x{h} -> {new_w}x{new_h}")
    return resized


def download_image(url, filepath):
    try:
        response = requests.get(url, stream=True, timeout=TIMEOUT)
        if response.status_code == 200:
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(8192):
                    if chunk:
                        f.write(chunk)
            print(f"Скачано: {filepath}")
            return True
        else:
            print(f"Ошибка HTTP {response.status_code}")
            return False
    except Exception as e:
        print(f"Ошибка скачивания: {e}")
        return False


if not os.path.isfile(CSV_FILE):
    print(f"Файл {CSV_FILE} не найден. Скачайте его с GitHub.")
    sys.exit(1)

os.makedirs(PAINTINGS_DIR, exist_ok=True)

object_ids = []
print("Чтение CSV...")
with open(CSV_FILE, 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row.get('Classification') == 'Paintings':
            object_ids.append(row['Object ID'])

if not object_ids:
    print("Нет картин в CSV.")
    sys.exit(1)

print(f"Найдено {len(object_ids)} картин. Выбираем случайную...")

for attempt in range(MAX_ATTEMPTS):
    object_id = random.choice(object_ids)
    print(f"Попытка {attempt + 1}: Object ID {object_id}")

    api_url = f"{API_BASE}/{object_id}"
    try:
        resp = requests.get(api_url, timeout=TIMEOUT)
        if resp.status_code != 200:
            print(f"Ошибка API: {resp.status_code}")
            continue
        data = resp.json()
    except Exception as e:
        print(f"Ошибка запроса API: {e}")
        continue

    image_url = data.get('primaryImage')
    if not image_url:
        print("Нет primaryImage, пробуем другой...")
        continue

    base = str(object_id)
    json_path = os.path.join(PAINTINGS_DIR, base + ".json")
    orig_path = os.path.join(PAINTINGS_DIR, base + "_orig.jpg")
    resized_path = os.path.join(PAINTINGS_DIR, base + ".jpg")

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Метаданные сохранены: {json_path}")

    if not download_image(image_url, orig_path):
        print("Не удалось скачать, пробуем другой...")
        continue

    img = cv2.imread(orig_path)
    if img is None:
        print("Ошибка чтения скачанного файла")
        continue

    img_resized = resize_image(img, MAX_DIMENSION)
    cv2.imwrite(resized_path, img_resized)
    print(f"Уменьшенное изображение сохранено: {resized_path}")
    os.remove(orig_path)
    print("Оригинал удалён.")

    print("Скачивание и подготовка завершены.")
    break
else:
    print(f"Не удалось найти подходящее изображение после {MAX_ATTEMPTS} попыток.")