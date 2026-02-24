# Импортируем необходимые модули
import csv          # для чтения CSV-файлов
import random       # для случайного выбора
import requests     # для скачивания данных по HTTP
import os           # для работы с файловой системой (папки, пути)
import json         # для сохранения метаданных в формате JSON
import sys          # для выхода из программы при ошибках


CSV_FILE = "MetObjects.csv"
#Папка, куда сохраняются скачанные изображения и JSON
PAINTINGS_DIR = "paintings"
# Базовый URL API Met Museum для получения информации по объекту
API_BASE = "https://collectionapi.metmuseum.org/public/collection/v1/objects"


# Качаем по юрл
def download_image(url, filepath):
    """
    Скачивает изображение по URL и сохраняет его по указанному пути.
    Используется потоковая загрузка (chunk'ами), чтобы не перегружать память.
    """
    # Отправляем GET-запрос на скачивание файла с поддержкой потока
    response = requests.get(url, stream=True)
    # Проверяем, успешно ли прошёл запрос (код 200 = OK)
    if response.status_code == 200:
        # Открываем файл для записи в бинарном режиме
        with open(filepath, 'wb') as f:
            # Итерируемся по содержимому ответа частями по 8 КБ
            for chunk in response.iter_content(chunk_size=8192):
                # Записываем каждую часть в файл
                f.write(chunk)
        # Сообщаем об успешном сохранении
        print(f"Сохранили изображение! Путь — {filepath}")
    else:
        # Если статус ответа не 200, выводим код ошибки
        print(f"Ошибка скачивания изображения: {response.status_code}")


#Проверка наличия CSV-файла
if not os.path.isfile(CSV_FILE):
    print(f"Файл {CSV_FILE} не найден. Скачайте его с https://github.com/metmuseum/openaccess/")
    sys.exit(1)  # Завершаем программу с кодом ошибки 1

#Создание папки для картинок (если она не существует)
os.makedirs(PAINTINGS_DIR, exist_ok=True)

#Чтение CSV и сбор Object ID всех картин
object_ids = []  # айди картинок

# Открываем CSV-файл с явным указанием кодировки utf-8-sig (чтобы правильно обработать BOM, если он есть)
with open(CSV_FILE, 'r', encoding='utf-8-sig') as f:
    # Создаём объект DictReader, который читает CSV и каждую строку превращает в словарь
    reader = csv.DictReader(f)
    # Перебираем все строки в CSV
    for row in reader:
        # Проверяем, равно ли значение поля 'Classification' строке 'Paintings'
        if row.get('Classification') == 'Paintings':
            # Если да, добавляем значение поля 'Object ID' в список object_ids
            object_ids.append(row['Object ID'])

if not object_ids:
    print("В файле нет картин (Classification=Paintings)")
    sys.exit(1)

# Сообщаем, сколько картин найдено
print(f"Найдено {len(object_ids)} картин.")

#Поиск подходящего объекта с primaryImage (до 10 попыток)
for attempt in range(10):
    # Случайным образом выбираем один Object ID из списка
    object_id = random.choice(object_ids)
    print(f"Object ID {object_id}")

    # Формируем URL для запроса детальной информации о выбранном объекте
    api_url = f"{API_BASE}/{object_id}"
    # Отправляем GET-запрос к API
    resp = requests.get(api_url)

    # Если статус ответа не 200, переходим к следующей попытке
    if resp.status_code != 200:
        print(f"Ошибка API: {resp.status_code}")
        continue

    # Преобразуем JSON-ответ в словарь Python
    data = resp.json()
    # Получаем URL основного изображения (primaryImage) из словаря
    image_url = data.get('primaryImage')

    # Если URL изображения отсутствует (None или пустая строка), пробуем другой объект
    if not image_url:
        print("У объекта нет primaryImage, пробуем другой...")
        continue

    # Формируем базовое имя файла (без расширения) из Object ID
    base_filename = str(object_id)
    # Полный путь для JSON-файла с метаданными
    json_path = os.path.join(PAINTINGS_DIR, base_filename + ".json")
    # Полный путь для JPG-файла с изображением
    img_path = os.path.join(PAINTINGS_DIR, base_filename + ".jpg")

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Дданные сохранены! Путь: {json_path}")

    # Вызываем функцию для скачивания изображения
    download_image(image_url, img_path)

    # Сообщаем об успешном завершении и выходим из цикла (break)
    print("Готово!")
    break
else:
    # все 10 попыток не удались)
    print(f"Не удалось найти объект с primaryImage после {max_attempts} попыток.")