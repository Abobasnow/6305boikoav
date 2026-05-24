import csv
import random
import requests
import os
import json
import sys
import cv2
import numpy as np
import time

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


def bgr_to_lab_manual(bgr):
    """
    Ручное преобразование BGR -> LAB.
    Вход: uint8 BGR (H, W, 3)
    Выход: uint8 LAB в формате OpenCV (L 0-255, a 0-255, b 0-255)
    """
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0

    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ])
    xyz = np.dot(rgb.reshape(-1, 3), M.T).reshape(rgb.shape)

    xn, yn, zn = 0.950456, 1.0, 1.088754
    x = xyz[:, :, 0] / xn
    y = xyz[:, :, 1] / yn
    z = xyz[:, :, 2] / zn

    delta = 6/29
    fx = np.where(x > delta**3, x**(1/3), x/(3*delta**2) + 4/29)
    fy = np.where(y > delta**3, y**(1/3), y/(3*delta**2) + 4/29)
    fz = np.where(z > delta**3, z**(1/3), z/(3*delta**2) + 4/29)

    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)

    L_cv = L * 255 / 100
    a_cv = a + 128
    b_cv = b + 128

    lab = np.stack([L_cv, a_cv, b_cv], axis=2)
    return np.clip(lab, 0, 255).astype(np.uint8)


def lab_to_bgr_manual(lab):
    """
    Ручное преобразование LAB -> BGR.
    Вход: uint8 LAB в формате OpenCV
    Выход: uint8 BGR
    """
    L = lab[:, :, 0].astype(np.float32) / 255 * 100
    a = lab[:, :, 1].astype(np.float32) - 128
    b = lab[:, :, 2].astype(np.float32) - 128

    delta = 6/29
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200

    def f_inv(t):
        return np.where(t > delta, t**3, 3*delta**2 * (t - 4/29))

    x = f_inv(fx)
    y = f_inv(fy)
    z = f_inv(fz)

    xn, yn, zn = 0.950456, 1.0, 1.088754
    x = x * xn
    y = y * yn
    z = z * zn

    M_inv = np.array([
        [ 3.2404542, -1.5371385, -0.4985314],
        [-0.9692660,  1.8760108,  0.0415560],
        [ 0.0556434, -0.2040259,  1.0572252]
    ])
    rgb_lin = np.dot(np.stack([x, y, z], axis=-1).reshape(-1, 3), M_inv.T).reshape(x.shape + (3,))
    rgb_lin = np.clip(rgb_lin, 0, 1)


    bgr = rgb_lin[:, :, ::-1] * 255
    return np.round(bgr).astype(np.uint8)



def conv2d(channel, kernel, clip_output=True):
    """
    Двумерная свёртка для одного канала.
    channel – двумерный массив (высота, ширина)
    kernel – ядро свёртки (матрица)
    clip_output – если True, обрезать результат в [0,255] и вернуть uint8, иначе вернуть float32.
    """
    h, w = channel.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(channel, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    result = np.zeros((h, w), dtype=np.float32)
    for i in range(h):
        for j in range(w):
            region = padded[i:i + kh, j:j + kw]
            result[i, j] = np.sum(region * kernel)
    if clip_output:
        result = np.clip(result, 0, 255)
        return result.astype(np.uint8)
    else:
        return result


def gaussian_kernel(size, sigma=1.0):
    """
    Генерирует ядро Гаусса размером size x size (size должно быть нечётным).
    sigma – параметр, определяющий степень размытия.
    """
    ax = np.arange(-size // 2 + 1, size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    return kernel


def gaussian_blur_2d(channel, size=5, sigma=1.0):
    kernel = gaussian_kernel(size, sigma)
    return conv2d(channel, kernel, clip_output=True)


def sobel_2d(channel):
    """
    Оператор Собеля для одного канала. Возвращает магнитуду градиента (uint8).
    """
    Gx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)

    Gy = np.array([[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]], dtype=np.float32)
    grad_x = conv2d(channel, Gx, clip_output=False).astype(np.float32)
    grad_y = conv2d(channel, Gy, clip_output=False).astype(np.float32)
    mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    if mag.max() > 0:
        mag = mag / mag.max() * 255
    return mag.astype(np.uint8)


def gamma_2d(channel, gamma=1.5):
    """
    Гамма-коррекция для одного канала.
    gamma – коэффициент гаммы (>1 затемняет, <1 осветляет).
    """
    norm = channel.astype(np.float32) / 255.0
    corrected = np.power(norm, gamma) * 255.0
    return np.clip(corrected, 0, 255).astype(np.uint8)

def hist_eq_2d(channel):

    h, w = channel.shape
    hist = np.zeros(256, dtype=np.int32)
    for i in range(h):
        for j in range(w):
            hist[channel[i, j]] += 1
    cdf = np.zeros(256, dtype=np.int32)
    cdf[0] = hist[0]
    for i in range(1, 256):
        cdf[i] = cdf[i-1] + hist[i]
    cdf_min = np.min(cdf[cdf > 0])
    total = h * w
    lut = np.zeros(256, dtype=np.uint8)
    for v in range(256):
        if cdf[v] >= cdf_min:
            lut[v] = np.round((cdf[v] - cdf_min) * 255 / (total - cdf_min)).astype(np.uint8)
    result = np.zeros_like(channel)
    for i in range(h):
        for j in range(w):
            result[i, j] = lut[channel[i, j]]
    return result


def rgb_to_grayscale_manual(img):
    """
    Преобразование цветного BGR-изображения в полутоновое (один канал).
    Использует взвешенную сумму каналов с коэффициентами, учитывающими чувствительность глаза.
    """
    if len(img.shape) == 3 and img.shape[2] == 3:
        img_float = img.astype(np.float32)
        gray = img_float[:, :, 0] * 0.144 + img_float[:, :, 1] * 0.587 + img_float[:, :, 2] * 0.299
        return np.round(gray).astype(np.uint8)
    return img


def convolution_manual(img, kernel, clip_output=True):
    """
    Свёртка для цветного изображения. Применяет свёртку к каждому каналу независимо,
    затем объединяет результаты.
    """
    b = conv2d(img[:, :, 0], kernel, clip_output)
    g = conv2d(img[:, :, 1], kernel, clip_output)
    r = conv2d(img[:, :, 2], kernel, clip_output)

    return np.stack([b, g, r], axis=2)


def gaussian_blur_manual(img, size=5, sigma=1.0):
    """
    Гауссово размытие для цветного изображения.
    """
    b = gaussian_blur_2d(img[:, :, 0], size, sigma)
    g = gaussian_blur_2d(img[:, :, 1], size, sigma)
    r = gaussian_blur_2d(img[:, :, 2], size, sigma)
    return np.stack([b, g, r], axis=2)


def sobel_manual(img):
    """
    Оператор Собеля для цветного изображения. Возвращает цветное изображение,
    где каждый канал – магнитуда градиента соответствующего канала исходного изображения.
    """
    b = sobel_2d(img[:, :, 0])
    g = sobel_2d(img[:, :, 1])
    r = sobel_2d(img[:, :, 2])
    return np.stack([b, g, r], axis=2)


def gamma_correction_manual(img, gamma=1.5):
    """
    Гамма-коррекция для цветного изображения.
    """
    b = gamma_2d(img[:, :, 0], gamma)
    g = gamma_2d(img[:, :, 1], gamma)
    r = gamma_2d(img[:, :, 2], gamma)
    return np.stack([b, g, r], axis=2)

def histogram_equalization_lab_manual(img_bgr):
    """
    Полностью ручное выравнивание гистограммы в LAB.
    Преобразование LAB и выравнивание L-канала – вручную.
    """
    lab = bgr_to_lab_manual(img_bgr)

    l = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    l_eq = hist_eq_2d(l)

    lab_eq = np.stack([l_eq, a, b], axis=2)

    return lab_to_bgr_manual(lab_eq)


def gamma_correction_opencv(img, gamma=1.5):
    """
    Гамма-коррекция с использованием OpenCV (через cv2.pow, без LUT).
    """
    img_float = img.astype(np.float32) / 255.0
    img_gamma = cv2.pow(img_float, gamma)
    result = img_gamma * 255.0
    result = np.clip(result, 0, 255).astype(np.uint8)
    return result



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

    img_color = img_resized
    base_name = base
    out = PAINTINGS_DIR

    print("\n1. Grayscale")
    start = time.perf_counter()
    gray_manual = rgb_to_grayscale_manual(img_color)
    t_manual = time.perf_counter() - start
    start = time.perf_counter()
    gray_cv = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    t_cv = time.perf_counter() - start
    print(f"   Время (ручная): {t_manual:.6f} с")
    print(f"   Время (OpenCV): {t_cv:.6f} с")
    cv2.imwrite(os.path.join(out, f"{base_name}_gray_manual.jpg"), gray_manual)
    cv2.imwrite(os.path.join(out, f"{base_name}_gray_cv.jpg"), gray_cv)

    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    print("\n2. Convolution (sharpening)")
    start = time.perf_counter()
    conv_manual = convolution_manual(img_color, kernel, clip_output=True)
    t_manual = time.perf_counter() - start
    start = time.perf_counter()
    conv_cv = cv2.filter2D(img_color, -1, kernel)
    t_cv = time.perf_counter() - start
    print(f"   Время (ручная): {t_manual:.6f} с")
    print(f"   Время (OpenCV): {t_cv:.6f} с")
    cv2.imwrite(os.path.join(out, f"{base_name}_conv_manual.jpg"), conv_manual)
    cv2.imwrite(os.path.join(out, f"{base_name}_conv_cv.jpg"), conv_cv)

    print("\n3. Gaussian blur")
    start = time.perf_counter()
    blur_manual = gaussian_blur_manual(img_color, size=5, sigma=1.0)
    t_manual = time.perf_counter() - start
    start = time.perf_counter()
    blur_cv = cv2.GaussianBlur(img_color, (5, 5), 1.0)
    t_cv = time.perf_counter() - start
    print(f"   Время (ручная): {t_manual:.6f} с")
    print(f"   Время (OpenCV): {t_cv:.6f} с")
    cv2.imwrite(os.path.join(out, f"{base_name}_blur_manual.jpg"), blur_manual)
    cv2.imwrite(os.path.join(out, f"{base_name}_blur_cv.jpg"), blur_cv)

    print("\n4. Sobel edge detection")
    start = time.perf_counter()
    sobel_manual_img = sobel_manual(img_color)
    t_manual = time.perf_counter() - start

    start = time.perf_counter()
    b, g, r = cv2.split(img_color)
    sb = cv2.Sobel(b, cv2.CV_64F, 1, 0, ksize=3);
    sb2 = cv2.Sobel(b, cv2.CV_64F, 0, 1, ksize=3);
    magb = cv2.magnitude(sb, sb2)
    sg = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3);
    sg2 = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3);
    magg = cv2.magnitude(sg, sg2)
    sr = cv2.Sobel(r, cv2.CV_64F, 1, 0, ksize=3);
    sr2 = cv2.Sobel(r, cv2.CV_64F, 0, 1, ksize=3);
    magr = cv2.magnitude(sr, sr2)
    mags = [magb, magg, magr]
    for i, mag in enumerate(mags):
        if mag.max() > 0:
            mags[i] = np.uint8(np.clip(mag / mag.max() * 255, 0, 255))
    sobel_cv = cv2.merge(mags)  
    t_cv = time.perf_counter() - start

    print(f"   Время (ручная): {t_manual:.6f} с")
    print(f"   Время (OpenCV): {t_cv:.6f} с")
    cv2.imwrite(os.path.join(out, f"{base_name}_sobel_manual.jpg"), sobel_manual_img)
    cv2.imwrite(os.path.join(out, f"{base_name}_sobel_cv.jpg"), sobel_cv)

    gamma = 0.3
    print(f"\n5. Gamma correction (gamma={gamma})")
    start = time.perf_counter()
    gamma_manual = gamma_correction_manual(img_color, gamma)
    t_manual = time.perf_counter() - start
    start = time.perf_counter()
    gamma_cv = gamma_correction_opencv(img_color, gamma)
    t_cv = time.perf_counter() - start
    print(f"   Время (ручная): {t_manual:.6f} с")
    print(f"   Время (OpenCV): {t_cv:.6f} с")
    cv2.imwrite(os.path.join(out, f"{base_name}_gamma_manual.jpg"), gamma_manual)
    cv2.imwrite(os.path.join(out, f"{base_name}_gamma_cv.jpg"), gamma_cv)

    print("\n6. Histogram equalization in LAB (manual conversion)")

    start = time.perf_counter()
    histeq_manual = histogram_equalization_lab_manual(img_color)
    t_manual = time.perf_counter() - start

    start = time.perf_counter()
    lab = cv2.cvtColor(img_color, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_eq = cv2.equalizeHist(l)
    lab_eq = cv2.merge((l_eq, a, b))
    histeq_cv = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    t_cv = time.perf_counter() - start

    print(f"   Время (ручная): {t_manual:.6f} с")
    print(f"   Время (OpenCV): {t_cv:.6f} с")
    cv2.imwrite(os.path.join(out, f"{base_name}_histeq_manual.jpg"), histeq_manual)
    cv2.imwrite(os.path.join(out, f"{base_name}_histeq_cv.jpg"), histeq_cv)

    print("\nОбработка завершена. Все результаты сохранены в папке:", out)
    break
else:
    print(f"Не удалось найти подходящее изображение после {MAX_ATTEMPTS} попыток.")