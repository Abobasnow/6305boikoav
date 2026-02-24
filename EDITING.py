import sys          #командая строка
import os           #пути, папки
import cv2          #библио с которой сравнивать
import numpy as np
import time         # для времени

def rgb_to_grayscale_manual(img):
    """
    Цветное изображение в модели RGB состоит из трёх каналов:
    красного (R), зелёного (G) и синего (B).
    Каждый пиксель хранит тройку чисел (обычно 0–255).
    Полутоновое (grayscale) изображение содержит только интенсивность (яркость) в каждом пикселе.
    """

    #НА ВХОД: массив формы (H, W, 3), dtype=uint8 (значения от 0 до 255)
    #НА ВЫХОДЕ: массив формы (H, W), dtype=uint8

    #изображение имеет 3 канала?
    if len(img.shape) == 3 and img.shape[2] == 3:
        #для точности вычислений
        img_float = img.astype(np.float32)
        # Усредняем по оси каналов (axis=2) —> матрицa яркостей
        gray = np.mean(img_float, axis=2)
        # Округляем до ближайшего целого и преобразуем обратно в uint8
        return np.round(gray).astype(np.uint8)
    else:
        # Если изображение уже полутоновое, просто возвращаем его
        return img

def convolution_manual(img, kernel):

    """
    Свёртка – это операция, при которой каждый пиксель результирующего изображения получается как
    взвешенная сумма пикселей исходного изображения в некоторой окрестности.
    Веса задаются ядром (маской) – небольшой матрицей
    """

    #Изображение дополняется нулями (padding), чтобы результат имел те же размеры.
    #НА ВХОД: img – 2D массив (grayscale), kernel – 2D массив (нечётные размеры, например 3x3)
    #НА ВЫХОДЕ: 2D массив того же размера, что и img, dtype=uint8

    #высота h, ширина w
    h, w = img.shape
    #размеры ядра kh, kw
    kh, kw = kernel.shape

    # КАК ВЫЧИСЛЯЕТСЯ: для ядра 3x3 отступ = 1, для 5x5 отступ = 2 и т.д.
    pad_h = kh // 2
    pad_w = kw // 2

    # Дополняем изображение нулями со всех сторон.
    # np.pad добавляет pad_h строк сверху и снизу, pad_w столбцов слева и справа.
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)

    result = np.zeros((h, w), dtype=np.float32)

    for i in range(h):
        for j in range(w):
            # Вырезаем область из дополненного изображения размером с ядро
            region = padded[i:i+kh, j:j+kw]
            # Свёртка: поэлементное умножение области на ядро и суммирование всех элементов
            value = np.sum(region * kernel)
            # Записываем результат в соответствующую позицию
            result[i, j] = value

    # Обрезаем значения до допустимого диапазона
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)

def gaussian_kernel(size, sigma=1.0):

    """Сглаживание (размытие) необходимо для подавления шумов и мелких деталей.
    Гауссово размытие использует ядро, значения которого вычисляются по формуле двумерного распределения Гаусса."""

    #Генерирует ядро Гаусса размером size x size (ВНИМАНИЕ size НЕЧЕТНОЕ!!!).
    #sigma - параметр, определяющий степень размытия (чем больше sigma, тем сильнее размытие)

    #одномерный массив расстояний от центра НАПРИМЕР для size=5 будет [-2, -1, 0, 1, 2]
    ax = np.arange(-size//2 + 1, size//2 + 1)
    # Создаём двумерные координатные сетки xx и yy
    xx, yy = np.meshgrid(ax, ax)
    # Вычисляем значение функции Гаусса: exp(-(x^2 + y^2)/(2*sigma^2))
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    # Нормируем ядро, сумма всех элементов равнялась 1 (смысл всего Гаусса)
    kernel /= kernel.sum()
    return kernel


def gaussian_blur_manual(img, size=5, sigma=1.0):

    #ядро —> свёрткa.

    kernel = gaussian_kernel(size, sigma)
    return convolution_manual(img, kernel)


def sobel_manual(img):
    """
    Оператор Собеля вычисляет приближение градиента яркости изображения.
    Он использует два ядра: одно для горизонтальной составляющей (G_x), a другое – для вертикальной (G_y)
    """
    Gx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)

    Gy = np.array([[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]], dtype=np.float32)

    # Применяем свёртку к изображению с каждым ядром
    grad_x = convolution_manual(img, Gx).astype(np.float32)
    grad_y = convolution_manual(img, Gy).astype(np.float32)

    # Модуль градиента (величина вектора (grad_x, grad_y)) (формула Собеля)
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    # Нормируем значения в диапазон 0-255
    magnitude = magnitude / magnitude.max() * 255
    # Преобразуем в целые числа
    return magnitude.astype(np.uint8)

def gamma_correction(img, gamma=1.5):
    """
    Изменяет яркость изображения по нелинейному закону,
    чтобы скорректировать восприятие или подготовить изображение для вывода на экран.
    img: numpy array, grayscale, dtype=uint8
    коэффициент гаммы (>1 затемняет, <1 осветляет)
    """

    # Нормализуем значения яркости из диапазона [0,255] в [0,1]
    normalized = img.astype(np.float32) / 255.0
    # Применяем степенное преобразование: new = old^(1/gamma)
    corrected = np.power(normalized, gamma) * 255.0
    return np.clip(corrected, 0, 255).astype(np.uint8)


def histogram_equalization_lab(img_bgr):
    """
    Увеличивает контрастность изображения, равномерно распределяя яркости по всему диапазону,
    но сохраняя цвета неизменными.
    img_bgr: цветное изображение в формате BGR.
    """

    # Переводим исходное цветное изображение BGR в LAB
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    # Разделяем каналы L (яркость), A (зелёный-красный), B (синий-жёлтый)
    l, a, b = cv2.split(lab)
    # Выравниваем гистограмму только канала L (яркости)
    l_eq = cv2.equalizeHist(l)
    # Собираем каналы обратно
    lab_eq = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


#ТЕСТЫ


if len(sys.argv) > 1:
    img_path = sys.argv[1]
else:
    # Если аргумент не передан, берём первый jpg из папки paintings
    paintings_dir = "paintings"
    # Проверяем, существует ли папка paintings
    if not os.path.isdir(paintings_dir):
        print("Папка paintings не найдена. Сначала запустите download.py")
        sys.exit(1)  # Завершаем программу с ошибкой
    # Получаем список всех файлов в папке с расширением .jpg (регистр не важен)
    jpg_files = [f for f in os.listdir(paintings_dir) if f.lower().endswith('.jpg')]
    if not jpg_files:
        print("В папке paintings нет .jpg файлов. Запустите download.py")
        sys.exit(1)
    # Берём первый файл из списка
    img_path = os.path.join(paintings_dir, jpg_files[0])
    print(f"Используется изображение: {img_path}")

# Загружаем исходное изображение с помощью OpenCV (функция imread читает в формате BGR)
img_bgr = cv2.imread(img_path)
if img_bgr is None:
    print(f"Не удалось загрузить изображение: {img_path}")
    sys.exit(1)

#Имя файла без расширения
base_name = os.path.splitext(os.path.basename(img_path))[0]
# Определяем папку)
output_dir = os.path.dirname(img_path)

# Словарь для сохранения результатов
results = {}

print("\n1. Grayscale")

# Ручки
start = time.perf_counter()                #время начала
gray_manual = rgb_to_grayscale_manual(img_bgr)  #функция
t_manual = time.perf_counter() - start     #затраченное время

#Библиотека
start = time.perf_counter()
gray_cv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)  # Стандартная функция OpenCV
t_cv = time.perf_counter() - start

# Выводим время выполнения
print(f"   Время (ручная): {t_manual:.6f} с")
print(f"   Время (OpenCV): {t_cv:.6f} с")
results['grayscale'] = (gray_manual, gray_cv)

# Сохраняем оба варианта в папку с оригиналом, добавляя суффиксы
cv2.imwrite(os.path.join(output_dir, f"{base_name}_gray_manual.jpg"), gray_manual)
cv2.imwrite(os.path.join(output_dir, f"{base_name}_gray_cv.jpg"), gray_cv)

gray_for_manual = gray_manual
gray_for_cv = gray_cv


print("\n2. Convolution with sharpening kernel")

# Это ядро усиливает центральный пиксель и вычитает соседние, что подчёркивает перепады яркости.
kernel_sharpen = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]], dtype=np.float32)

start = time.perf_counter()
conv_manual = convolution_manual(gray_for_manual, kernel_sharpen)
t_manual = time.perf_counter() - start

start = time.perf_counter()
conv_cv = cv2.filter2D(gray_for_cv, -1, kernel_sharpen)  # -1 означает, что глубина выходного изображения такая же, как у исходного
t_cv = time.perf_counter() - start

print(f"   Время (ручная): {t_manual:.6f} с")
print(f"   Время (OpenCV): {t_cv:.6f} с")
results['convolution'] = (conv_manual, conv_cv)

cv2.imwrite(os.path.join(output_dir, f"{base_name}_conv_manual.jpg"), conv_manual)
cv2.imwrite(os.path.join(output_dir, f"{base_name}_conv_cv.jpg"), conv_cv)


print("\n3. Gaussian blur")

#ядро 5x5, sigma=1.0
start = time.perf_counter()
blur_manual = gaussian_blur_manual(gray_for_manual, size=5, sigma=1.0)
t_manual = time.perf_counter() - start

# OpenCV GaussianBlur
start = time.perf_counter()
blur_cv = cv2.GaussianBlur(gray_for_cv, (5, 5), 1.0)  # (5,5) - размер ядра, 1.0 - sigma
t_cv = time.perf_counter() - start

print(f"   Время (ручная): {t_manual:.6f} с")
print(f"   Время (OpenCV): {t_cv:.6f} с")
results['gaussian'] = (blur_manual, blur_cv)

cv2.imwrite(os.path.join(output_dir, f"{base_name}_blur_manual.jpg"), blur_manual)
cv2.imwrite(os.path.join(output_dir, f"{base_name}_blur_cv.jpg"), blur_cv)


print("\n4. Sobel edge detection")

# Ручной Собель
start = time.perf_counter()
sobel_manual_img = sobel_manual(gray_for_manual)
t_manual = time.perf_counter() - start

# OpenCV Собель: вычисляем градиенты по X и Y, затем остальное
start = time.perf_counter()
grad_x = cv2.Sobel(gray_for_cv, cv2.CV_64F, 1, 0, ksize=3)  # Производная по X, результат типа float64
grad_y = cv2.Sobel(gray_for_cv, cv2.CV_64F, 0, 1, ksize=3)  # Производная по Y
magnitude_cv = cv2.magnitude(grad_x, grad_y)                 # Модуль градиента
# Нормируем в диапазон 0-255 для сохранения как изображение
magnitude_cv = np.uint8(np.clip(magnitude_cv / magnitude_cv.max() * 255, 0, 255))
t_cv = time.perf_counter() - start

print(f"   Время (ручная): {t_manual:.6f} с")
print(f"   Время (OpenCV): {t_cv:.6f} с")
results['sobel'] = (sobel_manual_img, magnitude_cv)

cv2.imwrite(os.path.join(output_dir, f"{base_name}_sobel_manual.jpg"), sobel_manual_img)
cv2.imwrite(os.path.join(output_dir, f"{base_name}_sobel_cv.jpg"), magnitude_cv)

#НАША ГАММА
gamma_img = gamma_correction(gray_for_manual, gamma=1.5)
cv2.imwrite(os.path.join(output_dir, f"{base_name}_gamma.jpg"), gamma_img)

#НАША ГИСТОГРАММА
bgr_eq = histogram_equalization_lab(img_bgr)
cv2.imwrite(os.path.join(output_dir, f"{base_name}_histeq.jpg"), bgr_eq)

print("\nВсе обработанные изображения сохранены в папке! Папка:", output_dir)