import csv
import random
import requests
import os
import json
import sys
import cv2
import numpy as np
import time
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod


def time_it(func):
    """
    Декоратор, измеряющий время выполнения декорируемой функции
    и выводящий его в консоль.
    """
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"[TIME] {func.__name__} выполнена за {end - start:.6f} сек")
        return result
    return wrapper



@dataclass(slots=True)
class Artwork(ABC):
    """
    Абстрактный базовый класс для произведения искусства.
    Хранит изображение (numpy array) и метаданные (словарь).
    Определяет общие свойства и абстрактные методы обработки.
    """
    _image: np.ndarray
    _metadata: Dict[str, Any]

    @property
    def image(self) -> np.ndarray:
        return self._image

    @property
    def metadata(self) -> Dict[str, Any]:
        return self._metadata

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._image.shape

    def __str__(self) -> str:
        """
        Строковое представление: ID, название, размер и тип изображения.
        """
        obj_id = self._metadata.get('objectID', 'N/A')
        title = self._metadata.get('title', 'Unknown')
        h, w = self._image.shape[:2]
        return f"{self.__class__.__name__}(ID={obj_id}, title='{title}', size={w}x{h})"

    @time_it
    def __add__(self, other: 'Artwork') -> 'Artwork':
        """
        Поэлементное сложение двух изображений (с насыщением).
        Возвращает новый объект того же класса, что и левый операнд.
        """
        if not isinstance(other, Artwork):
            raise TypeError("Операнд должен быть типа Artwork")
        if self._image.shape != other._image.shape:
            raise ValueError("Изображения должны быть одинакового размера для сложения")
        sum_img = np.clip(
            self._image.astype(np.int16) + other._image.astype(np.int16),
            0, 255
        ).astype(np.uint8)
        new_metadata = {
            'operation': 'addition',
            'left_id': self._metadata.get('objectID'),
            'right_id': other._metadata.get('objectID')
        }
        return self.__class__(sum_img, new_metadata)
    @abstractmethod
    def to_grayscale(self) -> 'Artwork':
        pass

    @abstractmethod
    def apply_convolution(self, kernel: np.ndarray) -> 'Artwork':
        pass

    @abstractmethod
    def gaussian_blur(self, size: int = 5, sigma: float = 1.0) -> 'Artwork':
        pass

    @abstractmethod
    def sobel(self) -> 'Artwork':
        pass

    @abstractmethod
    def gamma_correction(self, gamma: float = 1.5) -> 'Artwork':
        pass


class ColorArtwork(Artwork):
    """
    Реализация Artwork для цветных (BGR) изображений.
    Использует поканальную обработку.
    """

    def __init__(self, image: np.ndarray, metadata: Dict[str, Any]):
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("ColorArtwork требует трёхканальное BGR изображение")
        super().__init__(image, metadata)

    def to_grayscale(self) -> 'GrayscaleArtwork':
        gray = self._rgb_to_grayscale_manual(self._image)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'grayscale'
        return GrayscaleArtwork(gray, new_meta)

    def apply_convolution(self, kernel: np.ndarray) -> 'ColorArtwork':
        conv = self._convolution_manual(self._image, kernel)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'convolution'
        return ColorArtwork(conv, new_meta)

    def gaussian_blur(self, size: int = 5, sigma: float = 1.0) -> 'ColorArtwork':
        blurred = self._gaussian_blur_manual(self._image, size, sigma)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'gaussian_blur'
        return ColorArtwork(blurred, new_meta)

    def sobel(self) -> 'ColorArtwork':
        edges = self._sobel_manual(self._image)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'sobel'
        return ColorArtwork(edges, new_meta)

    def gamma_correction(self, gamma: float = 1.5) -> 'ColorArtwork':
        corrected = self._gamma_manual(self._image, gamma)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'gamma_correction'
        return ColorArtwork(corrected, new_meta)

    @staticmethod
    def _conv2d(channel: np.ndarray, kernel: np.ndarray, clip_output: bool = True) -> np.ndarray:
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
        return result

    @staticmethod
    def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
        ax = np.arange(-size // 2 + 1, size // 2 + 1)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        kernel /= kernel.sum()
        return kernel

    @staticmethod
    def _gaussian_blur_2d(channel: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
        kernel = ColorArtwork._gaussian_kernel(size, sigma)
        return ColorArtwork._conv2d(channel, kernel, clip_output=True)

    @staticmethod
    def _sobel_2d(channel: np.ndarray) -> np.ndarray:
        Gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        Gy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
        grad_x = ColorArtwork._conv2d(channel, Gx, clip_output=False).astype(np.float32)
        grad_y = ColorArtwork._conv2d(channel, Gy, clip_output=False).astype(np.float32)
        mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
        if mag.max() > 0:
            mag = mag / mag.max() * 255
        return mag.astype(np.uint8)

    @staticmethod
    def _gamma_2d(channel: np.ndarray, gamma: float) -> np.ndarray:
        norm = channel.astype(np.float32) / 255.0
        corrected = np.power(norm, gamma) * 255.0  # прямая гамма
        return np.clip(corrected, 0, 255).astype(np.uint8)

    @staticmethod
    def _rgb_to_grayscale_manual(img: np.ndarray) -> np.ndarray:
        img_f = img.astype(np.float32)
        gray = img_f[:, :, 0] * 0.144 + img_f[:, :, 1] * 0.587 + img_f[:, :, 2] * 0.299
        return np.round(gray).astype(np.uint8)

    @staticmethod
    def _convolution_manual(img: np.ndarray, kernel: np.ndarray, clip_output: bool = True) -> np.ndarray:
        b = ColorArtwork._conv2d(img[:, :, 0], kernel, clip_output)
        g = ColorArtwork._conv2d(img[:, :, 1], kernel, clip_output)
        r = ColorArtwork._conv2d(img[:, :, 2], kernel, clip_output)
        return np.stack([b, g, r], axis=2)

    @staticmethod
    def _gaussian_blur_manual(img: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
        b = ColorArtwork._gaussian_blur_2d(img[:, :, 0], size, sigma)
        g = ColorArtwork._gaussian_blur_2d(img[:, :, 1], size, sigma)
        r = ColorArtwork._gaussian_blur_2d(img[:, :, 2], size, sigma)
        return np.stack([b, g, r], axis=2)

    @staticmethod
    def _sobel_manual(img: np.ndarray) -> np.ndarray:
        b = ColorArtwork._sobel_2d(img[:, :, 0])
        g = ColorArtwork._sobel_2d(img[:, :, 1])
        r = ColorArtwork._sobel_2d(img[:, :, 2])
        return np.stack([b, g, r], axis=2)

    @staticmethod
    def _gamma_manual(img: np.ndarray, gamma: float) -> np.ndarray:
        b = ColorArtwork._gamma_2d(img[:, :, 0], gamma)
        g = ColorArtwork._gamma_2d(img[:, :, 1], gamma)
        r = ColorArtwork._gamma_2d(img[:, :, 2], gamma)
        return np.stack([b, g, r], axis=2)


class GrayscaleArtwork(Artwork):
    """
    Реализация Artwork для полутоновых (grayscale) изображений.
    Обработка ведётся непосредственно по одному каналу.
    """

    def __init__(self, image: np.ndarray, metadata: Dict[str, Any]):
        if len(image.shape) != 2:
            raise ValueError("GrayscaleArtwork требует двумерное изображение (один канал)")
        super().__init__(image, metadata)

    def to_grayscale(self) -> 'GrayscaleArtwork':
        """Уже ч/б, возвращаем копию."""
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'grayscale'
        return GrayscaleArtwork(self._image.copy(), new_meta)

    def apply_convolution(self, kernel: np.ndarray) -> 'GrayscaleArtwork':
        conv = ColorArtwork._conv2d(self._image, kernel, clip_output=True)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'convolution'
        return GrayscaleArtwork(conv, new_meta)

    def gaussian_blur(self, size: int = 5, sigma: float = 1.0) -> 'GrayscaleArtwork':
        blurred = ColorArtwork._gaussian_blur_2d(self._image, size, sigma)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'gaussian_blur'
        return GrayscaleArtwork(blurred, new_meta)

    def sobel(self) -> 'GrayscaleArtwork':
        edges = ColorArtwork._sobel_2d(self._image)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'sobel'
        return GrayscaleArtwork(edges, new_meta)

    def gamma_correction(self, gamma: float = 1.5) -> 'GrayscaleArtwork':
        corrected = ColorArtwork._gamma_2d(self._image, gamma)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'gamma_correction'
        return GrayscaleArtwork(corrected, new_meta)


class ImageProcessor:
    """
    Загружает изображения из CSV, создаёт Artwork (цветной или ч/б),
    применяет обработку и сохраняет результаты.
    """
    def __init__(
        self,
        csv_file: str = "MetObjects.csv",
        paintings_dir: str = "paintings",
        api_base: str = "https://collectionapi.metmuseum.org/public/collection/v1/objects",
        max_attempts: int = 20,
        timeout: int = 30,
        max_dimension: int = 800
    ):
        self._csv_file = csv_file
        self._paintings_dir = paintings_dir
        self._api_base = api_base
        self._max_attempts = max_attempts
        self._timeout = timeout
        self._max_dimension = max_dimension
        self._object_ids: List[str] = []
        os.makedirs(self._paintings_dir, exist_ok=True)

    def _load_csv_object_ids(self) -> None:
        if not os.path.isfile(self._csv_file):
            raise FileNotFoundError(f"Файл {self._csv_file} не найден. Скачайте его с GitHub.")
        print("Чтение CSV...")
        with open(self._csv_file, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            self._object_ids = [
                row['Object ID'] for row in reader if row.get('Classification') == 'Paintings'
            ]
        if not self._object_ids:
            raise ValueError("В CSV нет картин (Classification = 'Paintings').")
        print(f"Найдено {len(self._object_ids)} картин.")

    @staticmethod
    def _resize_image_manual(image: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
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

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if max(h, w) <= self._max_dimension:
            return image
        if h > w:
            new_h = self._max_dimension
            new_w = int(w * self._max_dimension / h)
        else:
            new_w = self._max_dimension
            new_h = int(h * self._max_dimension / w)
        resized = self._resize_image_manual(image, new_w, new_h)
        print(f"Уменьшено: {w}x{h} -> {new_w}x{new_h}")
        return resized

    @time_it
    def _download_image(self, url: str, filepath: str) -> bool:
        try:
            response = requests.get(url, stream=True, timeout=self._timeout)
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

    @time_it
    def download_random_artwork(self) -> Optional[Artwork]:
        """
        Выбирает случайную картину, скачивает, уменьшает и возвращает
        соответствующий подкласс Artwork (ColorArtwork или GrayscaleArtwork).
        """
        if not self._object_ids:
            self._load_csv_object_ids()

        for attempt in range(self._max_attempts):
            obj_id = random.choice(self._object_ids)
            print(f"Попытка {attempt + 1}: Object ID {obj_id}")

            api_url = f"{self._api_base}/{obj_id}"
            try:
                resp = requests.get(api_url, timeout=self._timeout)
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

            base = str(obj_id)
            json_path = os.path.join(self._paintings_dir, base + ".json")
            orig_path = os.path.join(self._paintings_dir, base + "_orig.jpg")
            resized_path = os.path.join(self._paintings_dir, base + ".jpg")

            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"Метаданные сохранены: {json_path}")

            if not self._download_image(image_url, orig_path):
                print("Не удалось скачать, пробуем другой...")
                continue

            img = cv2.imread(orig_path)
            if img is None:
                print("Ошибка чтения скачанного файла")
                continue

            img_resized = self._resize_image(img)
            cv2.imwrite(resized_path, img_resized)
            print(f"Уменьшенное изображение сохранено: {resized_path}")
            os.remove(orig_path)
            print("Оригинал удалён.")

            if len(img_resized.shape) == 3 and img_resized.shape[2] == 3:
                return ColorArtwork(img_resized, data)
            else:
                return GrayscaleArtwork(img_resized, data)

        print(f"Не удалось найти подходящее изображение после {self._max_attempts} попыток.")
        return None

    @time_it
    def process_and_save(self, artwork: Artwork) -> None:
        """
        Применяет все операции обработки к переданному Artwork и сохраняет результаты.
        Демонстрирует полиморфизм: вызовы методов зависят от реального типа объекта.
        """
        base = str(artwork.metadata.get('objectID', 'unknown'))
        out = self._paintings_dir

        print("\nОбработка")

        print("1. Grayscale")
        gray = artwork.to_grayscale()
        cv2.imwrite(os.path.join(out, f"{base}_gray.jpg"), gray.image)

        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        print("2. Convolution (sharpening)")
        conv = artwork.apply_convolution(kernel)
        cv2.imwrite(os.path.join(out, f"{base}_conv.jpg"), conv.image)

        print("3. Gaussian blur")
        blur = artwork.gaussian_blur(size=5, sigma=1.0)
        cv2.imwrite(os.path.join(out, f"{base}_blur.jpg"), blur.image)

        print("4. Sobel edge detection")
        sobel = artwork.sobel()
        cv2.imwrite(os.path.join(out, f"{base}_sobel.jpg"), sobel.image)

        gamma_val = 0.4
        print(f"5. Gamma correction (gamma={gamma_val})")
        gamma = artwork.gamma_correction(gamma_val)
        cv2.imwrite(os.path.join(out, f"{base}_gamma.jpg"), gamma.image)

        print(f"\nОбработка завершена. Результаты сохранены в {out}")



processor = ImageProcessor()
#print(processor.download_random_artwork())
artwork = processor.download_random_artwork()
if artwork:
    print(artwork)
    processor.process_and_save(artwork)

    artworks = []
    if isinstance(artwork, ColorArtwork):
        gray_art = artwork.to_grayscale()
        artworks.append(artwork)
        artworks.append(gray_art)
    else:
        artworks.append(artwork)
        artworks.append(artwork.to_grayscale())

    print("\nПолиморфизм")
    for art in artworks:
        result = art.gaussian_blur()
        print(f"{art.__class__.__name__} -> blur shape: {result.shape}")

    print("\nПерегрузка +")
    if isinstance(artwork, ColorArtwork):
        other = artwork.sobel()
    else:
        other = artwork.sobel()

    sum_art = artwork + other

    sum_path = os.path.join(processor._paintings_dir, "sum_demo.jpg")
    cv2.imwrite(sum_path, sum_art.image)
    print(f"Результат сложения сохранён: sum_demo.jpg, класс результата: {sum_art.__class__.__name__}")
else:
    print("Не удалось загрузить изображение.")