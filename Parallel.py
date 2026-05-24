import asyncio
import aiohttp
import aiofiles
import os
import sys
import json
import csv
import random
import time
import logging
import numpy as np
import cv2
from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Artwork(ABC):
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
        obj_id = self._metadata.get('objectID', 'N/A')
        title = self._metadata.get('title', 'Unknown')
        h, w = self._image.shape[:2]
        return f"{self.__class__.__name__}(ID={obj_id}, title='{title}', size={w}x{h})"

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
    def apply_slow_convolution(self, kernel: np.ndarray) -> 'Artwork':
        pass

    @abstractmethod
    def gamma_correction(self, gamma: float = 1.5) -> 'Artwork':
        pass


class ColorArtwork(Artwork):
    def __init__(self, image: np.ndarray, metadata: Dict[str, Any]):
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("ColorArtwork требует трёхканальное BGR изображение")
        super().__init__(image, metadata)

    def to_grayscale(self) -> 'GrayscaleArtwork':
        gray = cv2.cvtColor(self._image, cv2.COLOR_BGR2GRAY)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'grayscale'
        return GrayscaleArtwork(gray, new_meta)

    def apply_convolution(self, kernel: np.ndarray) -> 'ColorArtwork':
        conv = cv2.filter2D(self._image, -1, kernel)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'convolution'
        return ColorArtwork(conv, new_meta)

    def gaussian_blur(self, size: int = 5, sigma: float = 1.0) -> 'ColorArtwork':
        blurred = cv2.GaussianBlur(self._image, (size, size), sigma)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'gaussian_blur'
        return ColorArtwork(blurred, new_meta)

    def sobel(self) -> 'ColorArtwork':
        gray = cv2.cvtColor(self._image, cv2.COLOR_BGR2GRAY)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(grad_x**2 + grad_y**2)
        mag = np.clip(mag / mag.max() * 255, 0, 255).astype(np.uint8)
        mag_color = cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'sobel'
        return ColorArtwork(mag_color, new_meta)

    @staticmethod
    def _conv2d(channel: np.ndarray, kernel: np.ndarray, clip_output: bool = True) -> np.ndarray:
        h, w = channel.shape
        kh, kw = kernel.shape
        pad_h, pad_w = kh // 2, kw // 2
        padded = np.pad(channel, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
        result = np.zeros((h, w), dtype=np.float32)
        for i in range(h):
            for j in range(w):
                region = padded[i:i+kh, j:j+kw]
                result[i, j] = np.sum(region * kernel)
        if clip_output:
            result = np.clip(result, 0, 255)
            return result.astype(np.uint8)
        return result

    @staticmethod
    def _convolution_manual(img: np.ndarray, kernel: np.ndarray, clip_output: bool = True) -> np.ndarray:
        b = ColorArtwork._conv2d(img[:, :, 0], kernel, clip_output)
        g = ColorArtwork._conv2d(img[:, :, 1], kernel, clip_output)
        r = ColorArtwork._conv2d(img[:, :, 2], kernel, clip_output)
        return np.stack([b, g, r], axis=2)

    def gamma_correction(self, gamma: float = 1.5) -> 'ColorArtwork':
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype(np.uint8)
        corrected = cv2.LUT(self._image, table)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'gamma_correction'
        return ColorArtwork(corrected, new_meta)

    def apply_slow_convolution(self, kernel: np.ndarray) -> 'ColorArtwork':
        logger.info(f"МЕДЛЕННАЯ свёртка начата в процессе PID={os.getpid()}")

        conv_img = self._convolution_manual(self._image, kernel)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'slow_convolution'
        return ColorArtwork(conv_img, new_meta)


class GrayscaleArtwork(Artwork):
    def __init__(self, image: np.ndarray, metadata: Dict[str, Any]):
        if len(image.shape) != 2:
            raise ValueError("GrayscaleArtwork требует двумерное изображение")
        super().__init__(image, metadata)

    def to_grayscale(self) -> 'GrayscaleArtwork':
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'grayscale'
        return GrayscaleArtwork(self._image.copy(), new_meta)

    def apply_convolution(self, kernel: np.ndarray) -> 'GrayscaleArtwork':
        conv = cv2.filter2D(self._image, -1, kernel)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'convolution'
        return GrayscaleArtwork(conv, new_meta)

    def gaussian_blur(self, size: int = 5, sigma: float = 1.0) -> 'GrayscaleArtwork':
        blurred = cv2.GaussianBlur(self._image, (size, size), sigma)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'gaussian_blur'
        return GrayscaleArtwork(blurred, new_meta)

    def sobel(self) -> 'GrayscaleArtwork':
        grad_x = cv2.Sobel(self._image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(self._image, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(grad_x**2 + grad_y**2)
        mag = np.clip(mag / mag.max() * 255, 0, 255).astype(np.uint8)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'sobel'
        return GrayscaleArtwork(mag, new_meta)

    def gamma_correction(self, gamma: float = 1.5) -> 'GrayscaleArtwork':
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype(np.uint8)
        corrected = cv2.LUT(self._image, table)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'gamma_correction'
        return GrayscaleArtwork(corrected, new_meta)

    def apply_slow_convolution(self, kernel: np.ndarray) -> 'GrayscaleArtwork':
        logger.info(f"МЕДЛЕННАЯ свёртка начата в процессе PID={os.getpid()}")

        conv_img = ColorArtwork._conv2d(self._image, kernel, clip_output=True)
        new_meta = self._metadata.copy()
        new_meta['operation'] = 'slow_convolution'
        return GrayscaleArtwork(conv_img, new_meta)


def parallel_convolution(artwork: Artwork, kernel: np.ndarray) -> Artwork:
    """
    Выполняет свёртку в отдельном процессе.
    Принимает объект Artwork и возвращает новый Artwork.
    """
    logger.info(f"Свертка начата в процессе PID={os.getpid()}")
    return artwork.apply_slow_convolution(kernel)


@dataclass
class ImageTask:
    index: int
    object_id: str
    url: str
    metadata: Dict[str, Any]


class AsyncArtworkProcessor:
    def __init__(
        self,
        num_images: int,
        csv_file: str = "MetObjects.csv",
        output_dir: str = "lab4_artwork_output",
        api_base: str = "https://collectionapi.metmuseum.org/public/collection/v1/objects",
        max_attempts: int = 60,
        timeout: int = 1000,
        max_dimension: int = 800,
        process_pool_executor: Optional[ProcessPoolExecutor] = None
    ):
        self.num_images = num_images
        self.csv_file = csv_file
        self.output_dir = output_dir
        self.api_base = api_base
        self.max_attempts = max_attempts
        self.timeout = timeout
        self.max_dimension = max_dimension
        self.object_ids: List[str] = []
        self.tasks: List[ImageTask] = []
        self.executor = process_pool_executor or ProcessPoolExecutor()
        os.makedirs(self.output_dir, exist_ok=True)

    def _load_painting_ids(self) -> None:
        if not os.path.isfile(self.csv_file):
            raise FileNotFoundError(f"CSV файл не найден: {self.csv_file}")
        logger.info("Чтение CSV файла...")
        with open(self.csv_file, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            self.object_ids = [
                row['Object ID'] for row in reader
                if row.get('Classification') == 'Paintings'
            ]
        if not self.object_ids:
            raise ValueError("В CSV нет картин (Classification = 'Paintings').")
        logger.info(f"Найдено {len(self.object_ids)} картин.")

    async def _fetch_json(self, session: aiohttp.ClientSession, url: str) -> Optional[Dict]:
        try:
            async with session.get(url, timeout=self.timeout) as resp:
                if resp.status == 200:
                    return await resp.json()
                logger.warning(f"HTTP {resp.status} для {url}")
        except Exception as e:
            logger.warning(f"Ошибка при запросе {url}: {e}")
        return None

    async def _download_file(self, session: aiohttp.ClientSession, url: str, path: str) -> bool:
        try:
            async with session.get(url, timeout=self.timeout) as resp:
                if resp.status == 200:
                    async with aiofiles.open(path, 'wb') as f:
                        async for chunk in resp.content.iter_chunked(8192):
                            await f.write(chunk)
                    return True
                else:
                    logger.warning(f"Ошибка скачивания {url}: HTTP {resp.status}")
        except Exception as e:
            logger.warning(f"Ошибка при скачивании {url}: {e}")
        return False

    @staticmethod
    def _resize_image(image: np.ndarray, max_dim: int) -> np.ndarray:
        h, w = image.shape[:2]
        if max(h, w) <= max_dim:
            return image
        if h > w:
            new_h = max_dim
            new_w = int(w * max_dim / h)
        else:
            new_w = max_dim
            new_h = int(h * max_dim / w)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    async def _process_single_image(self, session: aiohttp.ClientSession, task: ImageTask) -> bool:
        idx = task.index
        obj_id = task.object_id
        url = task.url

        logger.info(f"Скачивание изображения {idx} начато (ID={obj_id})")
        orig_filename = f"{idx}_{obj_id}_original.jpg"
        orig_path = os.path.join(self.output_dir, orig_filename)

        success = await self._download_file(session, url, orig_path)
        if not success:
            logger.error(f"Не удалось скачать изображение {idx} (ID={obj_id})")
            return False
        logger.info(f"Скачивание изображения {idx} завершено")

        loop = asyncio.get_running_loop()
        image = await loop.run_in_executor(None, cv2.imread, orig_path)
        if image is None:
            logger.error(f"Не удалось прочитать изображение {idx}")
            return False

        image = await loop.run_in_executor(None, self._resize_image, image, self.max_dimension)
        await loop.run_in_executor(None, cv2.imwrite, orig_path, image)

        if len(image.shape) == 3:
            artwork = ColorArtwork(image, task.metadata)
        else:
            artwork = GrayscaleArtwork(image, task.metadata)

        logger.info(f"Создан объект: {artwork}")


        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        logger.info(f"Свертка для изображения {idx} начата")
        conv_artwork = await loop.run_in_executor(
            self.executor, parallel_convolution, artwork, kernel
        )
        processed_path = os.path.join(self.output_dir, f"{idx}_{obj_id}_processed.jpg")
        await loop.run_in_executor(None, cv2.imwrite, processed_path, conv_artwork.image)
        logger.info(f"Свертка завершена, сохранено: {processed_filename(conv_artwork)}")

        gray = artwork.to_grayscale()
        gray_path = os.path.join(self.output_dir, f"{idx}_{obj_id}_grayscale.jpg")
        await loop.run_in_executor(None, cv2.imwrite, gray_path, gray.image)

        blur = artwork.gaussian_blur()
        blur_path = os.path.join(self.output_dir, f"{idx}_{obj_id}_blur.jpg")
        await loop.run_in_executor(None, cv2.imwrite, blur_path, blur.image)

        sobel = artwork.sobel()
        sobel_path = os.path.join(self.output_dir, f"{idx}_{obj_id}_sobel.jpg")
        await loop.run_in_executor(None, cv2.imwrite, sobel_path, sobel.image)

        gamma = artwork.gamma_correction(gamma=0.5)
        gamma_path = os.path.join(self.output_dir, f"{idx}_{obj_id}_gamma.jpg")
        await loop.run_in_executor(None, cv2.imwrite, gamma_path, gamma.image)

        meta_path = os.path.join(self.output_dir, f"{idx}_{obj_id}_metadata.json")
        async with aiofiles.open(meta_path, 'w', encoding='utf-8') as f:
            await f.write(json.dumps(task.metadata, indent=2, ensure_ascii=False))

        logger.info(f"Обработка изображения {idx} полностью завершена")
        return True

    async def _prepare_tasks(self) -> None:
        if not self.object_ids:
            self._load_painting_ids()

        available_ids = self.object_ids.copy()
        random.shuffle(available_ids)

        connector = aiohttp.TCPConnector(limit=10)
        async with aiohttp.ClientSession(connector=connector) as session:
            index = 1
            attempts = 0
            while index <= self.num_images and attempts < self.max_attempts and available_ids:
                obj_id = available_ids.pop()
                attempts += 1

                logger.info(f"Попытка {attempts}: получение данных для ID={obj_id}")
                api_url = f"{self.api_base}/{obj_id}"
                data = await self._fetch_json(session, api_url)
                if not data:
                    continue

                image_url = data.get('primaryImage')
                if not image_url:
                    logger.info(f"У объекта {obj_id} нет primaryImage")
                    continue

                task = ImageTask(index=index, object_id=obj_id, url=image_url, metadata=data)
                self.tasks.append(task)
                logger.info(f"Задание {index} создано: ID={obj_id}")
                index += 1
                attempts = 0

        if len(self.tasks) < self.num_images:
            logger.warning(f"Удалось подготовить только {len(self.tasks)} из {self.num_images} заданий")

    async def run(self) -> None:
        start_time = time.perf_counter()
        logger.info(f"Запуск обработки {self.num_images} изображений")
        await self._prepare_tasks()

        if not self.tasks:
            logger.error("Нет заданий для обработки")
            return

        connector = aiohttp.TCPConnector(limit=10)
        async with aiohttp.ClientSession(connector=connector) as session:
            tasks = [self._process_single_image(session, task) for task in self.tasks]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        successful = sum(1 for r in results if r is True)
        logger.info(f"Обработка завершена: успешно {successful} из {len(self.tasks)}")
        elapsed = time.perf_counter() - start_time
        logger.info(f"Общее время выполнения: {elapsed:.2f} секунд")

    def shutdown(self):
        self.executor.shutdown(wait=True)


def processed_filename(artwork: Artwork) -> str:
    return f"{artwork.metadata.get('objectID', 'unknown')}_processed.jpg"


def main():
    if len(sys.argv) != 2:
        print("Использование: python Parallel_with_Artwork.py <количество_изображений>")
        sys.exit(1)

    try:
        num_images = int(sys.argv[1])
        if num_images <= 0:
            raise ValueError
    except ValueError:
        print("Количество изображений должно быть положительным целым числом")
        sys.exit(1)

    output_dir = f"lab4_artwork_{int(time.time())}"

    with ProcessPoolExecutor(max_workers=num_images) as executor:
        processor = AsyncArtworkProcessor(
            num_images=num_images,
            output_dir=output_dir,
            process_pool_executor=executor
        )
        asyncio.run(processor.run())
        processor.shutdown()


if __name__ == "__main__":
    main()