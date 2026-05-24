import asyncio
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
from typing import Dict, Any, Optional
from dataclasses import dataclass

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


@dataclass
class ImageData:
    index: int
    object_id: str
    url: str
    metadata: Dict[str, Any]
    image: Optional[np.ndarray] = None
    processed: Optional[np.ndarray] = None


def apply_convolution(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    import os
    logger.info(f"Свертка начата в процессе PID={os.getpid()}")
    if len(image.shape) == 3:
        channels = cv2.split(image)
        conv_channels = [cv2.filter2D(ch, -1, kernel) for ch in channels]
        return cv2.merge(conv_channels)
    else:
        return cv2.filter2D(image, -1, kernel)


class ImagePipeline:
    def __init__(
        self,
        num_images: int,
        csv_file: str = "MetObjects.csv",
        output_dir: str = "pipeline_output",
        api_base: str = "https://collectionapi.metmuseum.org/public/collection/v1/objects",
        max_attempts: int = 30,
        timeout: int = 30,
        max_dimension: int = 800,
        process_pool_executor: Optional[ProcessPoolExecutor] = None,
        download_workers: int = 3,
        process_workers: int = 2,
        save_workers: int = 2
    ):
        self.num_images = num_images
        self.csv_file = csv_file
        self.output_dir = output_dir
        self.api_base = api_base
        self.max_attempts = max_attempts
        self.timeout = timeout
        self.max_dimension = max_dimension
        self.executor = process_pool_executor or ProcessPoolExecutor()
        self.object_ids: list[str] = []

        # Количество воркеров для каждого этапа
        self.download_workers = download_workers
        self.process_workers = process_workers
        self.save_workers = save_workers

        # Очереди для связи этапов
        self.url_queue = asyncio.Queue(maxsize=10)
        self.download_queue = asyncio.Queue(maxsize=10)
        self.process_queue = asyncio.Queue(maxsize=10)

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

    # ---------------------- ВОРКЕРЫ ЭТАПОВ ----------------------

    async def url_producer(self) -> None:
        """
        Этап 1: Генерация заданий и помещение их в очередь url_queue.
        """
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
                try:
                    async with session.get(api_url, timeout=self.timeout) as resp:
                        if resp.status != 200:
                            logger.warning(f"HTTP {resp.status} для {api_url}")
                            continue
                        data = await resp.json()
                except Exception as e:
                    logger.warning(f"Ошибка запроса API: {e}")
                    continue

                image_url = data.get('primaryImage')
                if not image_url:
                    logger.info(f"У объекта {obj_id} нет primaryImage")
                    continue

                item = ImageData(
                    index=index,
                    object_id=obj_id,
                    url=image_url,
                    metadata=data
                )
                await self.url_queue.put(item)
                logger.info(f"URL готов: {index} (ID={obj_id})")
                index += 1
                attempts = 0

        # Сигнал завершения для downstream воркеров
        for _ in range(self.download_workers):
            await self.url_queue.put(None)

    async def download_worker(self) -> None:
        """
        Этап 2: Скачивание изображений.
        Читает из url_queue, скачивает, ресайзит и кладёт в download_queue.
        """
        loop = asyncio.get_running_loop()
        connector = aiohttp.TCPConnector(limit=5)
        async with aiohttp.ClientSession(connector=connector) as session:
            while True:
                item = await self.url_queue.get()
                if item is None:  # Сигнал завершения
                    self.url_queue.task_done()
                    break

                logger.info(f"Скачивание изображения {item.index} начато (ID={item.object_id})")
                try:
                    async with session.get(item.url, timeout=self.timeout) as resp:
                        if resp.status != 200:
                            logger.error(f"Ошибка скачивания {item.url}: HTTP {resp.status}")
                            self.url_queue.task_done()
                            continue
                        content = await resp.read()
                except Exception as e:
                    logger.error(f"Ошибка при скачивании {item.url}: {e}")
                    self.url_queue.task_done()
                    continue

                # Декодирование и ресайз в отдельном потоке
                image = await loop.run_in_executor(
                    None, cv2.imdecode, np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR
                )
                if image is None:
                    logger.error(f"Не удалось декодировать изображение {item.index}")
                    self.url_queue.task_done()
                    continue

                image = await loop.run_in_executor(
                    None, self._resize_image, image, self.max_dimension
                )
                item.image = image
                logger.info(f"Скачивание изображения {item.index} завершено")

                await self.download_queue.put(item)
                self.url_queue.task_done()

        # Передаём сигнал завершения дальше
        await self.download_queue.put(None)

    async def process_worker(self) -> None:
        """
        Этап 3: Параллельная обработка свёрткой.
        Читает из download_queue, применяет свёртку в процессе и кладёт в process_queue.
        """
        loop = asyncio.get_running_loop()
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)

        while True:
            item = await self.download_queue.get()
            if item is None:
                self.download_queue.task_done()
                break

            logger.info(f"Свертка для изображения {item.index} начата")
            processed = await loop.run_in_executor(
                self.executor, apply_convolution, item.image, kernel
            )
            item.processed = processed
            logger.info(f"Свертка для изображения {item.index} завершена")

            await self.process_queue.put(item)
            self.download_queue.task_done()

        await self.process_queue.put(None)

    async def save_worker(self) -> None:
        """
        Этап 4: Сохранение результатов.
        Читает из process_queue, сохраняет файлы.
        """
        loop = asyncio.get_running_loop()
        while True:
            item = await self.process_queue.get()
            if item is None:
                self.process_queue.task_done()
                break

            idx = item.index
            obj_id = item.object_id

            orig_path = os.path.join(self.output_dir, f"{idx}_{obj_id}_original.jpg")
            proc_path = os.path.join(self.output_dir, f"{idx}_{obj_id}_processed.jpg")
            meta_path = os.path.join(self.output_dir, f"{idx}_{obj_id}_metadata.json")

            await loop.run_in_executor(None, cv2.imwrite, orig_path, item.image)
            await loop.run_in_executor(None, cv2.imwrite, proc_path, item.processed)

            async with aiofiles.open(meta_path, 'w', encoding='utf-8') as f:
                await f.write(json.dumps(item.metadata, indent=2, ensure_ascii=False))

            logger.info(f"Сохранение изображения {idx} завершено")
            self.process_queue.task_done()

    async def run(self) -> None:
        start_time = time.perf_counter()
        logger.info(f"Запуск пайплайна для {self.num_images} изображений")

        # Запускаем продюсера URL
        producer_task = asyncio.create_task(self.url_producer())

        # Запускаем воркеров для каждого этапа
        download_tasks = [
            asyncio.create_task(self.download_worker())
            for _ in range(self.download_workers)
        ]
        process_tasks = [
            asyncio.create_task(self.process_worker())
            for _ in range(self.process_workers)
        ]
        save_tasks = [
            asyncio.create_task(self.save_worker())
            for _ in range(self.save_workers)
        ]

        # Ждём завершения продюсера
        await producer_task

        # Ждём завершения всех воркеров (они остановятся по сигналам None)
        await asyncio.gather(*download_tasks)
        await asyncio.gather(*process_tasks)
        await asyncio.gather(*save_tasks)

        elapsed = time.perf_counter() - start_time
        logger.info(f"Пайплайн завершён за {elapsed:.2f} секунд")

    def shutdown(self):
        self.executor.shutdown(wait=True)


def main():
    if len(sys.argv) != 2:
        print("Использование: python pipeline_fixed.py <количество_изображений>")
        sys.exit(1)

    try:
        num_images = int(sys.argv[1])
        if num_images <= 0:
            raise ValueError
    except ValueError:
        print("Количество изображений должно быть положительным целым числом")
        sys.exit(1)

    output_dir = f"pipeline_output_{int(time.time())}"

    with ProcessPoolExecutor(max_workers=num_images) as executor:
        pipeline = ImagePipeline(
            num_images=num_images,
            output_dir=output_dir,
            process_pool_executor=executor,
            download_workers=3,
            process_workers=2,
            save_workers=2
        )
        asyncio.run(pipeline.run())
        pipeline.shutdown()


if __name__ == "__main__":
    main()