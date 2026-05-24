import unittest
import numpy as np
import os
import tempfile
import json
import asyncio
from unittest.mock import MagicMock, patch, AsyncMock
from metetl.images.models import ColorArtwork, GrayscaleArtwork


class TestArtwork(unittest.TestCase):
    def setUp(self):
        self.meta = {'objectID': 123, 'title': 'Test'}
        self.img_color = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        self.img_gray = np.random.randint(0, 255, (100, 100), dtype=np.uint8)

    def test_color_to_grayscale(self):
        """Тест 1: Преобразование цветного в grayscale"""
        artwork = ColorArtwork(self.img_color, self.meta)
        gray = artwork.to_grayscale()
        self.assertIsInstance(gray, GrayscaleArtwork)
        self.assertEqual(gray.shape, (100, 100))

    def test_convolution_output_shape(self):
        """Тест 2: Свёртка сохраняет размер"""
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        artwork = ColorArtwork(self.img_color, self.meta)
        conv = artwork.apply_convolution(kernel)
        self.assertEqual(conv.shape, (100, 100, 3))
        self.assertIsInstance(conv, ColorArtwork)

    def test_slow_convolution_pid(self):
        """Тест 3: Медленная свёртка работает"""
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        artwork = ColorArtwork(self.img_color, self.meta)
        result = artwork.apply_slow_convolution(kernel)
        self.assertEqual(result.shape, (100, 100, 3))

    def test_grayscale_convolution(self):
        """Тест 4: Свёртка для grayscale"""
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        artwork = GrayscaleArtwork(self.img_gray, self.meta)
        conv = artwork.apply_convolution(kernel)
        self.assertEqual(conv.shape, (100, 100))
        self.assertIsInstance(conv, GrayscaleArtwork)


class TestImageProcessorIntegration(unittest.TestCase):
    """Интеграционный тест с Mock-объектом Artwork"""

    def test_process_with_mock_artwork(self):
        """Тест 5: Интеграция ImageProcessor с Mock-объектом"""
        from metetl.images.models import ColorArtwork

        mock_image = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        mock_metadata = {'objectID': 999, 'title': 'Mock Painting'}

        artwork = ColorArtwork(mock_image, mock_metadata)

        gray = artwork.to_grayscale()
        self.assertEqual(gray.shape, (50, 50))

        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        conv = artwork.apply_convolution(kernel)
        self.assertEqual(conv.shape, (50, 50, 3))

        blur = artwork.gaussian_blur()
        self.assertEqual(blur.shape, (50, 50, 3))

        sobel = artwork.sobel()
        self.assertEqual(sobel.shape[:2], (50, 50))

        gamma = artwork.gamma_correction(0.5)
        self.assertEqual(gamma.shape, (50, 50, 3))

        self.assertIn('Mock Painting', str(artwork))


if __name__ == '__main__':
    unittest.main()