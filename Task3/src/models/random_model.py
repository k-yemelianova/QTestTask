from __future__ import annotations

import numpy as np

from .model_base import DigitClassificationInterface


class RandomDigitClassifier(DigitClassificationInterface):
    RANDOM_CROP_SIZE = 10

    def __init__(self, *, random_seed: int = DigitClassificationInterface.RANDOM_SEED) -> None:
        self._rng = np.random.default_rng(random_seed)

    def predict(self, image: np.ndarray) -> int:
        crop = RandomDigitClassifier._center_crop(image, self.RANDOM_CROP_SIZE)
        return int(self._rng.integers(0, self.NUM_CLASSES))

    @staticmethod
    def _center_crop(image: np.ndarray, size: int) -> np.ndarray:
        height, width = image.shape[0:2]
        if size > height or size > width:
            raise ValueError("Crop size must be smaller than the input image.")
        start_row = (height - size) // 2
        start_col = (width - size) // 2
        return image[start_row : start_row + size, start_col : start_col + size]
