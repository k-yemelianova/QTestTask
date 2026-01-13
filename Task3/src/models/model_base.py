from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class DigitClassificationInterface(ABC):
    NUM_CLASSES = 10
    RANDOM_SEED = 42

    @abstractmethod
    def predict(self, x: np.ndarray) -> int:
        raise NotImplementedError

    def train(self, x: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError("Training is not implemented for this model.")
