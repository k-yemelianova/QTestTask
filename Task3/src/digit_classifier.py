from __future__ import annotations

import numpy as np

from .models.model_base import DigitClassificationInterface
from .models.cnn_model import TorchCnnDigitClassificationModel
from .models.random_model import RandomDigitClassifier
from .models.rf_model import RandomForestDigitClassifier


class DigitClassifier:
    EXPECTED_INPUT_SHAPE = (28, 28, 1)
    _MODEL_BY_ALGORITHM = {
        "cnn": TorchCnnDigitClassificationModel,
        "rf": RandomForestDigitClassifier,
        "rand": RandomDigitClassifier,
    }
    SUPPORTED_ALGORITHMS = set(_MODEL_BY_ALGORITHM)

    def __init__(self, algorithm: str, **model_kwargs) -> None:
        normalized = algorithm.strip().lower()
        if normalized not in self.SUPPORTED_ALGORITHMS:
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. "
                "Use one of: cnn, rf, rand."
            )
        self._algorithm = normalized
        model_class = self._MODEL_BY_ALGORITHM[normalized]
        self._model: DigitClassificationInterface = model_class(**model_kwargs)

    def train(self, x: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError("Training is not implemented for DigitClassifier.")

    def predict(self, image: np.ndarray) -> int:
        if image.shape != self.EXPECTED_INPUT_SHAPE:
            raise ValueError(f"Expected input image with shape {self.EXPECTED_INPUT_SHAPE}.")

        return self._model.predict(image)
