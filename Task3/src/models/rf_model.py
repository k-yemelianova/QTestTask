from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .model_base import DigitClassificationInterface


class RandomForestDigitClassifier(DigitClassificationInterface):
    MODEL_INPUT_SIZE = 784
    N_ESTIMATORS = 50
    DUMMY_SAMPLES = 200

    def __init__(
        self,
        *,
        random_seed: int = DigitClassificationInterface.RANDOM_SEED,
        n_estimators: int = N_ESTIMATORS,
        dummy_samples: int = DUMMY_SAMPLES,
    ) -> None:
        self._rng = np.random.default_rng(random_seed)
        self._model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_seed,
        )
        self._fit_dummy_model(dummy_samples)

    def predict(self, image: np.ndarray) -> int:
        flat = np.asarray(image, dtype=float).reshape(-1)

        if flat.shape[0] != self.MODEL_INPUT_SIZE:
            raise ValueError(f"RandomForest expects an input of size {self.MODEL_INPUT_SIZE}.")

        return int(self._model.predict([flat])[0])

    def _fit_dummy_model(self, n_samples: int) -> None:
        features = self._rng.normal(0.0, 1.0, size=(n_samples, self.MODEL_INPUT_SIZE))
        labels = self._rng.integers(0, self.NUM_CLASSES, size=n_samples)
        self._model.fit(features, labels)
