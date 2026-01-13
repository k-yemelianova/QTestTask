from __future__ import annotations

import torch
import numpy as np
from torch import nn

from .model_base import DigitClassificationInterface


class _SimpleCnn(nn.Module):
    POOL_DIMS = (2, 3)

    def __init__(self, in_channels: int, num_filters: int, kernel_size: int, output_classes: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=num_filters,
            kernel_size=kernel_size,
            bias=True,
        )
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(num_filters, output_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.relu(x)
        x = x.mean(dim=self.POOL_DIMS)
        return self.classifier(x)


class TorchCnnDigitClassificationModel(DigitClassificationInterface):
    MODEL_INPUT_SHAPE = (28, 28, 1)
    NUM_FILTERS = 4
    KERNEL_SIZE = 3

    def __init__(
        self,
        *,
        random_seed: int = DigitClassificationInterface.RANDOM_SEED,
        num_filters: int = NUM_FILTERS,
        kernel_size: int = KERNEL_SIZE,
    ) -> None:
        self._device = torch.device("cpu")
        self._model = _SimpleCnn(
            in_channels=TorchCnnDigitClassificationModel.MODEL_INPUT_SHAPE[2],
            num_filters=num_filters, 
            kernel_size=kernel_size,
            output_classes=TorchCnnDigitClassificationModel.NUM_CLASSES
        ).to(self._device)
        self._model.eval()
        self._initialize_weights(random_seed)

    def predict(self, image: np.ndarray) -> int:
        if image.shape != self.MODEL_INPUT_SHAPE:
            raise ValueError(f"CNN expects an input of shape {self.MODEL_INPUT_SHAPE}.")

        image = np.asarray(image, np.float32)
        tensor = torch.from_numpy(image)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).contiguous()
        tensor = tensor.to(device=self._device, dtype=torch.float32)

        with torch.no_grad():
            logits = self._model(tensor)

        return int(torch.argmax(logits, dim=1).item())

    def _initialize_weights(self, seed: int) -> None:
        rng_state = torch.random.get_rng_state()
        try:
            torch.manual_seed(seed)
            nn.init.normal_(self._model.conv.weight, mean=0.0, std=0.05)
            nn.init.normal_(self._model.conv.bias, mean=0.0, std=0.01)
            nn.init.normal_(self._model.classifier.weight, mean=0.0, std=0.05)
            nn.init.normal_(self._model.classifier.bias, mean=0.0, std=0.01)
        finally:
            torch.random.set_rng_state(rng_state)
