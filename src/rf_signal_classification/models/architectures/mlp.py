"""Multi-Layer Perceptron (MLP) architecture implementation.

Provides a fully-connected feedforward neural network model registered in ModelRegistry.
"""

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from rf_signal_classification.core import TransformationError
from rf_signal_classification.models.base_model import BaseModel
from rf_signal_classification.models.config import ModelConfig
from rf_signal_classification.models.registry import ModelRegistry

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@ModelRegistry.register_model("mlp")
class MLPModel(BaseModel):
    """Multi-Layer Perceptron (MLP) classification model."""

    def __init__(self, config: ModelConfig) -> None:
        """Initialize MLPModel.

        Args:
            config: ModelConfig instance.
        """
        super().__init__(config)

        # Compute total flattened input features
        self.input_features = int(np.prod(config.input_shape))

        if HAS_TORCH:
            layers: List[nn.Module] = []
            layers.append(nn.Flatten(start_dim=1 if len(config.input_shape) > 0 else 0))

            in_dim = self.input_features
            for h_dim in config.hidden_dims:
                layers.append(nn.Linear(in_dim, h_dim))

                if config.activation.lower() == "relu":
                    layers.append(nn.ReLU())
                elif config.activation.lower() == "gelu":
                    layers.append(nn.GELU())
                elif config.activation.lower() == "tanh":
                    layers.append(nn.Tanh())
                elif config.activation.lower() == "leaky_relu":
                    layers.append(nn.LeakyReLU(0.2))

                if config.dropout_rate > 0.0:
                    layers.append(nn.Dropout(p=config.dropout_rate))

                in_dim = h_dim

            layers.append(nn.Linear(in_dim, config.num_classes))
            self.net = nn.Sequential(*layers)
            self.net.eval()
        else:
            # Deterministic NumPy fallback weights initialization
            rng = np.random.RandomState(42)
            self.weights: List[np.ndarray] = []
            self.biases: List[np.ndarray] = []

            in_dim = self.input_features
            for h_dim in config.hidden_dims:
                std = math.sqrt(2.0 / in_dim)
                self.weights.append(rng.randn(in_dim, h_dim) * std)
                self.biases.append(np.zeros(h_dim, dtype=np.float32))
                in_dim = h_dim

            std = math.sqrt(2.0 / in_dim)
            self.weights.append(rng.randn(in_dim, config.num_classes) * std)
            self.biases.append(np.zeros(config.num_classes, dtype=np.float32))

    def _forward_tensor(self, tensor: Any) -> Any:
        try:
            arr = np.asarray(tensor, dtype=np.float32)

            # Check batch vs single sample
            is_single_sample = False
            if arr.shape == self.config.input_shape:
                is_single_sample = True
                arr = np.expand_dims(arr, axis=0)
            elif arr.shape[1:] == self.config.input_shape:
                pass
            else:
                # Try flattening to match input_features
                if arr.size % self.input_features == 0:
                    batch_size = arr.size // self.input_features
                    arr = arr.reshape((batch_size,) + self.config.input_shape)
                else:
                    raise TransformationError(
                        f"Input tensor shape {arr.shape} incompatible with MLP input_shape {self.config.input_shape}"
                    )

            if HAS_TORCH:
                with torch.no_grad():
                    t_in = torch.from_numpy(arr)
                    logits_t = self.net(t_in)
                    logits = logits_t.cpu().numpy()
            else:
                # NumPy forward pass
                batch_size = arr.shape[0]
                flat_arr = arr.reshape(batch_size, -1)
                curr = flat_arr

                for i in range(len(self.weights) - 1):
                    curr = np.dot(curr, self.weights[i]) + self.biases[i]
                    if self.config.activation.lower() == "relu":
                        curr = np.maximum(0, curr)
                    elif self.config.activation.lower() == "tanh":
                        curr = np.tanh(curr)

                logits = np.dot(curr, self.weights[-1]) + self.biases[-1]

            if is_single_sample:
                logits = np.squeeze(logits, axis=0)

            return logits
        except Exception as e:
            if isinstance(e, TransformationError):
                raise
            raise TransformationError(f"MLPModel forward pass failed: {str(e)}") from e


__all__ = ["MLPModel"]
