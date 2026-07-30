"""Preprocessing Subsystem.

Provides signal validation, independent normalization strategies (Identity, MinMax,
ZScore, UnitPower), structural transforms (DType, Transpose, Pad, Crop), and composable
pipelines driven by PreprocessingConfig.
"""

from rf_signal_classification.preprocessing.base_preprocessor import BasePreprocessor
from rf_signal_classification.preprocessing.config import PreprocessingConfig
from rf_signal_classification.preprocessing.normalizers import (
    IdentityNormalizer,
    MinMaxNormalizer,
    NormalizerFactory,
    UnitPowerNormalizer,
    ZScoreNormalizer,
)
from rf_signal_classification.preprocessing.pipeline import PreprocessingPipeline
from rf_signal_classification.preprocessing.transforms import (
    CropTransform,
    DTypeTransform,
    PadTransform,
    TransposeTransform,
)
from rf_signal_classification.preprocessing.validator import SignalValidator

__all__ = [
    "BasePreprocessor",
    "PreprocessingConfig",
    "SignalValidator",
    "IdentityNormalizer",
    "MinMaxNormalizer",
    "ZScoreNormalizer",
    "UnitPowerNormalizer",
    "NormalizerFactory",
    "DTypeTransform",
    "TransposeTransform",
    "PadTransform",
    "CropTransform",
    "PreprocessingPipeline",
]
