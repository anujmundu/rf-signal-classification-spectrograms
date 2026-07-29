"""Core type definitions and type aliases for the RF signal classification framework.

This module defines common type hints, paths, arrays, tensor aliases, and dictionary
structures used across all subsystems to ensure strict static typing.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

# File system path types
PathLike = Union[str, Path]

# General data structures
MetricsDict = Dict[str, Any]
MetadataDict = Dict[str, Any]
ShapeTuple = Tuple[int, ...]

# Signal & Tensor Aliases (Abstracted to avoid strict framework dependencies at core level)
IQArray = Any
FeatureTensor = Any
LabelTensor = Any
SNRTensor = Any

__all__ = [
    "PathLike",
    "MetricsDict",
    "MetadataDict",
    "ShapeTuple",
    "IQArray",
    "FeatureTensor",
    "LabelTensor",
    "SNRTensor",
]
