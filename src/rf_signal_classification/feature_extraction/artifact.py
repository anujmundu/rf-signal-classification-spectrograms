"""Feature artifact data structure.

Defines the strongly-typed FeatureArtifact container representing model-ready extracted features,
tensor shapes, metadata, and extraction history.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from rf_signal_classification.core import MetadataDict, ShapeTuple


@dataclass(frozen=True)
class FeatureArtifact:
    """Strongly-typed container for extracted signal features.

    Attributes:
        feature_type: Identifier string for feature type (e.g. 'raw_iq', 'fft', 'stft', 'spectrogram').
        tensor: Extracted feature array or tensor object.
        tensor_shape: Shape tuple of the extracted feature tensor.
        dtype: Data type string descriptor (e.g. 'float32', 'complex64').
        labels: Optional label tensor or index.
        snrs: Optional SNR value or tensor.
        metadata: Copy of sample metadata merged with extraction settings.
        extraction_history: List of extraction steps applied.
    """

    feature_type: str
    tensor: Any
    tensor_shape: ShapeTuple
    dtype: str
    labels: Optional[Any] = None
    snrs: Optional[Any] = None
    metadata: MetadataDict = field(default_factory=dict)
    extraction_history: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize feature artifact metadata to a dictionary."""
        d = asdict(self)
        # Exclude raw tensor arrays from dictionary representation for clean serialization
        d.pop("tensor", None)
        d["tensor_shape"] = list(self.tensor_shape)
        return d


__all__ = ["FeatureArtifact"]
