"""Base feature extractor abstract class.

Defines the abstract extraction contract consuming SampleBatch objects and producing
FeatureArtifact objects while preserving metadata and recording extraction history.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

from rf_signal_classification.core import SampleBatch, TransformationError
from rf_signal_classification.feature_extraction.artifact import FeatureArtifact


class BaseFeatureExtractor(ABC):
    """Abstract base class for all feature extraction components."""

    @property
    @abstractmethod
    def feature_type(self) -> str:
        """Return feature type identifier string (e.g. 'raw_iq', 'fft', 'stft', 'spectrogram')."""
        pass

    def extract(self, batch: Any) -> FeatureArtifact:
        """Extract model-ready feature artifact from input SampleBatch or tensor.

        Args:
            batch: Input SampleBatch object or signal tensor.

        Returns:
            FeatureArtifact containing extracted feature tensor and metadata.

        Raises:
            TransformationError: If feature extraction fails.
        """
        if isinstance(batch, SampleBatch):
            input_batch = batch
        elif hasattr(batch, "shape"):
            input_batch = SampleBatch(signals=batch)
        else:
            raise TransformationError(f"Unsupported input type for feature extractor: {type(batch)}")

        metadata_copy = dict(input_batch.metadata)
        history = list(metadata_copy.get("extraction_history", []))

        feature_tensor, updated_metadata = self._extract_features(input_batch.signals, metadata_copy)

        history.append(self.__class__.__name__)
        updated_metadata["extraction_history"] = history
        updated_metadata["feature_type"] = self.feature_type

        dtype_str = str(getattr(feature_tensor, "dtype", type(feature_tensor)))
        tensor_shape = tuple(getattr(feature_tensor, "shape", ()))

        return FeatureArtifact(
            feature_type=self.feature_type,
            tensor=feature_tensor,
            tensor_shape=tensor_shape,
            dtype=dtype_str,
            labels=input_batch.labels,
            snrs=input_batch.snrs,
            metadata=updated_metadata,
            extraction_history=history,
        )

    @abstractmethod
    def _extract_features(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """Subclasses implement specific feature extraction algorithm.

        Args:
            signals: Input preprocessed signal array or tensor.
            metadata: Mutable sample metadata dictionary.

        Returns:
            Tuple of (extracted_feature_tensor, updated_metadata).

        Raises:
            TransformationError: If extraction fails.
        """
        pass


__all__ = ["BaseFeatureExtractor"]
