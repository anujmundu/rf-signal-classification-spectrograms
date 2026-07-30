"""Evaluation Engine for orchestrating read-only model evaluation pipelines.

Executes deterministic, read-only batch inference over FeatureArtifact sequences,
delegates all metric computation to MetricsEngine, and returns immutable EvaluationReport containers.
"""

import logging
from typing import List, Optional, Sequence

import numpy as np
import torch

from rf_signal_classification.core import TransformationError
from rf_signal_classification.evaluation.artifact import EvaluationReport
from rf_signal_classification.evaluation.base_evaluator import BaseEvaluator
from rf_signal_classification.evaluation.config import EvaluationConfig
from rf_signal_classification.feature_extraction import FeatureArtifact
from rf_signal_classification.metrics import MetricsEngine
from rf_signal_classification.models import BaseModel, PredictionArtifact

logger = logging.getLogger(__name__)


class EvaluationEngine(BaseEvaluator):
    """Evaluation Engine orchestrating read-only inference and delegating metrics calculation."""

    def __init__(
        self,
        config: Optional[EvaluationConfig] = None,
        metrics_engine: Optional[MetricsEngine] = None,
    ) -> None:
        """Initialize EvaluationEngine.

        Args:
            config: Optional EvaluationConfig instance.
            metrics_engine: Optional MetricsEngine instance.
        """
        self.config = config if config is not None else EvaluationConfig()
        self.metrics_engine = (
            metrics_engine
            if metrics_engine is not None
            else MetricsEngine(config=self.config.metrics_config)
        )

    def evaluate(self, model: BaseModel, artifacts: Sequence[FeatureArtifact]) -> EvaluationReport:
        """Execute read-only evaluation pipeline and return EvaluationReport.

        Args:
            model: Trained BaseModel instance.
            artifacts: Sequence of FeatureArtifact objects.

        Returns:
            EvaluationReport containing computed metrics and summary.

        Raises:
            TransformationError: If evaluation fails or artifacts sequence is empty.
        """
        if not artifacts:
            raise TransformationError("No FeatureArtifact items provided to EvaluationEngine.evaluate().")

        if not isinstance(model, BaseModel):
            raise TransformationError(f"EvaluationEngine expects BaseModel instance, got {type(model)}")

        try:
            # Set model to evaluation mode (read-only)
            if hasattr(model, "net") and hasattr(model.net, "eval"):
                model.net.eval()

            all_logits: List[np.ndarray] = []
            all_probs: List[np.ndarray] = []
            all_preds: List[Any] = []
            all_targets: List[Any] = []
            all_snrs: List[Any] = []

            n_samples = len(artifacts)
            batch_size = min(self.config.batch_size, n_samples)

            # Disable gradient computation for read-only inference
            with torch.no_grad():
                for step_start in range(0, n_samples, batch_size):
                    batch_items = artifacts[step_start : step_start + batch_size]

                    for item in batch_items:
                        pred_art = model.forward(item)
                        all_logits.append(pred_art.logits)
                        all_probs.append(pred_art.probabilities)
                        all_preds.append(pred_art.predicted_classes)
                        all_targets.append(pred_art.targets)
                        all_snrs.append(pred_art.snrs)

            # Consolidate batch predictions into a single PredictionArtifact
            consolidated_prediction = PredictionArtifact(
                logits=np.array(all_logits),
                probabilities=np.array(all_probs),
                predicted_classes=np.array(all_preds),
                targets=np.array(all_targets),
                snrs=np.array(all_snrs),
                metadata={
                    "model_name": model.config.model_name,
                    "dataset_name": self.config.eval_dataset_name,
                    "sample_count": n_samples,
                },
            )

            # Delegate metric computation to MetricsEngine
            metrics_artifact = self.metrics_engine.compute(consolidated_prediction)

            # Assemble immutable EvaluationReport
            merged_metadata = dict(metrics_artifact.metadata)
            merged_metadata.update(self.config.metadata)

            return EvaluationReport(
                model_name=model.config.model_name,
                dataset_name=self.config.eval_dataset_name,
                total_samples=n_samples,
                metrics=metrics_artifact.metrics,
                confusion_matrix=metrics_artifact.confusion_matrix,
                per_class_accuracy=metrics_artifact.per_class_accuracy,
                metadata=merged_metadata,
            )

        except Exception as e:
            if isinstance(e, TransformationError):
                raise
            raise TransformationError(f"EvaluationEngine execution failed: {str(e)}") from e


__all__ = ["EvaluationEngine"]
