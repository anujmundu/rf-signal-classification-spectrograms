"""Evaluation Package.

Provides read-only model evaluation pipeline orchestration, prediction collection,
delegation to MetricsEngine, and immutable EvaluationReport artifact generation.
"""

from rf_signal_classification.evaluation.artifact import EvaluationReport
from rf_signal_classification.evaluation.base_evaluator import BaseEvaluator
from rf_signal_classification.evaluation.config import EvaluationConfig
from rf_signal_classification.evaluation.engine import EvaluationEngine

__all__ = [
    "EvaluationReport",
    "EvaluationConfig",
    "BaseEvaluator",
    "EvaluationEngine",
]
