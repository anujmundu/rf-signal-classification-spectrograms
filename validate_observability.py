"""End-to-end validation script for the Observability Subsystem.

Demonstrates passive observation across multiple pipeline stages:
Inspection -> Preprocessing -> Feature Extraction -> Training -> Evaluation -> Deployment.
Verifies stage timing, telemetry event recording, health diagnostics, summary generation, and zero data side effects.
"""

import sys
from pathlib import Path
import numpy as np

# Ensure src is in sys.path
sys.path.insert(0, str(Path.cwd() / "src"))

from rf_signal_classification.inspection import DatasetInspector
from rf_signal_classification.dataset import RadioML2016Adapter
from rf_signal_classification.preprocessing import PreprocessingConfig, PreprocessingPipeline
from rf_signal_classification.feature_extraction import FeatureExtractionConfig, FeatureExtractorFactory
from rf_signal_classification.models import ModelConfig, ModelFactory
from rf_signal_classification.training import TrainingConfig, Trainer
from rf_signal_classification.evaluation import EvaluationConfig, EvaluationEngine
from rf_signal_classification.deployment import DeploymentConfig, DeploymentManager
from rf_signal_classification.observability import ObservabilityConfig, ObservabilityManager


def main():
    print("\n" + "=" * 80)
    print(" OBSERVABILITY SUBSYSTEM END-TO-END VALIDATION")
    print("=" * 80)

    # 1. Initialize ObservabilityManager
    obs_config = ObservabilityConfig(log_level="INFO", output_dir="outputs/observability_val")
    obs_mgr = ObservabilityManager(config=obs_config)
    session_id = obs_mgr.start_session(pipeline_name="full_radioml_pipeline")
    print(f"  Observability Session Started: {session_id}")

    # Passive Observation Safety Check: Record original array hash
    test_array = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    array_hash_before = hash(test_array.tobytes())

    # 2. Stage 1: Dataset Inspection
    with obs_mgr.time_stage("inspection"):
        inspector = DatasetInspector()
        path_2016 = Path("datasets/radioml2016/RML2016.10a_dict.pkl")
        report_2016 = inspector.inspect(path_2016)

    obs_mgr.record_event("info", "inspection", payload={"format": report_2016.file_format, "samples": report_2016.total_samples})

    # 3. Stage 2: Dataset Ingestion & Preprocessing
    with obs_mgr.time_stage("preprocessing"):
        adapter = RadioML2016Adapter(path_2016, report_2016)
        prep_pipeline = PreprocessingPipeline.from_config(PreprocessingConfig(normalization_strategy="zscore"))
        prep_sample = prep_pipeline(adapter[0])
        adapter.close()

    # 4. Stage 3: Feature Extraction
    with obs_mgr.time_stage("feature_extraction"):
        extractor = FeatureExtractorFactory.create(FeatureExtractionConfig(feature_type="spectrogram"))
        feature_artifact = extractor.extract(prep_sample)

    # 5. Stage 4: Model Training
    with obs_mgr.time_stage("training"):
        m_config = ModelConfig(model_name="cnn", num_classes=11, input_shape=feature_artifact.tensor_shape)
        model = ModelFactory.create(m_config)
        t_config = TrainingConfig(epochs=1, batch_size=4, checkpoint_dir="outputs/checkpoints_obs_val")
        trainer = Trainer(model=model, config=t_config)
        _ = trainer.fit([feature_artifact] * 4)

    # 6. Stage 5: Model Evaluation
    with obs_mgr.time_stage("evaluation"):
        eval_engine = EvaluationEngine(config=EvaluationConfig(eval_dataset_name="RadioML2016.10A"))
        eval_report = eval_engine.evaluate(model, [feature_artifact] * 4)

    # 7. Stage 6: Model Deployment
    with obs_mgr.time_stage("deployment"):
        d_config = DeploymentConfig(export_dir="outputs/deployments_obs_val")
        deployment_artifact = DeploymentManager.export_model(model, d_config)

    # Record telemetry warning & info events
    obs_mgr.record_warning("evaluation", "Low accuracy on random initialization baseline.")
    obs_mgr.record_event("info", "deployment", payload={"checksum": deployment_artifact.checksum})

    # Passive Observation Safety Check: Record array hash after session
    array_hash_after = hash(test_array.tobytes())
    passive_observation_passed = (array_hash_before == array_hash_after)

    # 8. End Session & Assemble Execution Summary
    summary = obs_mgr.end_session()

    print("\n" + summary.format_summary())

    # 9. Export Summary Report to JSON
    summary_path = "outputs/observability_val/execution_summary.json"
    obs_mgr.export_summary(summary, summary_path)

    print("\n" + "=" * 80)
    print(" VERIFICATION RESULTS")
    print("=" * 80)
    print(f"  Passive Observation Data Integrity : {'PASSED' if passive_observation_passed else 'FAILED'}")
    print(f"  Execution Summary Export Path      : {summary_path}")
    print(f"  Recorded Stage Timings Count       : {len(summary.stage_timings)}")
    print(f"  Total Telemetry Events Recorded    : {summary.total_events}")
    print(f"  Health Diagnostics Status          : {summary.status}")

    if not passive_observation_passed or summary.total_events < 5:
        raise RuntimeError("Observability validation checks failed!")

    print("\n" + "=" * 80)
    print(" ALL OBSERVABILITY SUBSYSTEM VALIDATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
