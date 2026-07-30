"""Validation script for the Deployment Subsystem.

Demonstrates complete deployment lifecycle:
Train Model -> Export Model -> Generate Deployment Package -> Reload Package -> Construct Predictor -> Run Inference -> Compare Predictions.
"""

import sys
from pathlib import Path
import numpy as np
import torch

# Ensure src is in sys.path
sys.path.insert(0, str(Path.cwd() / "src"))

from rf_signal_classification.inspection import DatasetInspector
from rf_signal_classification.dataset import RadioML2016Adapter
from rf_signal_classification.preprocessing import PreprocessingConfig, PreprocessingPipeline
from rf_signal_classification.feature_extraction import FeatureExtractionConfig, FeatureExtractorFactory
from rf_signal_classification.models import ModelConfig, ModelFactory
from rf_signal_classification.training import TrainingConfig, Trainer
from rf_signal_classification.deployment import DeploymentConfig, DeploymentManager


def main():
    print("\n" + "=" * 80)
    print(" DEPLOYMENT SUBSYSTEM END-TO-END VALIDATION")
    print("=" * 80)

    # 1. Ingest Real Sample & Preprocess -> FeatureArtifact
    inspector = DatasetInspector()
    path_2016 = Path("datasets/radioml2016/RML2016.10a_dict.pkl")
    report_2016 = inspector.inspect(path_2016)
    adapter = RadioML2016Adapter(path_2016, report_2016)

    prep_pipeline = PreprocessingPipeline.from_config(PreprocessingConfig(normalization_strategy="zscore"))
    extractor = FeatureExtractorFactory.create(FeatureExtractionConfig(feature_type="spectrogram"))
    sample_feature = extractor.extract(prep_pipeline(adapter[0]))
    adapter.close()

    # 2. Train Model
    m_config = ModelConfig(model_name="cnn", num_classes=11, input_shape=sample_feature.tensor_shape)
    model = ModelFactory.create(m_config)

    t_config = TrainingConfig(epochs=1, batch_size=4, checkpoint_dir="outputs/checkpoints_dep_val")
    trainer = Trainer(model=model, config=t_config)
    _ = trainer.fit([sample_feature] * 4)

    # 3. Baseline Inference BEFORE Export (in eval mode)
    if hasattr(model, "net") and hasattr(model.net, "eval"):
        model.net.eval()
    with torch.no_grad():
        pred_before = model.forward(sample_feature)

    print(f"\n[1] Baseline Inference Before Export:")
    print(f"    Predicted Class: {pred_before.predicted_classes}")
    print(f"    Logits Summary : min={np.min(pred_before.logits):.4f}, max={np.max(pred_before.logits):.4f}")

    # 4. Export Model -> Generate Deployment Package
    d_config = DeploymentConfig(
        export_dir="outputs/deployments_val",
        deployment_format="pytorch",
        package_version="1.0.0",
    )
    artifact = DeploymentManager.export_model(model, d_config)

    print(f"\n[2] Generated Deployment Package:")
    print(artifact.format_summary())

    # 5. Validate Deployment Package Integrity & SHA256 Checksum
    pkg_dir = str(Path(artifact.exported_model_path).parent)
    valid = DeploymentManager.validate_package(pkg_dir)

    print(f"\n[3] Deployment Package Validation:")
    print(f"    Package Directory Path : {pkg_dir}")
    print(f"    SHA256 Checksum Match  : {'PASSED' if valid else 'FAILED'}")

    # 6. Reload Deployment Package & Construct Predictor
    predictor = DeploymentManager.create_predictor(pkg_dir, device="cpu")

    # Verify Evaluation Mode Enabled & Gradients Disabled
    eval_mode_enabled = not predictor.model.net.training
    print(f"    Evaluation Mode Enabled : {'PASSED' if eval_mode_enabled else 'FAILED'}")

    # 7. Run Inference with Predictor
    pred_after = predictor.predict(sample_feature)

    print(f"\n[4] Predictor Inference After Reload:")
    print(f"    Predicted Class: {pred_after.predicted_classes}")
    print(f"    Logits Summary : min={np.min(pred_after.logits):.4f}, max={np.max(pred_after.logits):.4f}")

    # 8. Compare Predictions & Verify Numerical Sanity
    logits_match = np.allclose(pred_before.logits, pred_after.logits, rtol=1e-5, atol=1e-5)
    class_match = (pred_before.predicted_classes == pred_after.predicted_classes)
    no_nan_inf = not (np.isnan(pred_after.logits).any() or np.isinf(pred_after.logits).any())

    print(f"\n" + "=" * 80)
    print(" VERIFICATION RESULTS")
    print("=" * 80)
    print(f"  Identical Logits Before/After Export : {'PASSED' if logits_match else 'FAILED'}")
    print(f"  Identical Predicted Class Match      : {'PASSED' if class_match else 'FAILED'}")
    print(f"  Numerical Sanity (No NaN/Inf)        : {'PASSED' if no_nan_inf else 'FAILED'}")
    print(f"  Metadata Preservation                : {pred_after.metadata}")

    if not (logits_match and class_match and no_nan_inf and valid and eval_mode_enabled):
        raise RuntimeError("Deployment validation checks failed!")

    print("\n" + "=" * 80)
    print(" ALL DEPLOYMENT SUBSYSTEM VALIDATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
