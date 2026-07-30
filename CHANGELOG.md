# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-07-30

### Added
- **Core Package (`src/rf_signal_classification/core/`)**: Domain interfaces (`IDatasetInspector`, `IDatasetAdapter`, `IPreprocessTransform`, `IFeatureExtractor`, `IModelRegistry`), strongly-typed immutable dataclasses (`SampleBatch`, `InspectionReport`, `EvaluationReport`, `BenchmarkReport`), custom exception hierarchy (`RFClassificationError`, `DatasetCorruptError`, `ConfigurationError`, `TransformationError`), and strict shape validation utilities.
- **Dataset Inspection Package (`src/rf_signal_classification/inspection/`)**: Automatic format detection and non-loading inspection for RadioML 2016.10A (`.pkl`) and RadioML 2018.01A (`.hdf5`) datasets. Calculates dataset tensor shapes, sample counts, SNR ranges, modulation classes, and memory footprint without loading full datasets into memory.
- **Dataset Adapter Package (`src/rf_signal_classification/dataset/`)**: Common dataset adapter interface (`BaseDatasetAdapter`, `RadioML2016Adapter`, `RadioML2018Adapter`), lazy zero-copy sample indexing, deterministic train/val/test data splitters (`DataSplitter`), and index persistence (`DatasetIndex`).
- **Preprocessing Package (`src/rf_signal_classification/preprocessing/`)**: Modular signal validation (`SignalValidator`), power & Z-score normalizers (`IdentityNormalizer`, `MinMaxNormalizer`, `ZScoreNormalizer`, `UnitPowerNormalizer`), IQ data transforms (`DTypeTransform`, `TransposeTransform`, `PadTransform`, `CropTransform`), and sequential `PreprocessingPipeline`.
- **Feature Extraction Package (`src/rf_signal_classification/feature_extraction/`)**: Model-independent signal feature extraction (`RawIQExtractor`, `FFTExtractor`, `STFTExtractor`, `SpectrogramExtractor`), immutable `FeatureArtifact` container, `FeatureExtractionConfig`, and `FeatureExtractorFactory`.
- **Model Registry Package (`src/rf_signal_classification/models/`)**: PyTorch model architecture registry (`BaseModel`, `MLPModel`, `CNNModel`), `ModelConfig`, `ModelRegistry` decorator interface, `ModelFactory`, and immutable `PredictionArtifact` container.
- **Training Engine Package (`src/rf_signal_classification/training/`)**: Modular optimization engine (`Trainer`, `BaseTrainer`), `TrainingConfig`, `TrainingArtifact`, `OptimizerFactory`, `SchedulerFactory`, `LossFactory`, and atomic checkpoint management (`CheckpointManager`).
- **Metrics Engine Package (`src/rf_signal_classification/metrics/`)**: Stateless metric implementations (`AccuracyMetric`, `PrecisionMetric`, `RecallMetric`, `F1ScoreMetric`, `ConfusionMatrixMetric`, `PerClassAccuracyMetric`), `MetricsArtifact`, `MetricRegistry`, `MetricFactory`, and `MetricsEngine`.
- **Evaluation Package (`src/rf_signal_classification/evaluation/`)**: Read-only, deterministic batch model evaluation pipeline (`BaseEvaluator`, `EvaluationEngine`), `EvaluationConfig`, `EvaluationReport` text summary formatting, and model weight preservation verification.
- **Experiment Tracking Package (`src/rf_signal_classification/experiment/`)**: Immutable experiment run records (`ExperimentRun`), `ExperimentConfig`, `ExperimentManager`, JSON serialization (`ExperimentSerializer`), parent-child experiment lineage, and side-by-side metric comparison (`ExperimentHistory`).
- **Deployment Subsystem Package (`src/rf_signal_classification/deployment/`)**: Pluggable model exporter framework (`BaseModelExporter`, `PyTorchCheckpointExporter`, `ExporterFactory`), self-describing versioned `DeploymentArtifact`, SHA256 file checksum validation loader (`DeploymentLoader`), high-level predictor (`Predictor`), and `DeploymentManager`.
- **Observability Subsystem Package (`src/rf_signal_classification/observability/`)**: Passive telemetry observation (`PipelineEvent`, `ExecutionSummary`), timezone-aware structured logging (`StructuredLogger`), stage execution timing context managers (`Profiler`), health diagnostics (`DiagnosticsCollector`), JSON/console reporting (`ObservabilityReporter`), and `ObservabilityManager`.
- **Testing & Continuous Integration**: 128 comprehensive unit tests (`tests/unit/`) achieving 100% test pass rate across all 12 subsystems, GitHub Actions CI workflow (`.github/workflows/tests.yml`), and standalone validation scripts.
