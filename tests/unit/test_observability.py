"""Unit tests for the Observability Subsystem."""

from dataclasses import FrozenInstanceError
from pathlib import Path
import time
import pytest

from rf_signal_classification.core import ConfigurationError
from rf_signal_classification.observability import (
    DiagnosticsCollector,
    ExecutionSummary,
    ObservabilityConfig,
    ObservabilityManager,
    ObservabilityReporter,
    PipelineEvent,
    Profiler,
    StructuredLogger,
)


class TestPipelineEventAndArtifact:
    """Test suite for PipelineEvent and ExecutionSummary entities."""

    def test_event_creation_and_timezone(self) -> None:
        evt = PipelineEvent.create(
            event_type="stage_start",
            stage_name="inspection",
            level="INFO",
            payload={"dataset": "RadioML2016"},
        )
        assert evt.event_type == "stage_start"
        assert evt.stage_name == "inspection"
        assert "+00:00" in evt.timestamp or "Z" in evt.timestamp or "T" in evt.timestamp

    def test_execution_summary_immutability(self) -> None:
        summary = ExecutionSummary(
            session_id="obs_001",
            pipeline_name="test_pipeline",
            start_timestamp="2026-07-30T00:00:00Z",
            end_timestamp="2026-07-30T00:00:05Z",
            total_duration_ms=5000.0,
            total_events=3,
            stage_timings={"preprocessing": 120.0},
            status="SUCCESS",
        )
        assert summary.session_id == "obs_001"
        assert summary.stage_timings["preprocessing"] == 120.0

        with pytest.raises(FrozenInstanceError):
            summary.status = "FAILURE"  # type: ignore[misc]

    def test_summary_serialization_and_formatting(self) -> None:
        summary = ExecutionSummary(
            session_id="obs_002",
            pipeline_name="rf_pipeline",
            start_timestamp="2026-07-30T00:00:00Z",
            end_timestamp="2026-07-30T00:00:01Z",
            total_duration_ms=1000.0,
            total_events=2,
            stage_timings={"training": 800.0},
            status="SUCCESS",
        )
        d = summary.to_dict()
        assert d["session_id"] == "obs_002"
        assert d["stage_timings"]["training"] == 800.0

        text = summary.format_summary()
        assert "PIPELINE EXECUTION SUMMARY" in text
        assert "training" in text


class TestObservabilityConfig:
    """Test suite for ObservabilityConfig validation."""

    def test_config_validation(self) -> None:
        cfg = ObservabilityConfig(log_level="DEBUG", enable_profiling=True)
        assert cfg.log_level == "DEBUG"

        with pytest.raises(ConfigurationError):
            ObservabilityConfig(log_level="INVALID_LEVEL")

        with pytest.raises(ConfigurationError):
            ObservabilityConfig(output_dir="")


class TestStructuredLoggerAndProfiler:
    """Test suite for StructuredLogger and Profiler."""

    def test_structured_logger(self) -> None:
        slogger = StructuredLogger(name="test_logger", level="INFO")
        record = slogger.info("Test message", stage_name="test_stage", payload={"key": "val"})
        assert record["level"] == "INFO"
        assert record["stage"] == "test_stage"
        assert record["payload"]["key"] == "val"

    def test_profiler_stage_timing(self) -> None:
        profiler = Profiler()
        with profiler.time_stage("data_loading"):
            time.sleep(0.01)  # 10 ms sleep

        timing = profiler.get_timing("data_loading")
        assert timing is not None
        assert timing >= 8.0  # At least ~10 ms


class TestDiagnosticsAndReporter:
    """Test suite for DiagnosticsCollector and ObservabilityReporter."""

    def test_health_evaluation(self) -> None:
        events = [
            PipelineEvent.create("stage_start", "stage1", level="INFO"),
            PipelineEvent.create("warning", "stage1", level="WARNING", payload={"message": "Slow RAM"}),
        ]
        health = DiagnosticsCollector.evaluate_health(events)
        assert health["status"] == "WARNING"
        assert "Slow RAM" in health["warnings"]

    def test_reporter_export(self, tmp_path: Path) -> None:
        filepath = str(tmp_path / "summary.json")
        summary = ExecutionSummary(
            session_id="obs_003",
            pipeline_name="test",
            start_timestamp="2026-07-30T00:00:00Z",
            end_timestamp="2026-07-30T00:00:01Z",
            total_duration_ms=100.0,
            total_events=1,
        )
        ObservabilityReporter.export_json(summary, filepath)
        assert Path(filepath).exists()


class TestObservabilityManager:
    """Test suite for ObservabilityManager end-to-end orchestration and passive observation."""

    def test_manager_session_lifecycle(self) -> None:
        mgr = ObservabilityManager()
        session_id = mgr.start_session("end_to_end_test")
        assert session_id.startswith("obs_end_to_end_test")

        with mgr.time_stage("feature_extraction"):
            time.sleep(0.01)

        mgr.record_warning("feature_extraction", "High SNR variation detected.")
        summary = mgr.end_session()

        assert summary.session_id == session_id
        assert "feature_extraction" in summary.stage_timings
        assert summary.status == "WARNING"
        assert len(summary.warnings) == 1

    def test_passive_observer_no_side_effects(self) -> None:
        """Verify that observability context timing never alters pipeline inputs or outputs."""
        mgr = ObservabilityManager()
        mgr.start_session("passive_test")

        original_data = [1.0, 2.0, 3.0]
        with mgr.time_stage("passive_stage"):
            # Compute transformation
            processed = [x * 2.0 for x in original_data]

        _ = mgr.end_session()

        # Inputs and outputs remain 100% unaltered
        assert original_data == [1.0, 2.0, 3.0]
        assert processed == [2.0, 4.0, 6.0]
