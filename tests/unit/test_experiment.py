"""Unit tests for the Experiment Subsystem."""

from dataclasses import FrozenInstanceError
from pathlib import Path
import pytest

from rf_signal_classification.core import ConfigurationError
from rf_signal_classification.experiment import (
    ExperimentConfig,
    ExperimentHistory,
    ExperimentManager,
    ExperimentRun,
    ExperimentSerializer,
)


class TestExperimentRunAndConfig:
    """Test suite for ExperimentRun and ExperimentConfig entities."""

    def test_run_immutability(self) -> None:
        run = ExperimentRun(
            run_id="run_001",
            experiment_name="baseline",
            timestamp="2026-07-30T00:00:00Z",
            status="completed",
            metrics_summary={"accuracy": 0.85},
            artifact_references={"checkpoint": "outputs/ckpt.pt"},
            tags=("cnn", "radioml2016"),
        )

        assert run.run_id == "run_001"
        assert run.metrics_summary["accuracy"] == 0.85
        assert "cnn" in run.tags

        with pytest.raises(FrozenInstanceError):
            run.status = "failed"  # type: ignore[misc]

    def test_run_serialization_and_formatting(self) -> None:
        run = ExperimentRun(
            run_id="run_002",
            experiment_name="baseline",
            timestamp="2026-07-30T00:00:00Z",
            metrics_summary={"accuracy": 0.90},
            artifact_references={"log": "logs/run.log"},
        )
        d = run.to_dict()
        assert d["run_id"] == "run_002"
        assert d["metrics_summary"] == {"accuracy": 0.90}

        summary = run.format_summary()
        assert "EXPERIMENT RUN SUMMARY" in summary
        assert "run_002" in summary

    def test_config_validation(self) -> None:
        config = ExperimentConfig(experiment_name="exp_v1", tags=("cnn",))
        assert config.experiment_name == "exp_v1"
        assert config.tags == ("cnn",)

        with pytest.raises(ConfigurationError):
            ExperimentConfig(experiment_name="")

        with pytest.raises(ConfigurationError):
            ExperimentConfig(output_dir="")


class TestExperimentSerializer:
    """Test suite for ExperimentSerializer."""

    def test_save_and_load_run(self, tmp_path: Path) -> None:
        filepath = str(tmp_path / "exp_run.json")
        run = ExperimentRun(
            run_id="run_003",
            experiment_name="test_exp",
            timestamp="2026-07-30T00:00:00Z",
            metrics_summary={"accuracy": 0.88},
            artifact_references={"report": "eval_report.json"},
            tags=("test",),
        )

        ExperimentSerializer.save_run(run, filepath)
        loaded_run = ExperimentSerializer.load_run(filepath)

        assert loaded_run.run_id == "run_003"
        assert loaded_run.experiment_name == "test_exp"
        assert loaded_run.metrics_summary == {"accuracy": 0.88}
        assert loaded_run.artifact_references == {"report": "eval_report.json"}
        assert loaded_run.tags == ("test",)


class TestExperimentManager:
    """Test suite for ExperimentManager lifecycle and history tracking."""

    def test_manager_run_lifecycle(self, tmp_path: Path) -> None:
        exp_dir = str(tmp_path / "experiments")
        mgr = ExperimentManager(output_dir=exp_dir)

        cfg = ExperimentConfig(experiment_name="hyperparam_sweep", tags=("sweep",))
        run = mgr.start_run(cfg, config_snapshot={"lr": 1e-3})
        run_id = run.run_id

        mgr.record_artifact(run_id, "checkpoint", "outputs/ckpt.pt")
        mgr.record_metrics(run_id, {"accuracy": 0.82, "f1_score": 0.80})

        completed = mgr.complete_run(run_id, final_metrics={"accuracy": 0.85})

        assert completed.status == "completed"
        assert completed.metrics_summary["accuracy"] == 0.85
        assert "checkpoint" in completed.artifact_references

        loaded = mgr.load_run(run_id)
        assert loaded.run_id == run_id
        assert loaded.metrics_summary["accuracy"] == 0.85

    def test_parent_child_lineage(self, tmp_path: Path) -> None:
        exp_dir = str(tmp_path / "experiments_lineage")
        mgr = ExperimentManager(output_dir=exp_dir)

        parent_cfg = ExperimentConfig(experiment_name="parent_exp")
        parent_run = mgr.start_run(parent_cfg)
        parent_completed = mgr.complete_run(parent_run.run_id, {"loss": 0.5})

        child_cfg = ExperimentConfig(
            experiment_name="child_exp",
            parent_run_id=parent_completed.run_id,
        )
        child_run = mgr.start_run(child_cfg)
        child_completed = mgr.complete_run(child_run.run_id, {"loss": 0.3})

        assert child_completed.parent_run_id == parent_completed.run_id

    def test_experiment_history_and_comparison(self, tmp_path: Path) -> None:
        exp_dir = str(tmp_path / "experiments_hist")
        mgr = ExperimentManager(output_dir=exp_dir)

        cfg1 = ExperimentConfig(experiment_name="group_a", tags=("v1",))
        run1 = mgr.start_run(cfg1)
        comp1 = mgr.complete_run(run1.run_id, {"acc": 0.80})

        cfg2 = ExperimentConfig(experiment_name="group_a", tags=("v2",))
        run2 = mgr.start_run(cfg2)
        comp2 = mgr.complete_run(run2.run_id, {"acc": 0.88})

        history = mgr.list_history()
        runs_group_a = history.list_runs(experiment_name="group_a")
        assert len(runs_group_a) == 2

        runs_v2 = history.list_runs(tag="v2")
        assert len(runs_v2) == 1
        assert runs_v2[0].run_id == comp2.run_id

        comparison = mgr.compare([comp1.run_id, comp2.run_id])
        assert comp1.run_id in comparison
        assert comp2.run_id in comparison
        assert comparison[comp1.run_id]["metrics"]["acc"] == 0.80
        assert comparison[comp2.run_id]["metrics"]["acc"] == 0.88
