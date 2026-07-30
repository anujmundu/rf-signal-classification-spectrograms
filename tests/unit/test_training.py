"""Unit tests for the Training Engine Subsystem."""

import os
from pathlib import Path
import numpy as np
import pytest
import torch

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.feature_extraction import FeatureArtifact
from rf_signal_classification.models import ModelConfig, ModelFactory
from rf_signal_classification.training import (
    BaseCallback,
    CheckpointManager,
    EarlyStoppingCallback,
    LossFactory,
    OptimizerFactory,
    SchedulerFactory,
    Trainer,
    TrainingArtifact,
    TrainingConfig,
    TrainingHistory,
)


class TestTrainingArtifactAndHistory:
    """Test suite for TrainingArtifact and TrainingHistory."""

    def test_history_recording(self) -> None:
        history = TrainingHistory()
        history.add_step_loss(0.5)
        history.add_step_loss(0.4)
        history.add_epoch_loss(0.45, 0.001)

        assert history.step_losses == [0.5, 0.4]
        assert history.epoch_losses == [0.45]
        assert history.epoch_lrs == [0.001]

    def test_artifact_serialization(self) -> None:
        history = TrainingHistory(epoch_losses=[0.5], epoch_lrs=[0.001], step_losses=[0.5])
        artifact = TrainingArtifact(
            model_name="mlp",
            total_epochs=1,
            best_loss=0.5,
            final_loss=0.5,
            history=history,
            checkpoint_paths=["/path/ckpt.pt"],
        )

        d = artifact.to_dict()
        assert d["model_name"] == "mlp"
        assert d["best_loss"] == 0.5
        assert d["history"]["epoch_losses"] == [0.5]


class TestTrainingConfig:
    """Test suite for TrainingConfig dataclass and validation."""

    def test_valid_config(self) -> None:
        config = TrainingConfig(epochs=5, batch_size=16, learning_rate=1e-3, optimizer="adam")
        assert config.epochs == 5
        assert config.batch_size == 16
        assert config.optimizer == "adam"

    def test_invalid_parameters_raise_error(self) -> None:
        with pytest.raises(ConfigurationError):
            TrainingConfig(epochs=0)
        with pytest.raises(ConfigurationError):
            TrainingConfig(batch_size=0)
        with pytest.raises(ConfigurationError):
            TrainingConfig(learning_rate=-0.01)
        with pytest.raises(ConfigurationError):
            TrainingConfig(optimizer="invalid_opt")
        with pytest.raises(ConfigurationError):
            TrainingConfig(scheduler="invalid_sched")
        with pytest.raises(ConfigurationError):
            TrainingConfig(loss_function="invalid_loss")


class TestFactories:
    """Test suite for Optimizer, Scheduler, and Loss factories."""

    @pytest.fixture
    def mock_model(self):
        m_config = ModelConfig(model_name="mlp", num_classes=11, input_shape=(2, 128))
        return ModelFactory.create(m_config)

    def test_optimizer_factory(self, mock_model) -> None:
        sgd_cfg = TrainingConfig(optimizer="sgd")
        sgd_opt = OptimizerFactory.create(mock_model, sgd_cfg)
        assert isinstance(sgd_opt, torch.optim.SGD)

        adam_cfg = TrainingConfig(optimizer="adam")
        adam_opt = OptimizerFactory.create(mock_model, adam_cfg)
        assert isinstance(adam_opt, torch.optim.Adam)

        adamw_cfg = TrainingConfig(optimizer="adamw")
        adamw_opt = OptimizerFactory.create(mock_model, adamw_cfg)
        assert isinstance(adamw_opt, torch.optim.AdamW)

    def test_scheduler_factory(self, mock_model) -> None:
        opt = OptimizerFactory.create(mock_model, TrainingConfig(optimizer="adam"))

        none_cfg = TrainingConfig(scheduler=None)
        assert SchedulerFactory.create(opt, none_cfg) is None

        step_cfg = TrainingConfig(scheduler="steplr")
        step_sched = SchedulerFactory.create(opt, step_cfg)
        assert isinstance(step_sched, torch.optim.lr_scheduler.StepLR)

        cosine_cfg = TrainingConfig(scheduler="cosine")
        cosine_sched = SchedulerFactory.create(opt, cosine_cfg)
        assert isinstance(cosine_sched, torch.optim.lr_scheduler.CosineAnnealingLR)

    def test_loss_factory(self) -> None:
        ce_loss = LossFactory.create(TrainingConfig(loss_function="cross_entropy"))
        assert isinstance(ce_loss, torch.nn.CrossEntropyLoss)

        bce_loss = LossFactory.create(TrainingConfig(loss_function="bce"))
        assert isinstance(bce_loss, torch.nn.BCELoss)


class TestCheckpointManager:
    """Test suite for CheckpointManager."""

    def test_checkpoint_save_and_load(self, tmp_path: Path) -> None:
        ckpt_dir = str(tmp_path / "checkpoints")
        ckpt_mgr = CheckpointManager(checkpoint_dir=ckpt_dir, save_top_k=2)

        m_config = ModelConfig(model_name="mlp", num_classes=11, input_shape=(2, 128))
        model = ModelFactory.create(m_config)
        opt = OptimizerFactory.create(model, TrainingConfig())

        ckpt_path = ckpt_mgr.save_checkpoint(
            model=model,
            optimizer=opt,
            scheduler=None,
            epoch=1,
            loss=0.5,
            metadata={"test": "val"},
        )

        assert os.path.exists(ckpt_path)

        meta = ckpt_mgr.load_checkpoint(ckpt_path, model, opt)
        assert meta["test"] == "val"


class TestTrainerExecution:
    """Test suite for Trainer optimization execution."""

    @pytest.fixture
    def mock_artifacts(self) -> list:
        artifacts = []
        for i in range(8):
            tensor = np.random.randn(2, 128).astype(np.float32)
            art = FeatureArtifact(
                feature_type="raw_iq",
                tensor=tensor,
                tensor_shape=(2, 128),
                dtype="float32",
                labels=i % 11,
                snrs=10.0,
            )
            artifacts.append(art)
        return artifacts

    def test_trainer_fit(self, mock_artifacts, tmp_path: Path) -> None:
        m_config = ModelConfig(model_name="mlp", num_classes=11, input_shape=(2, 128))
        model = ModelFactory.create(m_config)

        t_config = TrainingConfig(
            epochs=2,
            batch_size=4,
            learning_rate=1e-3,
            optimizer="adam",
            checkpoint_dir=str(tmp_path / "ckpts"),
        )

        trainer = Trainer(model=model, config=t_config)
        artifact = trainer.fit(mock_artifacts)

        assert isinstance(artifact, TrainingArtifact)
        assert artifact.total_epochs == 2
        assert artifact.best_loss > 0.0
        assert artifact.final_loss > 0.0
        assert len(artifact.checkpoint_paths) > 0

    def test_early_stopping(self, mock_artifacts, tmp_path: Path) -> None:
        m_config = ModelConfig(model_name="mlp", num_classes=11, input_shape=(2, 128))
        model = ModelFactory.create(m_config)

        t_config = TrainingConfig(
            epochs=10,
            batch_size=4,
            checkpoint_dir=str(tmp_path / "ckpts_es"),
        )

        early_stop = EarlyStoppingCallback(patience=1, min_delta=100.0)  # Impossible delta to force stopping
        trainer = Trainer(model=model, config=t_config, callbacks=[early_stop])
        artifact = trainer.fit(mock_artifacts)

        assert artifact.total_epochs < 10
