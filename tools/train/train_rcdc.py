"""Train or evaluate R-CDC using a YAML configuration."""

import logging
from pathlib import Path
import sys

import fire

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import Config, load_config

DEFAULT_CONFIG = "src/config/rcdc_default.yaml"


def show_lightning_message(record: logging.LogRecord) -> bool:
    """Hide routine hardware and mixed-precision announcements."""
    if record.levelno != logging.INFO:
        return True

    message = record.getMessage()
    return not (
        message.startswith(("GPU available:", "TPU available:", "HPU available:"))
        or message in {
            "Using 16bit Automatic Mixed Precision (AMP)",
            "Using bfloat16 Automatic Mixed Precision (AMP)",
        }
    )


def make_trainer(config: Config, callbacks: list):
    from lightning.pytorch import Trainer
    from src.utils.logger import get_loggers

    logging.getLogger("lightning.pytorch.utilities.rank_zero").addFilter(show_lightning_message)

    return Trainer(
        devices=config.devices,
        max_epochs=config.max_epochs,
        precision=config.precision,
        logger=get_loggers(config),
        callbacks=callbacks,
        num_sanity_val_steps=0,
        check_val_every_n_epoch=config.check_val_every_n_epoch,
    )


def print_test_results(results: list[dict[str, float]]) -> None:
    """Print frame- and video-level test metrics in a plain-text table."""
    if not results or not any(results):
        print("R-CDC test returned no metrics. Check the test split and preceding logs.", flush=True)
        return

    columns = "| {:<10} | {:>10} | {:>10} |"
    border = "+------------+------------+------------+"
    metric_rows = (("AUROC", "auroc"), ("mAP", "mAP"), ("Accuracy", "acc"), ("EER", "eer"))
    lines = ["", "R-CDC test results"]
    for metrics in results:
        lines.extend((border, columns.format("Metric", "Frame", "Video"), border))
        for label, key in metric_rows:
            frame = metrics.get(f"test_{key}_frame")
            video = metrics.get(f"test_{key}_video")
            lines.append(columns.format(
                label,
                f"{frame:.6f}" if frame is not None else "-",
                f"{video:.6f}" if video is not None else "-",
            ))
        lines.append(border)
    print("\n".join(lines), flush=True)


def fit(config_path: str = DEFAULT_CONFIG, run_name: str | None = None) -> None:
    """Train R-CDC and evaluate on the configured test split."""
    from lightning.pytorch.callbacks import StochasticWeightAveraging
    from src.dataset.deepfake import H5DeepfakeDataModule
    from src.model.sft_module import SFTModule
    from src.utils.callbacks import get_callbacks
    from src.utils.setup import setup_environment

    config = load_config(config_path)
    if run_name is not None:
        config.run_name = run_name
    setup_environment(config)
    data_module = H5DeepfakeDataModule(config)
    model = SFTModule(config)
    callbacks = get_callbacks(config, stage="sft")
    callbacks.append(
        StochasticWeightAveraging(swa_lrs=1e-5, swa_epoch_start=0.8, annealing_epochs=1)
    )
    trainer = make_trainer(config, callbacks)
    trainer.fit(model, datamodule=data_module)
    if not config.fast_dev_run:
        print_test_results(trainer.test(model, datamodule=data_module, verbose=False))


def test(
    checkpoint: str,
    config_path: str = DEFAULT_CONFIG,
    run_name: str | None = None,
) -> None:
    """Evaluate a checkpoint on the test set configured in YAML."""
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    from lightning.pytorch import seed_everything
    from src.dataset.deepfake import H5DeepfakeDataModule
    from src.model.sft_module import SFTModule

    config = load_config(config_path)
    config.run_name = run_name if run_name is not None else f"Test_{config.run_name}"
    model = SFTModule.load_from_checkpoint(checkpoint_path, config=config)
    seed_everything(config.seed)
    data_module = H5DeepfakeDataModule(config)
    trainer = make_trainer(config, [])
    print_test_results(trainer.test(model, datamodule=data_module, verbose=False))


if __name__ == "__main__":
    fire.Fire({"fit": fit, "test": test})
