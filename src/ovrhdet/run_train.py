from ovrhdet.models.custom_owlv2.lightning_owlv2 import LitCustomOWLv2Wrapper
from ovrhdet.models.custom_owlv2.frozen_backbone_with_owlv2_heads import (
    FrozenBackboneWithOwlv2HeadsConfig,
)
from ovrhdet.utils.nuimages_dataset import get_train_val_dataset

import wandb

from torch.utils.data import DataLoader
import lightning as L
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.plugins.precision import MixedPrecision

from pathlib import Path
from argparse import ArgumentParser
from datetime import datetime
import torch


HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument(
        "-p",
        "--ds_path",
        type=str,
        help="Path to NuImages dataset",
        required=True,
    )
    parser.add_argument(
        "-m",
        "--model_config_path",
        type=str,
        help="Path to model config",
        default=str(
            HERE / "models" / "config" / "frozen_backbone_with_owlv2_heads_default",
        ),
    )
    parser.add_argument(
        "-b",
        "--batch_size",
        type=int,
        help="Batch size",
        default=10,
    )
    parser.add_argument(
        "-w",
        "--num_workers",
        type=int,
        help="Number of workers used in dataloading",
        default=3,
    )

    parser.add_argument(
        "--profiler",
        type=str,
        help="Which profiler to run. None if unset",
        default=None,
    )

    parser.add_argument(
        "--fast_dev_run",
        type=int,
        help="How many batches to run in fast dev mode. Unset to run normally",
        default=None,
    )

    parser.add_argument(
        "--max_epochs",
        type=int,
        help="The maximum number of epochs to train",
        default=None,
    )

    parser.add_argument(
        "--log_every_n_steps",
        type=int,
        help="Only log every n steps",
        default=20,
    )

    args = parser.parse_args()

    cfg = FrozenBackboneWithOwlv2HeadsConfig.from_pretrained(args.model_config_path)
    model = LitCustomOWLv2Wrapper(cfg.to_dict(), args.log_every_n_steps)

    train_ds, val_ds = get_train_val_dataset(args.ds_path)

    train_dl = DataLoader(
        train_ds,
        collate_fn=train_ds.collate_fn,
        pin_memory=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=False,
    )

    val_dl = DataLoader(
        val_ds,
        collate_fn=val_ds.collate_fn,
        pin_memory=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=False,
    )

    experiment_name = datetime.now().strftime('%Y%m-%d%H-%M%S')

    experiment_dir = HERE / "exports" / "run" / experiment_name

    wandb_logger = WandbLogger(
        project="OpenVocabularyRoadHazardDetection",
        name=f"{cfg.backbone_name}-owlv2heads-{experiment_name}",
        save_dir=experiment_dir,
    )

    checkpoint_callback = ModelCheckpoint(
        monitor="val/loss",
        mode="min",
        save_top_k=-1,
        filename=f"{cfg.backbone_name}-owlv2heads-{experiment_name}" + "-{epoch:02d}",
        dirpath=experiment_dir / "checkpoints",
    )

    scaler = torch.amp.GradScaler(
        device="cuda" if torch.cuda.is_available() else "cpu",
        init_scale=2 ** 10,  # 1024 instead of default 65536
        backoff_factor=0.25,  # Faster backoff if overflow occurs
        growth_factor=2.0,
        growth_interval=2000,
    )

    precision_plugin = MixedPrecision(
        precision="16-mixed",
        device="cuda" if torch.cuda.is_available() else "cpu",
        scaler=scaler,
    )

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        logger=wandb_logger,
        callbacks=[checkpoint_callback],
        profiler=args.profiler,
        fast_dev_run=args.fast_dev_run,
        log_every_n_steps=args.log_every_n_steps,
        plugins=[precision_plugin],
    )

    try:
        trainer.fit(
            model=model,
            train_dataloaders=train_dl,
            val_dataloaders=val_dl,
        )
    finally:
        wandb.finish()
