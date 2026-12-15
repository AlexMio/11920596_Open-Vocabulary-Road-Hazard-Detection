from ovrhdet.models.custom_owlv2.lightning_owlv2 import LitCustomOWLv2Wrapper
from ovrhdet.models.custom_owlv2.frozen_backbone_with_owlv2_heads import (
    FrozenBackboneWithOwlv2HeadsConfig,
)
from ovrhdet.utils.nuimages_dataset import get_test_dataset

import torch
from torch.utils.data import DataLoader
import lightning as L
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.plugins.precision import MixedPrecision
import wandb

from argparse import ArgumentParser
from pathlib import Path
from datetime import datetime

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
        help="Path to model config (Ignored, if --checkpoint_path is given)",
        default=str(
            HERE / "models" / "config" / "frozen_backbone_with_owlv2_heads_default",
        ),
    )
    parser.add_argument(
        "-chk",
        "--checkpoint_path",
        type=str,
        help="Checkpoint path",
        default=None,
    )
    parser.add_argument(
        "-b",
        "--batch_size",
        type=int,
        help="Batch size",
        default=20,
    )
    parser.add_argument(
        "-w",
        "--num_workers",
        type=int,
        help="Number of workers used in dataloading",
        default=6,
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

    args = parser.parse_args()

    if args.checkpoint_path is None:
        cfg = FrozenBackboneWithOwlv2HeadsConfig.from_pretrained(args.model_config_path)
        model = LitCustomOWLv2Wrapper(cfg.to_dict())
        print(f"Loaded default model from {args.model_config_path}")
    else:
        model = LitCustomOWLv2Wrapper.load_from_checkpoint(
            checkpoint_path=args.checkpoint_path,
            map_location="cpu",
        )
        cfg = model.config
        print(f"Loaded model from {args.checkpoint_path}")

    experiment_name = datetime.now().strftime('%Y%m%d-%H%M%S')
    experiment_dir = HERE / "exports" / "run" / experiment_name

    wandb_logger = WandbLogger(
        project="OpenVocabularyRoadHazardDetection",
        name=f"{cfg.backbone_name}-owlv2heads-{experiment_name}-test",
        save_dir=experiment_dir,
    )

    test_ds = get_test_dataset(args.ds_path)

    precision_plugin = MixedPrecision(
        precision="16-mixed",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    test_dl = DataLoader(
        test_ds,
        collate_fn=test_ds.collate_fn,
        pin_memory=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=True,
    )

    trainer = L.Trainer(
        logger=wandb_logger,
        profiler=args.profiler,
        fast_dev_run=args.fast_dev_run,
        plugins=[precision_plugin],
    )

    try:
        trainer.test(model=model, dataloaders=test_dl)
    finally:
        wandb.finish()
