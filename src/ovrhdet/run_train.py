from ovrhdet.models.custom_owlv2.lightning_owlv2 import LitOWLv2Wrapper
from ovrhdet.utils.nuimages_dataset import get_train_val_dataset
from torch.utils.data import DataLoader
import lightning as L
from argparse import ArgumentParser


if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument(
        "-p",
        "--ds_path",
        type=str,
        help="Path to NuImages dataset",
        required=True
    )
    parser.add_argument(
        "-b",
        "--batch_size",
        type=int,
        help="Batch size",
        default=10
    )
    parser.add_argument(
        "-w",
        "--num_workers",
        type=int,
        help="Number of workers used in dataloading",
        default=3
    )

    parser.add_argument(
        "--profiler",
        type=str,
        help="Which profiler to run. None if unset",
        default=None
    )

    parser.add_argument(
        "--fast_dev_run",
        type=int,
        help="How many batches to run in fast dev mode. Unset to run normally",
        default=None
    )

    args = parser.parse_args()

    model = LitOWLv2Wrapper()

    train_ds, val_ds = get_train_val_dataset(args.ds_path)

    train_dl = DataLoader(
        train_ds,
        collate_fn=train_ds.collate_fn,
        pin_memory=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=True,
    )

    val_dl = DataLoader(
        val_ds,
        collate_fn=val_ds.collate_fn,
        pin_memory=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=True,
    )

    trainer = L.Trainer(profiler=args.profiler, fast_dev_run=args.fast_dev_run)
    trainer.fit(model=model, train_dataloaders=train_dl, val_dataloaders=val_dl)
