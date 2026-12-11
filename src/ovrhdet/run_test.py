from ovrhdet.models.custom_owlv2.lightning_owlv2 import LitOWLv2Wrapper
from ovrhdet.utils.nuimages_dataset import get_test_dataset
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
        default=20
    )
    parser.add_argument(
        "-n",
        "--num_workers",
        type=int,
        help="Number of workers used in dataloading",
        default=6
    )

    args = parser.parse_args()

    model = LitOWLv2Wrapper()

    test_ds = get_test_dataset(args.ds_path)

    test_dl = DataLoader(
        test_ds,
        collate_fn=test_ds.collate_fn,
        pin_memory=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=True,
    )

    trainer = L.Trainer()

    trainer.test(model=model, dataloaders=test_dl)
