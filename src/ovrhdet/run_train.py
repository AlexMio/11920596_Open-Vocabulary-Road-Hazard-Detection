from ovrhdet.models.lightning_owlv2 import LitOWLv2Wrapper
from ovrhdet.utils.nuimages_dataset import get_train_val_dataset
from torch.utils.data import DataLoader
import lightning as L
import getopt
import sys

if __name__ == "__main__":
    ds_path = None

    batch_size = 10
    num_workers = 3

    shortopts = "p:b:w:"
    longopts = ["ds_path=", "batch_size=", "num_workers="]

    try:
        opts, args = getopt.getopt(sys.argv[1:], shortopts, longopts)
    except getopt.GetoptError as err:
        print(f"Error: {err}")
        sys.exit(1)

    for opt, arg in opts:
        if opt in ("-p", "--ds_path"):
            ds_path = arg

        elif opt in ("-b", "--batch_size"):
            batch_size = int(arg)

        elif opt in ("-w", "--num_workers"):
            num_workers = int(arg)

        else:
            Warning(f"Option {opt} invalid")

    if ds_path is None:
        raise Exception('The path to the NuImages dataset must be provided')

    model = LitOWLv2Wrapper()

    train_ds, val_ds = get_train_val_dataset(ds_path)

    train_dl = DataLoader(
        train_ds,
        collate_fn=train_ds.collate_fn,
        pin_memory=True,
        batch_size=batch_size,
        # num_workers=num_workers,
        # persistent_workers=True,
    )

    val_dl = DataLoader(
        val_ds,
        collate_fn=val_ds.collate_fn,
        pin_memory=True,
        batch_size=batch_size,
        # num_workers=num_workers,
        # persistent_workers=True,
    )

    trainer = L.Trainer()

    trainer.fit(model=model, train_dataloaders=train_dl, val_dataloaders=val_dl)
