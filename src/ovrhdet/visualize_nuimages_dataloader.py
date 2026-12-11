import torch
from torch.utils.data import DataLoader
from transformers.utils.constants import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD
import cv2
import numpy as np
from PIL import Image
from argparse import ArgumentParser

from ovrhdet.utils.nuimages_dataset import get_train_val_dataset, get_test_dataset
from ovrhdet.utils.box_utils import bbox_center2corner


def get_preprocessed_image(pixel_values):
    pixel_values = pixel_values.squeeze().numpy()
    unnormalized_image = (
        (pixel_values * np.array(OPENAI_CLIP_STD)[:, None, None])
        + np.array(OPENAI_CLIP_MEAN)[:, None, None]
    )
    unnormalized_image = (unnormalized_image * 255).astype(np.uint8)
    unnormalized_image = np.moveaxis(unnormalized_image, 0, -1)
    unnormalized_image = Image.fromarray(unnormalized_image)
    return np.array(unnormalized_image)


if __name__ == '__main__':
    parser = ArgumentParser()

    parser.add_argument(
        "-p",
        "--ds_path",
        type=str,
        help="Path to NuImages dataset",
        required=True,
    )
    parser.add_argument(
        "-l",
        "--show_labels",
        action="store_true",
        help="Show labels",
        default=False,
    )

    args = parser.parse_args()

    datasets = list(get_train_val_dataset(args.ds_path))

    datasets.append(get_test_dataset(args.ds_path))

    dataloaders = [
        (ds.phase, DataLoader(ds, shuffle=True, collate_fn=ds.collate_fn))
        for ds in datasets
    ]

    for phase, dl in dataloaders:
        inp, target = next(iter(dl))

        image = get_preprocessed_image(inp['pixel_values'])

        image = cv2.resize(image, dsize=None, fx=1600 / 960, fy=1600 / 960)
        image = image[:900, ...]

        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        bboxes = target['target_bbox'][0]
        labels = target['target_labels'][0]

        labels_queries = []
        for label in labels:
            idc = torch.nonzero(label > 0.5)[:, 0].tolist()
            label_queries = []
            for idx in idc:
                label_queries.append(datasets[0].queries[idx])

            labels_queries.append(label_queries)

        if 0 not in bboxes.shape:
            bboxes = bbox_center2corner(bboxes)
            bboxes[:, [0, 2]] = bboxes[:, [0, 2]] * 1600
            bboxes[:, [1, 3]] = bboxes[:, [1, 3]] * 1600
        bboxes = bboxes.tolist()

        for queries, bbox in zip(labels_queries, bboxes):
            # Draw bounding boxes and labels on the image
            cv2.rectangle(
                image,
                (int(bbox[0]), int(bbox[1])),
                (int(bbox[2]), int(bbox[3])),
                (0, 0, 255),
                2,
            )
            if args.show_labels:
                for i, query in enumerate(queries):
                    cv2.putText(
                        image,
                        query,
                        (int(bbox[0]), int(bbox[1]) - 5 + 20 * (i + 1)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 0, 255),
                        2,
                    )

        cv2.imshow(f"{phase} dataset sample", image)
        cv2.waitKey(0)
