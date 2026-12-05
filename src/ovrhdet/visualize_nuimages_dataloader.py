import sys
import getopt

import torch
from torch.utils.data import DataLoader

from transformers.utils.constants import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD

import cv2
import numpy as np

from PIL import Image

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
    pretrained_model_name = "google/owlv2-base-patch16"

    hf_access_token = False
    ds_path = None
    show_labels = False

    shortopts = "m:t:p:l"
    longopts = ["model=", "hf_token=", "ds_path=", "show_labels"]

    try:
        opts, args = getopt.getopt(sys.argv[1:], shortopts, longopts)
    except getopt.GetoptError as err:
        print(f"Error: {err}")
        sys.exit(1)

    for opt, arg in opts:
        if opt in ("-m", "--model"):
            # Passes which of these models to use:
            # - google/owlv2-base-patch16
            # - google/owlv2-base-patch16-ensemble
            # - google/owlv2-base-patch16-finetuned
            # - google/owlv2-large-patch14
            # - google/owlv2-large-patch14-ensemble
            # - google/owlv2-large-patch14-finetuned
            # If model parameters need to be downloaded for the first time, run this script as admin

            assert arg.startswith("google/owlv2"), "The model needs to be a variant of OWLv2"
            pretrained_model_name = arg

        elif opt in ("-t", "--hf_token"):
            # Passes the HuggingFace access token. This enables faster download speeds of model parameters.
            hf_access_token = arg

        elif opt in ("-p", "--ds_path"):
            ds_path = arg

        elif opt in ("-l", "--show_labels"):
            show_labels = True

        else:
            Warning(f"Option {opt} invalid")

    if ds_path is None:
        raise Exception('The path to the NuImages dataset must be provided')

    datasets = list(
        get_train_val_dataset(
            pretrained_model_name,
            hf_access_token,
            ds_path
        )
    )

    datasets.append(
        get_test_dataset(
            pretrained_model_name,
            hf_access_token,
            ds_path
        )
    )

    dataloaders = [(ds.phase, DataLoader(ds, shuffle=True, collate_fn=ds.collate_fn)) for ds in datasets]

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
            bboxes[:, [1, 3]] = bboxes[:, [1, 3]] * 900

        bboxes = bboxes.tolist()

        for queries, bbox in zip(labels_queries, bboxes):
            # Draw bounding boxes and labels on the image
            cv2.rectangle(image, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 0, 255), 2)
            if show_labels:
                for i, query in enumerate(queries):
                    cv2.putText(
                        image,
                        query,
                        (int(bbox[0]), int(bbox[1]) - 5 + 20 * (i + 1)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 0, 255),
                        2
                    )

        cv2.imshow(f"{phase} dataset sample", image)
        cv2.waitKey(0)
