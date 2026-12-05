import os
from typing import Tuple

from transformers import AutoProcessor

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

import numpy as np
from PIL import Image

from sklearn.model_selection import GroupShuffleSplit

from nuimages import NuImages

from ovrhdet.utils.box_utils import bbox_corner2center


def get_train_val_dataset(model_checkpoint, hf_access_token, dataroot):
    """
    Gets the training/validation datasets.
    :param model_checkpoint: Model checkpoint that determines the input processing method.
    :type model_checkpoint: `str`
    :param hf_access_token: The hugging-face access token.
    :param dataroot: The root path of the NuImages dataset.
    :type dataroot: `str`
    :return: Training and validation dataset.
    :rtype: `Tuple[NuImagesForOWLv2Wrapper, NuImagesForOWLv2Wrapper]`
    """
    train_val_nuim = NuImages('v1.0-train', dataroot, verbose=False, lazy=True)

    sample_tokens = []
    sample_log_tokens = []
    for sample in train_val_nuim.sample:
        sample_tokens.append(sample['token'])
        sample_log_tokens.append(sample['log_token'])

    gss = GroupShuffleSplit(n_splits=1, train_size=0.85, random_state=45)

    train_idc, val_idc = next(gss.split(sample_tokens, groups=sample_log_tokens))

    sample_tokens = np.array(sample_tokens)

    train_sample_tokens = sample_tokens[train_idc].tolist()
    val_sample_tokens = sample_tokens[val_idc].tolist()

    train_ds = NuImagesForOWLv2Wrapper(
        train_val_nuim,
        model_checkpoint,
        hf_access_token,
        train_sample_tokens,
        phase='train'
    )
    val_ds = NuImagesForOWLv2Wrapper(
        train_val_nuim,
        model_checkpoint,
        hf_access_token,
        val_sample_tokens,
        phase='val'
    )

    return train_ds, val_ds


def get_test_dataset(model_checkpoint, hf_access_token, dataroot):
    """
    Gets the test dataset.

    :param model_checkpoint: Model checkpoint that determines the input processing method.
    :type model_checkpoint: `str`
    :param hf_access_token: The hugging-face access token.
    :param dataroot: The root path of the NuImages dataset.
    :type dataroot: `str`
    :return: Test dataset.
    :rtype: `NuImagesForOWLv2Wrapper`
    """
    test_nuim = NuImages('v1.0-val', dataroot, verbose=False, lazy=True)

    test_ds = NuImagesForOWLv2Wrapper(
        test_nuim,
        model_checkpoint,
        hf_access_token,
        phase='test'
    )

    return test_ds


class NuImagesForOWLv2Wrapper(Dataset):
    name_query_map = {
        "animal": [
            "a photo of an animal"
        ],
        "flat.driveable_surface": None,
        "human.pedestrian.adult": [
            "a photo of a person",
            "a photo of a pedestrian",
            "a photo of an adult"
        ],
        "human.pedestrian.child": [
            "a photo of a person",
            "a photo of a pedestrian",
            "a photo of a child"
        ],
        "human.pedestrian.construction_worker": [
            "a photo of a person",
            "a photo of a pedestrian",
            "a photo of a construction worker"
        ],
        "human.pedestrian.personal_mobility": [
            "a photo of a person",
            "a photo of a pedestrian",
            "a photo of a person on a skateboard, scooter or segway"
        ],
        "human.pedestrian.police_officer": [
            "a photo of a person",
            "a photo of a pedestrian",
            "a photo of a police officer"
        ],
        "human.pedestrian.stroller": [
            "a photo of a stroller"
        ],
        "human.pedestrian.wheelchair": [
            "a photo of a wheelchair"
        ],
        "movable_object.barrier": [
            "a photo of a movable barrier"
        ],
        "movable_object.debris": [
            "a photo of road debris or trash"
        ],
        "movable_object.pushable_pullable": [
            "a photo of something pushable or pullable"
        ],
        "movable_object.trafficcone": [
            "a photo of a moveable traffic cone"
        ],
        "static_object.bicycle_rack": [
            "a photo of a bicycle rack"
        ],
        "vehicle.bicycle": [
            "a photo of a vehicle",
            "a photo of a bicycle"
        ],
        "vehicle.bus.bendy": [
            "a photo of a vehicle",
            "a photo of a bus",
            "a photo of a articulated bendy bus"
        ],
        "vehicle.bus.rigid": [
            "a photo of a vehicle",
            "a photo of a bus",
            "a photo of a rigid single-unit bus"
        ],
        "vehicle.car": [
            "a photo of a vehicle",
            "a photo of a car"
        ],
        "vehicle.construction": [
            "a photo of a vehicle",
            "a photo of a construction vehicle"
        ],
        "vehicle.ego": None,
        "vehicle.emergency.ambulance": [
            "a photo of a vehicle",
            "a photo of an emergency vehicle",
            "a photo of an ambulance"
        ],
        "vehicle.emergency.police": [
            "a photo of a vehicle",
            "a photo of an emergency vehicle",
            "a photo of a police vehicle"
        ],
        "vehicle.motorcycle": [
            "a photo of a vehicle",
            "a photo of a motorcycle"
        ],
        "vehicle.trailer": [
            "a photo of a vehicle",
            "a photo of a trailer"
        ],
        "vehicle.truck": [
            "a photo of a vehicle",
            "a photo of a truck"
        ],
    }

    def __init__(self, nuim, model_checkpoint, hf_access_token, sample_tokens=None, phase=None):
        super().__init__()
        self.phase = phase
        self.nuim = nuim

        if sample_tokens is None:
            sample_tokens = [sample["token"] for sample in self.nuim.sample]

        self.sample_tokens = sample_tokens

        self.processor = AutoProcessor.from_pretrained(model_checkpoint, token=hf_access_token)

        # Get label names
        self.names = list(self.name_query_map.keys())

        # Get the set of queries
        self.query_set = set()
        for query_list in self.name_query_map.values():
            if query_list is not None:
                for query in query_list:
                    self.query_set.add(query)

        self.queries = list(self.query_set)
        self.num_queries = len(self.queries)

        name_token_map = {item['name']: item['token'] for item in self.nuim.category}

        # Get a mapping between NuImages label tokens and multi-hot vectors
        self.category_token_vector_map = {}
        for k, v in self.name_query_map.items():
            label_multi_hot = torch.zeros((self.num_queries,))

            if v is not None:
                for name_query in v:
                    query_idx = self.queries.index(name_query)
                    label_multi_hot += F.one_hot(torch.tensor(query_idx), self.num_queries).to(dtype=torch.float32)
                self.category_token_vector_map[name_token_map[k]] = label_multi_hot
            else:
                self.category_token_vector_map[name_token_map[k]] = None

    @staticmethod
    def collate_fn(batch):
        pixel_values = torch.concatenate([item["pixel_values"] for item in batch])
        labels = [item["labels"] for item in batch]
        bbox = [item["bbox"] for item in batch]

        inp = {
            "input_ids": batch[0]["input_ids"],
            "attention_mask": batch[0]["attention_mask"],
            "pixel_values": pixel_values,
        }

        target = {
            "target_labels": labels,
            "target_bbox": bbox
        }

        return inp, target

    def __len__(self):
        return len(self.sample_tokens)

    def __getitem__(self, index):
        sample_token = self.sample_tokens[index]
        key_camera_token = self.nuim.get('sample', sample_token)['key_camera_token']

        sample_data = self.nuim.get('sample_data', key_camera_token)

        image = Image.open(os.path.join(self.nuim.dataroot, sample_data['filename']))

        # Get NuImages object_ann tokens and extract annotations
        object_ann_tokens, _ = self.nuim.list_anns(sample_token, verbose=False)
        annotations = [
            self.nuim.get('object_ann', token)
            for token in object_ann_tokens
        ]

        label_vectors = [
            self.category_token_vector_map[ann['category_token']]
            for ann in annotations
            if self.category_token_vector_map[ann['category_token']] is not None
        ]

        # Get object labels as multi-hot vectors
        labels_multi_hot = torch.stack(label_vectors) if len(label_vectors) != 0 else torch.zeros((0, self.num_queries))

        # Get bounding-boxes
        bbox = torch.tensor(
            [
                ann['bbox']
                for ann in annotations
                if self.category_token_vector_map[ann['category_token']] is not None
            ], dtype=torch.float32
        )

        x_dir_idc = torch.tensor((0, 2))
        y_dir_idc = torch.tensor((1, 3))

        # Normalize bounding-boxes with width and height of image
        if 0 not in bbox.shape:
            bbox = bbox_corner2center(bbox)
            bbox[:, x_dir_idc] = bbox[:, x_dir_idc] / sample_data["width"]
            bbox[:, y_dir_idc] = bbox[:, y_dir_idc] / sample_data["height"]

        # Process input and add ground-truth
        output = self.processor(text=self.queries, images=image, return_tensors="pt")
        output.update(bbox=bbox, labels=labels_multi_hot)

        return output
