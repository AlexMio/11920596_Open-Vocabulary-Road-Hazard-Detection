import os
from typing import Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.io import decode_image

import numpy as np

from sklearn.model_selection import GroupShuffleSplit

from nuimages import NuImages

from ovrhdet.utils.box_utils import bbox_corner2center
from ovrhdet.models.config.loaders import load_local_owlv2_processor

# from time import perf_counter


def get_train_val_dataset(dataroot):
    """
    Gets the training/validation datasets.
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
        'v1.0-train',
        dataroot,
        sample_tokens=train_sample_tokens,
        phase='train'
    )
    val_ds = NuImagesForOWLv2Wrapper(
        'v1.0-train',
        dataroot,
        sample_tokens=val_sample_tokens,
        phase='val'
    )

    return train_ds, val_ds


def get_test_dataset(dataroot):
    """
    Gets the test dataset.

    :param dataroot: The root path of the NuImages dataset.
    :type dataroot: `str`
    :return: Test dataset.
    :rtype: `NuImagesForOWLv2Wrapper`
    """
    test_ds = NuImagesForOWLv2Wrapper(
        'v1.0-val',
        dataroot,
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
            "a photo of an articulated bendy bus"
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

    def __init__(self, nuim_version, nuim_dataroot, sample_tokens=None, phase=None):
        super().__init__()
        self.phase = phase
        self.nuim_version = nuim_version
        self.nuim_dataroot = nuim_dataroot

        self.nuim = None

        nuim = NuImages(nuim_version, nuim_dataroot, verbose=False, lazy=True)

        if sample_tokens is None:
            sample_tokens = [sample["token"] for sample in nuim.sample]

        self.sample_tokens = sample_tokens

        self.processor = load_local_owlv2_processor()

        # Get the list of queries
        self.queries = []
        for qs in self.name_query_map.values():
            if qs is not None:
                for q in qs:
                    if q not in self.queries:
                        self.queries.append(q)

        self.num_queries = len(self.queries)

        self.text_input = self.processor(text=self.queries, return_tensors="pt")

        name_token_map = {item['name']: item['token'] for item in nuim.category}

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

    def collate_fn(self, batch):
        input_ids = torch.stack([item["input_ids"] for item in batch]).reshape(len(batch) * self.num_queries, -1)
        attention_mask = torch.stack([item["attention_mask"] for item in batch]).reshape(len(batch) * self.num_queries,
                                                                                         -1)
        pixel_values = torch.concatenate([item["pixel_values"] for item in batch])
        labels = [item["labels"] for item in batch]
        bbox = [item["bbox"] for item in batch]

        inp = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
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
        # time_0 = perf_counter()
        if self.nuim is None:
            self.nuim = NuImages(self.nuim_version, self.nuim_dataroot, verbose=False, lazy=False)

        sample_token = self.sample_tokens[index]
        key_camera_token = self.nuim.get('sample', sample_token)['key_camera_token']
        # time_fetch_key_token = perf_counter()

        sample_data = self.nuim.get('sample_data', key_camera_token)
        # time_fetch_sample_data = perf_counter()

        image = decode_image(os.path.join(self.nuim.dataroot, sample_data['filename']))
        # time_load_image = perf_counter()

        # Get NuImages object_ann tokens and extract annotations
        object_ann_tokens, _ = self.nuim.list_anns(sample_token, verbose=False)
        # time_fetch_annotations = perf_counter()

        annotations = [
            self.nuim.get('object_ann', token)
            for token in object_ann_tokens
        ]
        # time_build_annotations = perf_counter()

        label_vectors = [
            self.category_token_vector_map[ann['category_token']]
            for ann in annotations
            if self.category_token_vector_map[ann['category_token']] is not None
        ]

        # Get object labels as multi-hot vectors
        labels_multi_hot = torch.stack(label_vectors) if len(label_vectors) != 0 else torch.zeros((0, self.num_queries))
        # time_build_label_vectors = perf_counter()

        # Get bounding-boxes
        bbox = torch.tensor(
            [
                ann['bbox']
                for ann in annotations
                if self.category_token_vector_map[ann['category_token']] is not None
            ],
            dtype=torch.float32
        )
        # time_build_bounding_boxes = perf_counter()

        # Normalize bounding-boxes with width and height of image
        if 0 not in bbox.shape:
            bbox = bbox_corner2center(bbox)
            bbox[:, [0, 2]] = bbox[:, [0, 2]] / sample_data["width"]
            bbox[:, [1, 3]] = bbox[:, [1, 3]] / sample_data["height"]
        # time_norm_bounding_boxes = perf_counter()

        # Process input and add ground-truth
        output = self.processor(images=image, return_tensors="pt")
        # time_process = perf_counter()

        output.update(self.text_input)
        output.update(bbox=bbox, labels=labels_multi_hot)

        # time_update_output = perf_counter()

        # print(f'Total time: {time_update_output - time_0}s')
        # print(f'Fetch key token: {time_fetch_key_token - time_0}s')
        # print(f'Fetch sample data: {time_fetch_sample_data - time_fetch_key_token}s')
        # print(f'Load image: {time_load_image - time_fetch_sample_data}s')``
        # print(f'Fetch annotations: {time_fetch_annotations - time_load_image}s')
        # print(f'Build annotations: {time_build_annotations - time_fetch_annotations}s')
        # print(f'Build labels: {time_build_label_vectors - time_build_annotations}s')
        # print(f'Build bboxes: {time_build_bounding_boxes - time_build_label_vectors}s')
        # print(f'Norm bboxes: {time_norm_bounding_boxes - time_build_bounding_boxes}s')
        # print(f'Process output: {time_process - time_norm_bounding_boxes}s')
        # print(f'Update output: {time_update_output - time_process}s\n')

        return output
