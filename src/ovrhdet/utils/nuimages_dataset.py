import os
import pickle
from pathlib import Path

from filelock import FileLock
import hashlib
import json
import tempfile

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.io import decode_image

import numpy as np

from sklearn.model_selection import GroupShuffleSplit

from nuimages import NuImages

from ovrhdet.utils.box_utils import bbox_corner2center
from ovrhdet.models.config.loaders import load_local_owlv2_processor

from collections import defaultdict

# -- Code by Gemini https://share.gemini.google/ei7zrfjjPmFo --
CACHE_SCHEMA_VERSION = 1


def default_cache_dir(app_name: str = "ovrhdet") -> Path:
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / app_name


def _make_cache_key(
    nuim_version: str, extra_config: Optional[Dict[str, Any]] = None,
) -> str:
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "nuim_version": nuim_version,
        "extra": extra_config or {},
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8"),
    ).hexdigest()[:12]
    return f"nuim_index_{nuim_version}_s{CACHE_SCHEMA_VERSION}_{digest}.pkl"


def _atomic_write_pickle(target_path: Path, obj: Any) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent), prefix=f".{target_path.name}.",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def load_or_build_nuim_index(
    nuim_version: str,
    dataroot: str,
    cache_dir: Optional[str | Path] = None,
    extra_config: Optional[Dict[str, Any]] = None,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    cache_path = root / _make_cache_key(nuim_version, extra_config)
    lock_path = cache_path.with_suffix(".lock")

    if not force_rebuild and cache_path.exists():
        print("Loading NuImages index from cache")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    with FileLock(str(lock_path), timeout=60):
        if not force_rebuild and cache_path.exists():
            print("Loading NuImages index from cache")
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        print("Building NuImages index")

        nuim = NuImages(nuim_version, dataroot, verbose=False, lazy=False)

        sample_data_tokens: List[str] = []
        sample_log_tokens: List[str] = []
        sample_data_file_map: Dict[str, Dict[str, str]] = {}

        for sample in nuim.sample:
            sample_data_token = sample["key_camera_token"]
            sample_data = nuim.get("sample_data", sample_data_token)

            if sample_data is not None:
                sample_data_tokens.append(sample_data_token)
                sample_log_tokens.append(sample["log_token"])
                sample_data_file_map[sample_data_token] = {
                    "filename": sample_data["filename"],
                    "width": sample_data["width"],
                    "height": sample_data["height"],
                }

        sample_data_ann_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for object_ann in nuim.object_ann:
            sample_data_token = object_ann.get("sample_data_token")
            if sample_data_token is None or sample_data_token not in sample_data_tokens:
                continue
            else:
                sample_data_ann_map[sample_data_token].append({
                    "bbox": object_ann["bbox"],
                    "category_token": object_ann["category_token"],
                })

        index_data = {
            "sample_data_tokens": sample_data_tokens,
            "sample_log_tokens": sample_log_tokens,
            "sample_data_file_map": sample_data_file_map,
            "sample_data_ann_map": sample_data_ann_map,
            "category_name_token_map": {item['name']: item['token'] for item in
                nuim.category},
        }

        _atomic_write_pickle(cache_path, index_data)
        return index_data


# -- /Code by Gemini https://share.gemini.google/ei7zrfjjPmFo --


def get_train_val_dataset(
    dataroot: str,
    cache_dir: str | None = None,
    force_rebuild: bool = False,
) -> Tuple[NuImagesForOWLv2Wrapper, NuImagesForOWLv2Wrapper]:
    """
    Gets the training/validation datasets.

    :param dataroot: The root path of the NuImages dataset.
    :param cache_dir: Directory for where to store the cache for the dataset index.
    :param force_rebuild: Whether to force rebuilding the dataset index, ignoring
                          existing caches.
    :return: Training and validation dataset.
    """
    nuim_version = "v1.0-train"

    # Load or build an index for NuImages
    index_data = load_or_build_nuim_index(
        nuim_version=nuim_version,
        dataroot=dataroot,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
    )

    sample_data_tokens = index_data["sample_data_tokens"]
    sample_log_tokens = index_data["sample_log_tokens"]

    # Shuffle the dataset, such that the samples are grouped by their recording sessions
    gss = GroupShuffleSplit(n_splits=1, train_size=0.85, random_state=45)

    train_idc, val_idc = next(gss.split(sample_data_tokens, groups=sample_log_tokens))

    sample_data_tokens = np.array(sample_data_tokens)

    train_sample_data_tokens = sample_data_tokens[train_idc].tolist()
    val_sample_data_tokens = sample_data_tokens[val_idc].tolist()

    train_ds = NuImagesForOWLv2Wrapper(
        nuim_version,
        dataroot,
        index_data=index_data,
        cache_dir=cache_dir,
        sample_data_tokens=train_sample_data_tokens,
        phase='train',
    )
    val_ds = NuImagesForOWLv2Wrapper(
        nuim_version,
        dataroot,
        index_data=index_data,
        cache_dir=cache_dir,
        sample_data_tokens=val_sample_data_tokens,
        phase='val',
    )

    return train_ds, val_ds


def get_test_dataset(
    dataroot: str,
    cache_dir: str | None = None,
    force_rebuild: bool = False,
) -> NuImagesForOWLv2Wrapper:
    """
    Gets the test dataset.

    :param dataroot: The root path of the NuImages dataset.
    :param cache_dir: Directory for where to store the cache for the dataset index.
    :param force_rebuild: Whether to force rebuilding the dataset index, ignoring
                          existing caches.
    :return: Test dataset.
    """
    nuim_version = "v1.0-val"

    # Load or build an index for NuImages
    index_data = load_or_build_nuim_index(
        nuim_version=nuim_version,
        dataroot=dataroot,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
    )

    sample_data_tokens = index_data["sample_data_tokens"]

    test_ds = NuImagesForOWLv2Wrapper(
        nuim_version,
        dataroot,
        index_data=index_data,
        cache_dir=cache_dir,
        sample_data_tokens=sample_data_tokens,
        phase='test',
    )

    return test_ds


def get_mini_dataset(
    dataroot: str,
    cache_dir: str | None = None,
    force_rebuild: bool = False,
) -> NuImagesForOWLv2Wrapper:
    """
    Gets the mini dataset.

    :param dataroot: The root path of the NuImages dataset.
    :param cache_dir: Directory for where to store the cache for the dataset index.
    :param force_rebuild: Whether to force rebuilding the dataset index, ignoring
                          existing caches.
    :return: Mini dataset.
    """
    nuim_version = "v1.0-mini"

    # Load or build an index for NuImages
    index_data = load_or_build_nuim_index(
        nuim_version=nuim_version,
        dataroot=dataroot,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
    )

    sample_data_tokens = index_data["sample_data_tokens"]

    mini_ds = NuImagesForOWLv2Wrapper(
        nuim_version,
        dataroot,
        index_data=index_data,
        cache_dir=cache_dir,
        sample_data_tokens=sample_data_tokens,
        phase='mini',
    )

    return mini_ds


class NuImagesForOWLv2Wrapper(Dataset):
    name_query_map = {
        "animal": [
            "a photo of an animal",
        ],
        "flat.driveable_surface": None,
        "human.pedestrian.adult": [
            "a photo of a person",
            "a photo of a pedestrian",
            "a photo of an adult",
        ],
        "human.pedestrian.child": [
            "a photo of a person",
            "a photo of a pedestrian",
            "a photo of a child",
        ],
        "human.pedestrian.construction_worker": [
            "a photo of a person",
            "a photo of a pedestrian",
            "a photo of a construction worker",
        ],
        "human.pedestrian.personal_mobility": [
            "a photo of a person",
            "a photo of a pedestrian",
            "a photo of a person on a skateboard, scooter or segway",
        ],
        "human.pedestrian.police_officer": [
            "a photo of a person",
            "a photo of a pedestrian",
            "a photo of a police officer",
        ],
        "human.pedestrian.stroller": [
            "a photo of a stroller",
        ],
        "human.pedestrian.wheelchair": [
            "a photo of a wheelchair",
        ],
        "movable_object.barrier": [
            "a photo of a movable barrier",
        ],
        "movable_object.debris": [
            "a photo of road debris or trash",
        ],
        "movable_object.pushable_pullable": [
            "a photo of something pushable or pullable",
        ],
        "movable_object.trafficcone": [
            "a photo of a moveable traffic cone",
        ],
        "static_object.bicycle_rack": [
            "a photo of a bicycle rack",
        ],
        "vehicle.bicycle": [
            "a photo of a vehicle",
            "a photo of a bicycle",
        ],
        "vehicle.bus.bendy": [
            "a photo of a vehicle",
            "a photo of a bus",
            "a photo of an articulated bendy bus",
        ],
        "vehicle.bus.rigid": [
            "a photo of a vehicle",
            "a photo of a bus",
            "a photo of a rigid single-unit bus",
        ],
        "vehicle.car": [
            "a photo of a vehicle",
            "a photo of a car",
        ],
        "vehicle.construction": [
            "a photo of a vehicle",
            "a photo of a construction vehicle",
        ],
        "vehicle.ego": None,
        "vehicle.emergency.ambulance": [
            "a photo of a vehicle",
            "a photo of an emergency vehicle",
            "a photo of an ambulance",
        ],
        "vehicle.emergency.police": [
            "a photo of a vehicle",
            "a photo of an emergency vehicle",
            "a photo of a police vehicle",
        ],
        "vehicle.motorcycle": [
            "a photo of a vehicle",
            "a photo of a motorcycle",
        ],
        "vehicle.trailer": [
            "a photo of a vehicle",
            "a photo of a trailer",
        ],
        "vehicle.truck": [
            "a photo of a vehicle",
            "a photo of a truck",
        ],
    }

    def __init__(
        self,
        nuim_version,
        nuim_dataroot,
        index_data=None,
        cache_dir=None,
        sample_data_tokens=None,
        phase=None,
        force_rebuild=False,
    ):
        super().__init__()
        self.phase = phase
        self.nuim_version = nuim_version
        self.nuim_dataroot = nuim_dataroot

        if index_data is None:
            # Build an index for NuImages, if none provided
            index_data = load_or_build_nuim_index(
                nuim_version=nuim_version,
                dataroot=nuim_dataroot,
                cache_dir=cache_dir,
                force_rebuild=force_rebuild,
            )

        if sample_data_tokens is None:
            # Get tokens from index, if none provided
            sample_data_tokens = index_data["sample_data_tokens"]

        self.sample_data_tokens = sample_data_tokens
        self.sample_data_ann_map = index_data["sample_data_ann_map"]
        self.sample_data_file_map = index_data["sample_data_file_map"]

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

        name_token_map = index_data["category_name_token_map"]

        # Get a mapping between NuImages label tokens and multi-hot vectors
        self.category_token_vector_map = {}
        for k, v in self.name_query_map.items():
            label_multi_hot = torch.zeros((self.num_queries,))

            if v is not None:
                for name_query in v:
                    query_idx = self.queries.index(name_query)

                    # Make a one-hot label vector and add it to the multi-hot label
                    # vector for the category.
                    label_multi_hot += F.one_hot(
                        torch.tensor(query_idx),
                        self.num_queries,
                    ).to(dtype=torch.float32)

                self.category_token_vector_map[name_token_map[k]] = label_multi_hot
            else:
                self.category_token_vector_map[name_token_map[k]] = None

    def collate_fn(self, batch):
        input_ids = torch.stack(
            [item["input_ids"] for item in batch],
        ).reshape(len(batch) * self.num_queries, -1)

        attention_mask = torch.stack(
            [item["attention_mask"] for item in batch],
        ).reshape(len(batch) * self.num_queries, -1)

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
            "target_bbox": bbox,
        }

        return inp, target

    def __len__(self):
        return len(self.sample_data_tokens)

    def __getitem__(self, index):
        # Gather data of sample
        sample_data_token = self.sample_data_tokens[index]
        file_data = self.sample_data_file_map[sample_data_token]
        image = decode_image(os.path.join(self.nuim_dataroot, file_data["filename"]))
        annotations = self.sample_data_ann_map[sample_data_token]

        # Get label vectors and filter by validity
        label_vectors = [
            self.category_token_vector_map[ann['category_token']]
            for ann in annotations
            if self.category_token_vector_map[ann['category_token']] is not None
        ]

        if len(label_vectors) != 0:
            label_tensor = torch.stack(label_vectors)
        else:
            label_tensor = torch.zeros((0, self.num_queries))

        # Get bounding-boxes and filter by validity
        bbox = torch.tensor(
            [
                ann['bbox']
                for ann in annotations
                if self.category_token_vector_map[ann['category_token']] is not None
            ],
            dtype=torch.float32,
        )

        # Normalize bounding-boxes with the maximum of width and height of image,
        # because OWLv2 returns bounding-boxes at this scale
        if 0 not in bbox.shape:
            denom = float(max(file_data["width"], file_data["height"]))
            bbox = bbox_corner2center(bbox)
            bbox[:, [0, 2]] = bbox[:, [0, 2]] / denom
            bbox[:, [1, 3]] = bbox[:, [1, 3]] / denom

        # Process input and add ground-truth
        output = self.processor(images=image, return_tensors="pt")

        # Add text inputs and annotations to output
        output.update(self.text_input)
        output.update(bbox=bbox, labels=label_tensor, image=image)

        return output
