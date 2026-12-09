import torch


def bbox_center2corner(center_bbox: torch.Tensor) -> torch.Tensor:
    """
    Transforms bounding-boxes from center coordinates and patch size to corner
    coordinates.

    :param center_bbox: Bounding-boxes in [cx, cy, w, h] as a tensor of shape (..., 4).
    :type center_bbox: `torch.Tensor`

    :return: Bounding-boxes in [x1, y1, x2, y2] as a tensor of shape (..., 4).
    :rtype: `torch.Tensor`
    """
    corner_1 = center_bbox[..., :2] - (center_bbox[..., 2:] / 2)
    corner_2 = center_bbox[..., :2] + (center_bbox[..., 2:] / 2)
    corner_bbox = torch.concatenate((corner_1, corner_2), dim=-1)
    return corner_bbox


def bbox_corner2center(corner_bbox: torch.Tensor) -> torch.Tensor:
    """
    Transforms bounding-boxes from corner coordinates to center coordinates and patch
    size.

    :param corner_bbox: Bounding-boxes in [x1, y1, x2, y2] as a tensor of shape
                        (..., 4).
    :type corner_bbox: `torch.Tensor`

    :return: Bounding-boxes in [cx, cy, w, h] as a tensor of shape (..., 4).
    :rtype: `torch.Tensor`
    """
    hw = corner_bbox[..., 2:] - corner_bbox[..., :2]
    center = corner_bbox[..., :2] + (hw / 2)

    corner_bbox = torch.concatenate((center, hw), dim=-1)
    return corner_bbox
