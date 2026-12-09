import torch
from typing import List, Tuple, Dict

def multi_hot2labels_scores_boxes(
    batch_scores: List[torch.Tensor],
    batch_boxes: List[torch.Tensor],
    threshold: float = 0.1
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """
    Expands a batch of multi-hot labels into one-hot labels and broadcasts the
    corresponding boxes.

    :param batch_scores: List of tensors of shape (m, n), where len(batch_scores) is
                         the batch size.
    :param batch_boxes: List of tensors of shape (m, 4), where len(batch_boxes) is
                        the batch size.
    :param threshold: The threshold applied to batch_multi_hot_labels to get binary
                      label vectors.
    :return: A batch with label scores, broadcasted boxes and label indices.
    """

    assert 0.0 < threshold < 1.0

    device = batch_scores[0].device

    label_scores = []
    boxes = []
    labels = []

    for s, b in zip(batch_scores, batch_boxes):
        multi_hot_labels = s > threshold

        preds_with_objects = multi_hot_labels.any(dim=-1)

        multi_hot_labels = multi_hot_labels[preds_with_objects, :]
        s = s[preds_with_objects, ...]
        b = b[preds_with_objects, ...]

        scores_agg = []
        boxes_agg = []
        labels_agg = []

        for multi_hot_label, score, box in zip(multi_hot_labels, s, b):
            indices = torch.nonzero(multi_hot_label).squeeze(dim=-1)

            box_expanded = box[None, ...].broadcast_to((indices.shape[0], 4))

            scores_agg.extend(score[indices].unbind(dim=0))
            boxes_agg.extend(box_expanded.unbind(dim=0))
            labels_agg.extend(indices.unbind(dim=0))

        label_scores.append(
            torch.stack(scores_agg)
            if len(scores_agg) > 0 else torch.zeros((0,), device=device),
        )
        boxes.append(
            torch.stack(boxes_agg)
            if len(scores_agg) > 0 else torch.zeros((0, 4), device=device),
        )
        labels.append(
            torch.stack(labels_agg)
            if len(scores_agg) > 0 else torch.zeros((0,), device=device),
        )

    return label_scores, boxes, labels


def process_multi_label_for_map(
    pred: Dict[str, torch.Tensor],
    target: Dict[str, List[torch.Tensor]],
    threshold: float = 0.1,
) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    """
    Formats multi-hot label vectors from OWLv2 object detection, such that
    MeanAveragePrecision from torchvision.detection.mean_ap can be applied. This
    requires splitting multi-hot labels into multiple one-hot labels assigning the same
    bounding-box to each new label vector. This needs to be done to both predictions and
    targets.

    :param pred: The label and box predictions of OWLv2 containing following keys:
        ``"pred_logits"``: The class prediction logits as a tensor of shape
                       (batch_size, N, classes).
        ``"pred_bbox"``: The bounding-box predictions as a tensor of shape
                     (batch_size, N, 4).
    :param target: The ground-truth boxes and labels, containing following keys:
        ``"target_labels"``: The ground-truth labels as multi-hot vectors as a list of
                         tensors of shape (M, classes).
        ``"target_bbox"``: The ground-truth bounding-boxes as a list of tensors of shape
                       (M, 4).
    :param threshold: The threshold at which a score counts as a label.

    :return: A tuple of dictionaries. The first dictionary contains the following keys:
        ``"boxes"``: Image bounding boxes in the provided format.
        ``"scores"``: The confidence in the prediction.
        ``"labels"``: Indexes of the classes predicted by the model on the image.
    The second dictionary contains the following keys:
        ``"boxes"``: Ground-Truth bounding-boxes.
        ``"labels"``: Ground-Truth indices of classes.
    """
    pred_logits = pred["pred_logits"].clone()
    pred_bbox = pred["pred_bbox"].clone()

    target_labels = [label.clone() for label in target["target_labels"]]
    target_bbox = [bbox.clone() for bbox in target["target_bbox"]]

    batch_size = len(pred_logits)

    pred_scores = pred_logits.sigmoid()

    pred_label_scores, pred_bbox, pred_label_idc = multi_hot2labels_scores_boxes(
        pred_scores,
        pred_bbox,
        threshold,
    )

    _, target_bbox, target_label_idc = multi_hot2labels_scores_boxes(
        target_labels,
        target_bbox,
    )

    pred = [
        {
            "boxes": pred_bbox[i],
            "scores": pred_label_scores[i],
            "labels": pred_label_idc[i],
        }
        for i in range(batch_size)
    ]

    target = [
        {
            "boxes": target_bbox[i],
            "labels": target_label_idc[i],
        }
        for i in range(batch_size)
    ]

    return pred, target
