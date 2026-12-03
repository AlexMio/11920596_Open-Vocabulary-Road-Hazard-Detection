import torch.nn as nn
import torch.nn.functional as F
import torch
from scipy.optimize import linear_sum_assignment
from typing import Tuple, List, Optional, Union


def focal_sigmoid_cost(
        logit: torch.Tensor,
        alpha: float,
        gamma: float
) -> torch.Tensor:
    """
    Computes the classification cost.

    Relevant code from https://github.com/google-research/scenic/blob/main/scenic/projects/owl_vit/losses.py

    Relevant code:
    https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/matcher.py#L76

    :param logit: Sigmoid classification logit(s).
    :param alpha: Alpha scaling factor for focal loss.
    :param gamma: Gamma scaling factor for focal loss.

    :return: Classification cost.
    """
    neg_cost_class = -F.logsigmoid(-logit) * (1 - alpha) * F.sigmoid(logit) ** gamma
    pos_cost_class = -F.logsigmoid(logit) * alpha * F.sigmoid(-logit) ** gamma

    return pos_cost_class - neg_cost_class


def focal_sigmoid_cross_entropy(
        logits: torch.Tensor,
        multi_hot_targets: torch.Tensor,
        alpha: float = 0.5,
        gamma: float = 2.0
) -> torch.Tensor:
    """
    Computes focal softmax cross-entropy given logits and targets.

    Relevant code from https://github.com/google-research/scenic/blob/main/scenic/model_lib/base_models/model_utils.py

    Focal loss as defined in https://arxiv.org/abs/1708.02002. Assuming y is the target vector and p is the predicted
    probability for the class, then:

    p_t = p if y == 1 and 1-p otherwise
    alpha_t = alpha if y == 1 and 1-alpha otherwise

    Focal loss = -alpha_t * (1-p_t)**gamma * log(p_t)

    NOTE: this is weighted unnormalized computation of loss that returns the loss of examples in the batch. If you are
          using it as a loss function, you can use the normalized version as:
    ```
        unnormalized_loss = focal_sigmoid_cross_entropy(...)
        if weights is not None:
            normalization = weights.sum()
        else:
            normalization = np.prod(multi_hot_targets.shape[:-1])
        loss = jnp.sum(unnormalized_loss) / (normalization + 1e-8)
    ```

    :param logits: Output of model in shape [..., num_classes].
    :param multi_hot_targets: Multi-hot vector of shape [..., num_classes].
    :param alpha: Balancing factor of the focal loss.
    :param gamma: Modulating factor of the focal loss.

    :return: The loss of the examples in the given batch.
    """
    loss = -(multi_hot_targets * F.logsigmoid(logits) + (1.0 - multi_hot_targets) * F.logsigmoid(-logits))

    p_t = torch.exp(-loss)
    loss *= (1 - p_t) ** gamma
    loss *= alpha * multi_hot_targets + (1 - alpha) * (1 - multi_hot_targets)

    return loss


def bbox_center2corner(center_bbox: torch.Tensor) -> torch.Tensor:
    """
    Transforms bounding-boxes from center coordinates and patch size to corner coordinates

    :param center_bbox: Bounding-boxes in [cx, cy, w, h] as a tensor of shape (..., 4).
    :type center_bbox: `torch.Tensor`

    :return: Bounding-boxes in [x1, y1, x2, y2] as a tensor of shape (..., 4).
    :rtype: `torch.Tensor`
    """
    corner_1 = center_bbox[..., :2] - (center_bbox[..., 2:] / 2)
    corner_2 = center_bbox[..., :2] + (center_bbox[..., 2:] / 2)
    corner_bbox = torch.concatenate((corner_1, corner_2), dim=-1)
    return corner_bbox


def iou(bbox_a: torch.Tensor, bbox_b: torch.Tensor, do_outer=False, eps=1e-7) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculates IoU between bounding boxes.

    :param bbox_a: Bounding-boxes in [x1, y1, x2, y2] as a tensor of shape (N, 4).
    :type bbox_a: `torch.Tensor`

    :param bbox_b: Bounding-boxes in [x1, y1, x2, y2] as a tensor of shape (M, 4),
    :type bbox_b: `torch.Tensor`

    :param do_outer: Whether to compute the outer version. If ``True``, computes the IoU of all combinations of
                     bonding boxes. If ``False``, the bounding-boxes are assumed to be matched and M must equal N.
    :type do_outer: `bool`

    :param eps: Small value to add to a divisor to avoid division by zero.
    :type eps: `float`

    :return: IoU value and bounding-box union area as a tuple of tensors of shape (N, M) when ``do_outer=True`` and of
             shape (N, ) when ``do_outer=False``.
    :rtype: `Tuple[torch.Tensor, torch.Tensor]`
    """
    assert torch.all(bbox_a[..., 2] >= bbox_a[..., 0]) and torch.all(bbox_a[..., 3] >= bbox_a[..., 1])
    assert torch.all(bbox_b[..., 2] >= bbox_b[..., 0]) and torch.all(bbox_b[..., 3] >= bbox_b[..., 1])

    if do_outer:
        bbox_a_temp = bbox_a.unsqueeze(-2)
        bbox_b_temp = bbox_b.unsqueeze(-3)

    else:
        assert bbox_a.shape[-2] == bbox_b.shape[-2], (
            f"Expecting matching numbers of boxes when do_outer=False, got {bbox_a.shape[-2]} and {bbox_b.shape[-2]}"
        )

        bbox_a_temp = bbox_a
        bbox_b_temp = bbox_b

    area_a = (bbox_a_temp[..., 2] - bbox_a_temp[..., 0]) * (bbox_a_temp[..., 3] - bbox_a_temp[..., 1])
    area_b = (bbox_b_temp[..., 2] - bbox_b_temp[..., 0]) * (bbox_b_temp[..., 3] - bbox_b_temp[..., 1])

    # Get the corner points of the intersection of a and b
    x1_i = torch.max(bbox_a_temp[..., 0], bbox_b_temp[..., 0])
    y1_i = torch.max(bbox_a_temp[..., 1], bbox_b_temp[..., 1])
    x2_i = torch.min(bbox_a_temp[..., 2], bbox_b_temp[..., 2])
    y2_i = torch.min(bbox_a_temp[..., 3], bbox_b_temp[..., 3])

    # Clamp the intersection box to a minimum of 0.0, since there is no area
    w_i = (x2_i - x1_i).clamp(min=0.0)
    h_i = (y2_i - y1_i).clamp(min=0.0)

    # Get area of intersection
    area_i = w_i * h_i

    union_area = area_a + area_b - area_i

    return area_i / (union_area + eps), union_area


def generalized_iou(bbox_a: torch.Tensor, bbox_b: torch.Tensor, do_outer=False, eps=1e-7):
    """
    Calculates generalized IoU based on https://giou.stanford.edu/

    :param bbox_a: Bounding-boxes in [x1, y1, x2, y2] as a tensor of shape (N, 4).
    :type bbox_a: `torch.Tensor`

    :param bbox_b: Bounding-boxes in [x1, y1, x2, y2] as a tensor of shape (M, 4).
    :type bbox_b: `torch.Tensor`

    :param do_outer: Whether to compute the outer version. If ``True``, computes the generalized IoU of all combinations
                     of bonding boxes. If ``False``, the bounding-boxes are assumed to be matched and M must equal N.
    :type do_outer: `bool`

    :param eps: Small value to add to a divisor to avoid division by zero.
    :type eps: `float`

    :return: Generalized IoU value as a tensor of shape (N, M) when ``do_outer=True`` and of shape (N, ) when
             ``do_outer=False``.
    :rtype: `torch.Tensor`
    """
    assert torch.all(bbox_a[..., 2] >= bbox_a[..., 0]) and torch.all(bbox_a[..., 3] >= bbox_a[..., 1])
    assert torch.all(bbox_b[..., 2] >= bbox_b[..., 0]) and torch.all(bbox_b[..., 3] >= bbox_b[..., 1])

    if do_outer:
        bbox_a_temp = bbox_a.unsqueeze(-2)
        bbox_b_temp = bbox_b.unsqueeze(-3)

    else:
        assert bbox_a.shape[-2] == bbox_b.shape[-2], (
            f"Expecting matching numbers of boxes when do_outer=False, got {bbox_a.shape[-2]} and {bbox_b.shape[-2]}"
        )

        bbox_a_temp = bbox_a
        bbox_b_temp = bbox_b

    # Get the corner points of the enclosing box
    x1_c = torch.min(bbox_a_temp[..., 0], bbox_b_temp[..., 0])
    y1_c = torch.min(bbox_a_temp[..., 1], bbox_b_temp[..., 1])
    x2_c = torch.max(bbox_a_temp[..., 2], bbox_b_temp[..., 2])
    y2_c = torch.max(bbox_a_temp[..., 3], bbox_b_temp[..., 3])

    # Clamp enclosing box to a minimum of 0.0, since there is no area
    w_c = (x2_c - x1_c).clamp(min=0.0)
    h_c = (y2_c - y1_c).clamp(min=0.0)

    # Get area of enclosing box
    area_c = w_c * h_c

    iou_value, union_area = iou(bbox_a, bbox_b, do_outer)

    return iou_value - ((area_c - union_area) / (area_c + eps))


def l1_loss_fcn(pred_bbox, gt_bbox, do_outer=False):
    """
    Calculates L1-Loss.

    :param pred_bbox: The bounding-box predictions as a tensor of shape (N, 4).
    :type pred_bbox: `torch.Tensor`

    :param gt_bbox: The ground-truth bounding-boxes as a tensor of shape (M, 4).
    :type gt_bbox: `torch.Tensor`

    :param do_outer: Whether to compute the outer version. If ``True``, computes the bounding-box loss of all
                     combinations of bonding boxes. If ``False``, the bounding-boxes are assumed to be matched and
                     M must equal N.
    :type do_outer: `bool`

    :return: The L1-loss as a tensor of shape (N, M) when ``do_outer=True`` and shape (N, ) when ``do_outer=False``.
    :rtype: `torch.Tensor`
    """
    if do_outer:
        l1_loss = (pred_bbox.unsqueeze(-2) - gt_bbox.unsqueeze(-3)).abs().mean(dim=-1)
    else:
        l1_loss = (pred_bbox - gt_bbox).abs().mean(dim=-1)

    return l1_loss


class HungarianLoss(nn.Module):
    """
    A reimplementation of the hungarian loss in PyTorch as described in DETR, but with modifications done in the
    implementation of OWL-ViT by Matthias Minderer et al. The repository
    https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit was used as a reference.
    """
    def __init__(
            self,
            class_cost_w,
            giou_cost_w,
            l1_cost_w,
            focal_alpha,
            focal_gamma,
            class_loss_w,
            giou_loss_w,
            l1_loss_w
    ):
        super().__init__()
        self.class_cost_w = class_cost_w
        self.giou_cost_w = giou_cost_w
        self.l1_cost_w = l1_cost_w
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

        self.class_loss_w = class_loss_w
        self.giou_loss_w = giou_loss_w
        self.l1_loss_w = l1_loss_w

    # def bbox_loss(self, pred_bbox, gt_bbox, do_outer=False):
    #     """
    #     Box Loss as introduced by the DETR.
    #
    #     :param pred_bbox: The bounding-box predictions as a tensor of shape (N, 4).
    #     :type pred_bbox: `torch.Tensor`
    #
    #     :param gt_bbox: The ground-truth bounding-boxes as a tensor of shape (M, 4).
    #     :type gt_bbox: `torch.Tensor`
    #
    #     :param do_outer: Whether to compute the outer version. If ``True``, computes the bounding-box loss of all
    #                      combinations of bonding boxes. If ``False``, the bounding-boxes are assumed to be matched and
    #                      M must equal N.
    #     :type do_outer: `bool`
    #
    #     :return: The linear combination of generalized IoU loss and L1 loss. A tensor of shape (N, M) when
    #              ``do_outer=True`` and shape (N, ) when ``do_outer=False``.
    #     :rtype: `torch.Tensor`
    #     """
    #     # Get the generalized IoU loss
    #     giou_loss = 1 - generalized_iou(pred_bbox, gt_bbox, do_outer)
    #
    #     # Get the L1 loss
    #     if do_outer:
    #         l1_loss = (pred_bbox.unsqueeze(-2) - gt_bbox.unsqueeze(-3)).abs().mean(dim=-1)
    #     else:
    #         l1_loss = (pred_bbox - gt_bbox).abs().mean(dim=-1)
    #
    #     # DETR says to normalize the loss by the number of objects in the batch and clamp to at least 1 object.
    #     # However, OWL-ViT doesn't.
    #     # num_objects = max(num_objects, torch.tensor(1))
    #
    #     return self.lambda_iou * giou_loss + self.lambda_l1 * l1_loss

    def class_loss(self, pred_logits, target_labels):
        """
        Computes the class loss from focal sigmoid loss.

        :param pred_logits: Prediction logits as a tensor of shape (N, num_queries).
        :type pred_logits: `torch.Tensor`

        :param target_labels: Ground-truth category one-/multi-hot vectors as a tensor of shape (M, num_queries).
        :type target_labels: `torch.Tensor`

        :return: Matching cost matrix as a tensor of shape (N, M).
        :rtype: `torch.Tensor`
        """
        # pred_prob = pred_logits.softmax(-1)
        #
        # num_predictions = pred_prob.shape[-2]
        # num_targets = gt_query_idc.shape[-1]
        #
        # # Expand shape of prediction probabilities and ground-truth query indices for broadcasting.
        # pred_prob_expanded = pred_prob[:, None, :]
        # gt_query_idc_expanded = gt_query_idc[None, :, None]
        #
        # # Broadcast prediction logits and ground-truth query indices to the same shape to apply gather.
        # broadcast_shape = (num_predictions, num_targets, -1)
        #
        # # Get probabilities of all combinations of predictions and ground-truth objects.
        # gt_query_probabilities = torch.gather(
        #     pred_prob_expanded.broadcast_to(broadcast_shape),
        #     dim=-1,
        #     index=gt_query_idc_expanded.broadcast_to(broadcast_shape)
        # )[..., 0]
        #
        # return -gt_query_probabilities

        class_cost = focal_sigmoid_cost(pred_logits, self.focal_alpha, self.focal_gamma)
        class_cost = torch.einsum('nl, ml->nm', class_cost, target_labels)

        return class_cost


    def get_assignments(self, pred_logits, pred_bbox, target_labels, target_bbox):
        """
        Gets assignments between predictions and targets.

        :param pred_logits: Prediction logits as a tensor of shape (batch_size, N, num_queries).
        :type pred_logits: `torch.Tensor`

        :param pred_bbox: Prediction bounding-boxes as [x1, y1, x2, y2] as a tensor of shape (batch_size, N, 4).
        :type pred_bbox: `torch.Tensor`

        :param target_labels: Ground-truth category one-/multi-hot vectors as a list of tensors of shape
                              (M, num_queries).
        :type target_labels: List[`torch.Tensor`]

        :param target_bbox: Ground-truth bounding-boxes as [x1, y1, x2, y2] as a list of tensors of shape (M, 4).
        :type target_bbox: List[`torch.Tensor`]

        :return: The assignments between predictions and ground-truth objects that minimize a cost matrix as a list of
                 tensors of shape (M, 2).
        :rtype: List[`torch.Tensor`]
        """
        batch_size = pred_logits.shape[0]

        with torch.no_grad():
            assignments = []
            for i in range(batch_size):
                n_labels_per_instance = torch.sum(target_labels[i][:, 1:], dim=-1)
                mask = n_labels_per_instance > 0  # [M, ]
                mask = mask[None, :]

                # Compute cost matrix
                class_cost = self.class_loss(pred_logits[i], target_labels[i])
                giou_cost = -generalized_iou(pred_bbox[i], target_bbox[i], do_outer=True)
                l1_cost = l1_loss_fcn(pred_bbox[i], target_bbox[i], do_outer=True)

                cost_matrix = self.class_cost_w * class_cost + self.giou_cost_w * giou_cost + self.l1_cost_w * l1_cost

                # Determine mask value dynamically
                cost_mask_value = torch.max(torch.where(mask, cost_matrix, -1e10), dim=0).values
                cost_mask_value = torch.max(cost_mask_value, dim=0).values

                # Special case
                all_masked = torch.all(~mask, dim=(0, 1))
                cost_mask_value = torch.where(~all_masked, cost_mask_value, torch.tensor(1.0))
                cost_mask_value = cost_mask_value[None, None] * 1.1 + 10.0

                cost_matrix = torch.where(mask, cost_matrix, cost_mask_value)

                # Get assignments
                pred_perm, gt_perm = linear_sum_assignment(cost_matrix.cpu().numpy())

                # Convert assignments to tensor and push to device
                pred_perm, gt_perm = torch.from_numpy(pred_perm), torch.from_numpy(gt_perm)
                assignment = torch.stack((pred_perm, gt_perm)).to(dtype=torch.long, device=pred_logits.device).T

                assignments.append(assignment)

        return assignments

    def forward(self, prediction, target):
        """
        :param prediction: A dictionary containing bounding-box and class predictions.
            Must contain keys:
            "pred_logits" (`torch.Tensor` of shape (batch_size, N, num_queries)):
                Logits of class predictions. Here, N is the number of predictions and num_queries is the number of
                queries representing the classes/categories to predict.
            "pred_bbox" (`torch.Tensor` of shape (batch_size, N, 4)):
                Centered bounding boxes [cx, cy, w, h] for all N predictions, with cx/cy being the center within [0, 1]
                coordinates and w/h being the width and height of a bounding box.
        :type prediction: `dict`

        :param target: A dictionary containing ground-truth bounding-boxes and labels.
            Must contain keys:
            "target_labels" (List[torch.Tensor of shape (M, num_queries)]):
                One-/Multi-hot vectors of the ground-truth label at a corresponding bounding box. Here, M is the number
                of labels and must be at most (N-1). M may be different for each item in the batch.
            "target_bbox" (List[`torch.Tensor` of shape (M, 4)]):
                Centered bounding boxes [cx, cy, w, h], with cx/cy being the center coordinates within [0, 1] and w/h
                being the width and height of a bounding box. M must be the same as M in "target_labels" at the same
                batch index.
        :type target: `dict`

        :return: Hungarian loss as a tensor of shape ().
        :rtype:`torch.Tensor`
        """
        pred_logits = prediction["pred_logits"]
        pred_bbox = bbox_center2corner(prediction["pred_bbox"])

        batch_size, num_queries = pred_logits.shape[0], pred_logits.shape[-1]

        target_labels = target["target_labels"]
        target_bbox = [bbox_center2corner(bbox) for bbox in target["target_bbox"]]

        device = pred_logits.device

        # Pad the labels and bounding-boxes with one null object (a placeholder for a non-object)
        null_label = F.one_hot(torch.tensor(0), num_queries)[None, :].to(dtype=torch.float32, device=device)
        null_bbox = torch.zeros((1, 4)).to(device=device)

        for i in range(batch_size):
            target_labels[i] = torch.concatenate((target_labels[i], null_label), dim=0)
            target_bbox[i] = torch.concatenate((target_bbox[i], null_bbox), dim=0)

        # Get assignments between prediction and target objects
        assignments = self.get_assignments(pred_logits, pred_bbox, target_labels, target_bbox)

        num_queries, num_predictions = pred_logits.shape[-1], pred_logits.shape[1]

        # Pad the matches such that the number of matches is N. The predictions with no match are assigned to the null
        # object.
        def pad_matches(match):
            num_matched = match.shape[0]
            if num_predictions > num_matched:
                def get_unmatched_indices(row, ind):
                    row[ind] = True

                    return torch.topk(torch.logical_not(row).to(dtype=torch.int32), k=num_predictions - num_matched)

                indices = torch.zeros((num_predictions, ), dtype=torch.bool, device=device)
                _, indices = get_unmatched_indices(indices, match[:, 0])
                indices = indices.unsqueeze(dim=1)

                pad_indices = torch.full(indices.shape, fill_value=num_matched - 1, device=device)

                padding = torch.concatenate((indices, pad_indices), dim=1)
                return torch.concatenate([match, padding], dim=0)

            return match

        assignments = [pad_matches(match) for match in assignments]

        # Compute the loss with the assignments
        ce_losses = []
        giou_losses = []
        l1_losses = []
        for i in range(batch_size):
            # Get permutations
            pred_permutation = assignments[i][:, 0]
            target_permutation = assignments[i][:, 1]

            # Get the number of labels without pad labels
            num_labels = target_labels[i][..., 1:].sum()

            # Get the number of targets without pad targets
            n_labels_per_instance = torch.sum(target_labels[i][..., 1:], dim=-1)
            target_not_padding = n_labels_per_instance > 0
            num_targets = torch.sum(target_not_padding, dim=0, dtype=torch.float32)

            target_not_padding = target_not_padding[target_permutation]

            # If there are no non-pad targets, let the normalization denominator be 1
            ce_denom = num_targets.where(num_targets >= 1, 1.0)
            b_denom = num_labels.where(num_labels >= 1, 1.0)

            example_ce_loss = focal_sigmoid_cross_entropy(
                pred_logits[i, pred_permutation, 1:],
                target_labels[i][target_permutation, 1:]
            )

            example_giou_loss = 1 - generalized_iou(
                pred_bbox[i, pred_permutation, :],
                target_bbox[i][target_permutation, :],
                do_outer=False
            )
            example_l1_loss = l1_loss_fcn(
                pred_bbox[i, pred_permutation, :],
                target_bbox[i][target_permutation, :],
                do_outer=False
            )

            example_giou_loss *= target_not_padding
            example_l1_loss *= target_not_padding

            ce_losses.append(example_ce_loss.sum() / ce_denom)
            giou_losses.append(example_giou_loss.sum() / b_denom)
            l1_losses.append(example_l1_loss.sum() / b_denom)

        ce_loss = torch.stack(ce_losses).mean()
        giou_loss = torch.stack(giou_losses).mean()
        l1_loss = torch.stack(l1_losses).mean()

        hungarian_loss = self.class_loss_w * ce_loss + self.giou_loss_w * giou_loss + self.l1_loss_w * l1_loss

        return hungarian_loss


if __name__ == "__main__":
    num_classes = 10

    num_predictions = 6
    num_targets = 4

    batch_size = 2

    pred_bbox = torch.rand((batch_size, num_predictions, 4), requires_grad=True)
    pred_logits = torch.rand((batch_size, num_predictions, num_classes), requires_grad=True)

    ordered_pred_bbox = torch.stack(
        (
            torch.min(pred_bbox[..., 0], pred_bbox[..., 2]),
            torch.min(pred_bbox[..., 1], pred_bbox[..., 3]),
            torch.max(pred_bbox[..., 0], pred_bbox[..., 2]),
            torch.max(pred_bbox[..., 1], pred_bbox[..., 3])
        ),
        dim=-1
    )

    prediction = {"pred_logits": pred_logits, "pred_bbox": ordered_pred_bbox}

    target_bbox = torch.rand((batch_size, num_targets, 4))
    target_labels = torch.randint(0, 2, (batch_size, num_targets, num_classes)).to(dtype=torch.float32)
    target_labels[..., 0] = 0

    target_bbox = torch.stack(
        (
            torch.min(target_bbox[..., 0], target_bbox[..., 2]),
            torch.min(target_bbox[..., 1], target_bbox[..., 3]),
            torch.max(target_bbox[..., 0], target_bbox[..., 2]),
            torch.max(target_bbox[..., 1], target_bbox[..., 3])
        ),
        dim=-1
    )

    target = {"target_labels": [label for label in target_labels], "target_bbox": [bbox for bbox in target_bbox]}

    loss_fcn = HungarianLoss(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
    loss = loss_fcn(prediction, target)
