import pytest
import torch
import torch.nn.functional as F

from ovrhdet.utils.losses import HungarianLoss

devices = [torch.device("cpu")]
devices.extend([torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())])


def to_device(data: tuple, device):
    for item in data:
        for k, v in item.items():
            if isinstance(v, list):
                item[k] = [
                    tensor.to(device).detach().requires_grad_(True)
                    if k.startswith("pred") else tensor.to(device).detach()
                    for tensor in v
                ]
            else:
                item[k] = v.to(device).detach().requires_grad_(True) if k.startswith("pred") else v.to(device).detach()
    return data


# --- ARRANGE ---
@pytest.fixture
def loss_fcn():
    return HungarianLoss(
        class_cost_w = 0.5,
        giou_cost_w = 0.5,
        l1_cost_w = 0.5,
        focal_alpha = 0.5,
        focal_gamma = 0.5,
        class_loss_w = 0.5,
        giou_loss_w = 0.5,
        l1_loss_w = 0.5
    )


def generate_random_valid(params):
    """
    Generates random valid samples for HungarianLoss.

    :param params: Parameter tuple of (batch_size, num_predictions, num_classes, max_num_targets)
    :return: Prediction and target
    """
    batch_size, num_predictions, num_classes, max_num_targets = params

    target_sizes = torch.randint(1, max_num_targets + 1, (batch_size, )).tolist()

    prediction = {
        "pred_logits": torch.rand((batch_size, num_predictions, num_classes + 1), requires_grad=True),
        "pred_bbox": torch.rand((batch_size, num_predictions, 4), requires_grad=True)
    }
    target_labels = [
        torch.concatenate(
            (torch.zeros((target_sizes[i], 1)), torch.randint(0, 2, (target_sizes[i], num_classes))),
            dim=-1
        )
        for i in range(batch_size)
    ]

    target = {
        "target_labels": target_labels,
        "target_bbox": [torch.rand((target_sizes[i], 4)) for i in range(batch_size)]
    }

    return prediction, target


def generate_empty_gt(params):
    """
    Generates random samples with no ground-truth objects.

    :param params: Parameter tuple of (batch_size, num_predictions, num_classes)
    :return: Prediction and target
    """
    batch_size, num_predictions, num_classes = params

    prediction = {
        "pred_logits": torch.rand((batch_size, num_predictions, num_classes + 1), requires_grad=True),
        "pred_bbox": torch.rand((batch_size, num_predictions, 4), requires_grad=True)
    }
    target = {
        "target_labels": [torch.randint(0, 2, (0, num_classes + 1), dtype=torch.float32) for _ in range(batch_size)],
        "target_bbox": [torch.rand((0, 4)) for _ in range(batch_size)]
    }

    return prediction, target


def generate_zero_loss(params):
    """
    Generates valid samples that must return a loss of 0 in HungarianLoss. HungarianLoss should ignore that more
    predictions are available than targets.

    :param params: Parameter tuple of (batch_size, num_predictions, num_classes, max_num_targets)
    :return: Prediction and target
    """
    batch_size, num_predictions, num_classes, max_num_targets = params

    target_sizes = torch.randint(1, max_num_targets + 1, (batch_size,)).tolist()

    prediction = {
        "pred_logits": torch.rand((batch_size, num_predictions, num_classes + 1), requires_grad=True),
        "pred_bbox": torch.rand((batch_size, num_predictions, 4), requires_grad=True)
    }

    pred_labels = torch.max(prediction["pred_logits"][..., 1:], dim=-1).indices + 1

    target_labels = []
    target_bbox = []
    for i in range(batch_size):
        keep_idc = torch.randperm(num_predictions)[0:target_sizes[i]]

        example_target_label_idx = pred_labels[i, keep_idc].detach().requires_grad_(False)
        example_target_bbox = prediction["pred_bbox"][i, keep_idc, :].detach().requires_grad_(False)

        target_labels.append(F.one_hot(example_target_label_idx, num_classes + 1).to(dtype=torch.float32))
        target_bbox.append(example_target_bbox)

    target = {"target_labels": target_labels, "target_bbox": target_bbox}

    return prediction, target


def generate_non_zero_loss(params):
    """
    Generates valid samples that must return a loss strictly greater than 0 in HungarianLoss.

    :param params: Parameter tuple of (batch_size, num_predictions, num_classes, num_targets)
    :return: Prediction and target
    """
    batch_size, num_predictions, num_classes, max_num_targets = params

    prediction = {
        "pred_logits": torch.rand((batch_size, num_predictions, num_classes + 1), requires_grad=True),
        "pred_bbox": torch.rand((batch_size, num_predictions, 4), requires_grad=True)
    }

    gt_labels = torch.max(prediction["pred_logits"][..., 1:], dim=-1).indices + 1

    signs = torch.tensor([-1, 1])

    # Force ground-truth labels and bounding-boxes to be different from predicted ones

    # Get direction to shift the label index. If an index is below half, shift upwards and vice versa.
    label_sign_idx = (gt_labels < ((num_classes + 1) / 2)).to(dtype=torch.int32)
    label_perturbation_signs = signs[label_sign_idx]

    # Get random label perturbations
    label_perturbation = torch.randint(1, 3, (batch_size, num_predictions)) * label_perturbation_signs

    # Shift labels randomly and clamp to stay within the number of classes
    gt_labels = torch.clamp(gt_labels + label_perturbation, 1, num_classes)

    # Get direction to shift bounding boxes
    bbox_sign_idx = (prediction["pred_bbox"] < 0.5).to(dtype=torch.int32)
    bbox_perturbation_signs = signs[bbox_sign_idx]

    # Get random bbox perturbations
    bbox_perturbation = torch.rand((batch_size, num_predictions, 4)) * bbox_perturbation_signs

    # Shift bounding-boxes randomly
    gt_bbox = torch.clamp(prediction["pred_bbox"] + bbox_perturbation, 0, 1)

    target_sizes = torch.randint(1, max_num_targets + 1, (batch_size,)).tolist()

    target_labels = []
    target_bbox = []

    for i in range(batch_size):
        keep_idc = torch.randperm(num_predictions)[0:target_sizes[i]]

        example_target_label_idx = gt_labels[i, keep_idc].detach().requires_grad_(False)
        example_target_bbox = gt_bbox[i, keep_idc, :].detach().requires_grad_(False)

        target_labels.append(F.one_hot(example_target_label_idx, num_classes + 1).to(dtype=torch.float32))
        target_bbox.append(example_target_bbox)

    target = {"target_labels": target_labels, "target_bbox": target_bbox}

    return prediction, target


def generate_zeros(params):
    """
    Generates samples containing only zeros.

    :param params: Parameter tuple of (batch_size, num_predictions, num_classes, num_targets)
    :return: Prediction and target
    """
    batch_size, num_predictions, num_classes, max_num_targets = params

    target_sizes = torch.randint(1, max_num_targets + 1, (batch_size,)).tolist()

    prediction = {
        "pred_logits": torch.zeros((batch_size, num_predictions, num_classes), requires_grad=True),
        "pred_bbox": torch.zeros((batch_size, num_predictions, 4), requires_grad=True)
    }
    target = {
        "target_labels": [torch.zeros((target_sizes[i], num_classes)) for i in range(batch_size)],
        "target_bbox": [torch.zeros((target_sizes[i], 4)) for i in range(batch_size)]
    }

    return prediction, target


def generate_high_values(params):
    """
    Generates samples containing high values. Ground-truth query indices are kept at num_classes.

    :param params: Parameter tuple of (batch_size, num_predictions, num_classes, num_targets)
    :return: Prediction and target
    """
    batch_size, num_predictions, num_classes, max_num_targets = params

    target_sizes = torch.randint(1, max_num_targets + 1, (batch_size,)).tolist()

    high_value = 1e6

    prediction = {
        "pred_logits": torch.ones((batch_size, num_predictions, num_classes), requires_grad=True) * high_value,
        "pred_bbox": torch.ones((batch_size, num_predictions, 4), requires_grad=True) * high_value
    }
    target = {
        "target_labels": [torch.ones((target_sizes[i], num_classes)) for i in range(batch_size)],
        "target_bbox": [torch.ones((target_sizes[i], 4)) * high_value for i in range(batch_size)]
    }

    return prediction, target


# Dictionary for accessing sample generators with fixtures
sample_generators = {
    "random_valid_samples": generate_random_valid,
    "empty_gt_samples": generate_empty_gt,
    "zero_loss_samples": generate_zero_loss,
    "non_zero_loss_samples": generate_non_zero_loss,
    "zeros_samples": generate_zeros,
    "high_values_samples": generate_high_values,
}

# --- ACT & ASSERT ---

# Test scenarios randomly chosen with realistic edge cases
generic_scenarios = [
    ("random_valid_samples", (1, 2, 2, 1)),
    ("random_valid_samples", (5, 20, 10, 15)),
    ("empty_gt_samples", (5, 20, 10)),
    ("zero_loss_samples", (3, 10, 5, 10)),
    ("zeros_samples", (3, 10, 5, 10)),
    ("high_values_samples", (3, 10, 5, 10))
]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("generator_name, params", generic_scenarios)
def test_loss_shape_and_type(loss_fcn, device, generator_name, params):
    """
    Tests the loss function, if it returns the correct datatype on all samples.

    :param loss_fcn: Loss function to test.
    :param device: The device to run the test on.
    :param generator_name: Which type of samples to generate.
    :param params: Parameters for generating samples. Format: (batch_size, num_predictions, num_classes, num_targets)
    """
    prediction, target = to_device(sample_generators[generator_name](params), device)

    # Act
    loss = loss_fcn(prediction, target)

    # Assert
    assert loss.shape == torch.Size([])
    assert loss.dtype in [torch.float16, torch.float32, torch.float64]


# Test scenarios randomly chosen with realistic edge cases
test_zero_loss_scenarios = [
    ("zero_loss_samples", (3, 10, 5, 10)),
    ("zero_loss_samples", (1, 20, 1, 10)),
    ("zero_loss_samples", (5, 1, 20, 1)),
]


# TODO: Add zero loss test. The current implementation of zero_loss_samples would not return zero loss, because
#  cross-entropy would require a great contrast between prediction logits.
# @pytest.mark.parametrize("device", tuple(devices))
# @pytest.mark.parametrize("generator_name, params", test_zero_loss_scenarios)
# def test_zero_loss(loss_fcn, device, generator_name, params):
#     """
#     Tests the loss function, if it returns 0 when it should.
#
#     :param loss_fcn: Loss function to test.
#     :param device: Device to run the test on.
#     :param generator_name: Type of samples to generate.
#     :param params: Parameters for generating samples. Format: (batch_size, num_predictions, num_classes, num_targets)
#     """
#     prediction, target = to_device(sample_generators[generator_name](params), device)
#
#     # Act
#     loss = loss_fcn(prediction, target)
#
#     # Assert
#     assert loss.shape == torch.Size([])
#     assert torch.isclose(loss, torch.tensor(0.0))


# Test scenarios randomly chosen with realistic edge cases
test_non_zero_loss_scenarios = [
    ("non_zero_loss_samples", (3, 10, 5, 10)),
    ("non_zero_loss_samples", (1, 20, 1, 10)),
    ("non_zero_loss_samples", (10, 1, 20, 1)),
]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("generator_name, params", test_non_zero_loss_scenarios)
def test_non_zero_loss(loss_fcn, device, generator_name, params):
    """
    Tests the loss function, if it returns non-0 when it should.

    :param loss_fcn: Loss function to test.
    :param device: Device to run the test on.
    :param generator_name: Type of samples to generate.
    :param params: Parameters for generating samples. Format: (batch_size, num_predictions, num_classes, num_targets)
    """
    prediction, target = sample_generators[generator_name](params)

    # Act
    loss = loss_fcn(prediction, target)

    # Assert
    assert loss.shape == torch.Size([])
    assert loss > 0


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("generator_name, params", generic_scenarios)
def test_positive_loss(loss_fcn, device, generator_name, params):
    """
    Tests the loss function, if it returns >=0 on all samples.

    :param loss_fcn: Loss function to test.
    :param device: Device to run the test on.
    :param generator_name: Type of samples to generate.
    :param params: Parameters for generating samples. Format: (batch_size, num_predictions, num_classes, num_targets)
    """
    prediction, target = to_device(sample_generators[generator_name](params), device)

    # Act
    loss = loss_fcn(prediction, target)

    # Assert
    assert loss.shape == torch.Size([])
    assert loss >= 0
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("generator_name, params", generic_scenarios)
def test_loss_gradient_flow(loss_fcn, device, generator_name, params):
    """
    Tests the loss function, if it generates a gradient on its input when loss.backward() is called.

    :param loss_fcn: Loss function to test.
    :param device: Device to run the test on.
    :param generator_name: Type of samples to generate.
    :param params: Parameters for generating samples. Format: (batch_size, num_predictions, num_classes, num_targets)
    """
    prediction, target = sample_generators[generator_name](params)

    prediction_device, target_device = to_device((prediction, target), device)

    # Act
    loss = loss_fcn(prediction_device, target_device)
    loss.backward()

    # Assert
    assert loss.requires_grad
    for v in prediction.values():
        assert v.grad is not None
        assert torch.isfinite(v.grad).all()
