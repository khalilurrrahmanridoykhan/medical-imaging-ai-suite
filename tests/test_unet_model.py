import torch

from localization.ultrasound_unet.model import DiceLoss, build_model


def test_unet_output_shape_matches_input_spatial_size():
    model = build_model(base_channels=4)  # small, for a fast test
    model.eval()
    x = torch.rand(2, 1, 64, 64)

    with torch.no_grad():
        logits = model(x)

    assert logits.shape == (2, 1, 64, 64)


def test_unet_requires_size_divisible_by_16():
    # 4 pooling stages halve the spatial size 4 times; an input not
    # divisible by 16 would misalign the skip-connection concatenation.
    model = build_model(base_channels=4)
    model.eval()
    x = torch.rand(1, 1, 48, 48)

    with torch.no_grad():
        logits = model(x)

    assert logits.shape == (1, 1, 48, 48)


def test_dice_loss_is_zero_for_a_perfect_prediction():
    target = torch.zeros(1, 1, 4, 4)
    target[0, 0, 1:3, 1:3] = 1.0
    # Large-magnitude logits so sigmoid(logits) is ~exactly the target.
    logits = (target * 2 - 1) * 20

    loss = DiceLoss()(logits, target)

    assert loss.item() < 1e-3


def test_dice_loss_is_near_one_for_an_inverted_prediction():
    target = torch.zeros(1, 1, 4, 4)
    target[0, 0, 1:3, 1:3] = 1.0
    logits = (1 - target * 2) * 20  # confidently predicts the opposite of target

    loss = DiceLoss()(logits, target)

    assert loss.item() > 0.9
