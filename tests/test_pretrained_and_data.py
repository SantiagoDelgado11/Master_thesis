"""Tests of what lets the bank of solvers run on larger images with a published v_theta:
the matrix-free SPC operator, the two checkpoint formats and the image datasets.

    python -m pytest tests/test_pretrained_and_data.py

Nothing here downloads anything or needs trained weights.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from external.sdeflow_light.unet import UNet
from solvers.base_flow_solver import check_operator
from utils.datasets import load_split, validation_start
from utils.flow_matching import PNPFLOW_UNET, build_velocity_unet, load_velocity_model
from utils.ppo_utils import DEFAULT_VAL_START_IDX
from utils.SPC_model import FastSPCModel, SPCModel, build_spc_operator


# ---------------------------------------------------------------------------- operator
@pytest.mark.parametrize("side", [8, 16, 32])
@pytest.mark.parametrize("ordering", ["lowfreq", "natural"])
@pytest.mark.parametrize("ratio", [0.1, 0.5, 1.0])
def test_matrix_free_operator_equals_the_dense_one(side, ordering, ratio):
    dense, fast = SPCModel(side, ratio, ordering), FastSPCModel(side, ratio, ordering)
    x = torch.randn(3, 3, side, side, generator=torch.Generator().manual_seed(side))
    y = dense.forward_pass(x)
    assert fast.forward_pass(x).shape == y.shape == (3, dense.m, 3)
    assert torch.allclose(fast.forward_pass(x), y, atol=1e-5)
    assert torch.allclose(fast.transpose_pass(y), dense.transpose_pass(y), atol=1e-5)


@pytest.mark.parametrize("side", [128, 256])
def test_large_operator_has_orthonormal_rows(side):
    operator = build_spc_operator(side, 0.5)
    assert isinstance(operator, FastSPCModel)
    measurements = check_operator(operator.forward_pass, operator.transpose_pass, (2, 3, side, side))
    assert measurements == 3 * side * side // 2


def test_operator_factory_keeps_the_dense_operator_for_small_images():
    assert isinstance(build_spc_operator(32, 0.5), SPCModel)
    with pytest.raises(ValueError, match="power-of-two"):
        FastSPCModel(96, 0.5)


# ---------------------------------------------------------------------------- checkpoints
def test_pnpflow_checkpoint_is_recognised_and_loaded(tmp_path):
    """A bare state dict of the sdeflow-light U-Net, as published with PnP-Flow."""
    torch.manual_seed(0)
    net = UNet(input_channels=3, input_height=32, resamp_with_conv=True, **PNPFLOW_UNET)
    for parameter in net.parameters():  # the output layers start at zero: make v non-trivial
        if float(parameter.abs().sum()) == 0.0:
            torch.nn.init.normal_(parameter, std=0.05)
    path = tmp_path / "model_final.pt"
    torch.save(net.state_dict(), path)

    model = load_velocity_model(path, image_size=32, device="cpu")
    assert not model.training and model.time_scale == 1.0  # the network reads t in [0, 1]
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = net.eval()(x, torch.full((2,), 0.3))
        assert float(expected.abs().max()) > 0.0
        assert torch.allclose(model(x, 0.3), expected, atol=1e-6)

    # The attention layers depend on the image size: the wrong one is refused, not half-loaded.
    with pytest.raises(ValueError, match="image_size"):
        load_velocity_model(path, image_size=64, device="cpu")


def test_own_checkpoint_loads_without_unpickling_code(tmp_path):
    """Checkpoints of train_flow.py only hold tensors and plain types (weights_only=True)."""
    size = {"num_channels": 32, "num_res_blocks": 1, "num_heads": 1, "num_head_channels": -1, "dropout": 0.0}
    model = build_velocity_unet(image_size=32, **size)
    for parameter in model.parameters():
        if float(parameter.abs().sum()) == 0.0:
            torch.nn.init.normal_(parameter, std=0.05)
    path = tmp_path / "latest.pth.tar"
    torch.save({"epoch": 3, "model_state": model.net.state_dict(), "args": {**size, "time_scale": 1000.0}}, path)

    loaded = load_velocity_model(path, image_size=32, device="cpu")
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(loaded(x, 0.5), model.eval()(x, 0.5), atol=1e-6)


# ---------------------------------------------------------------------------- datasets
def write_images(folder, names, size=(40, 30)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for name in names:
        Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(folder / name)


def test_folder_dataset(tmp_path):
    for split, count in (("train", 3), ("val", 2), ("test", 1)):
        write_images(tmp_path / split / "any" / "depth", [f"{split}_{i}.png" for i in range(count)])
    train = load_split("folder", tmp_path, "train", image_size=16)
    assert len(train) == 3 and len(load_split("folder", tmp_path, "val", 16)) == 2
    image, _ = train[0]
    assert image.shape == (3, 16, 16) and 0.0 <= float(image.min()) and float(image.max()) <= 1.0
    with pytest.raises(FileNotFoundError):
        load_split("folder", tmp_path / "missing", "train", 16)


def test_celeba_dataset_follows_the_partition_file(tmp_path):
    names = [f"{i:06d}.jpg" for i in range(1, 7)]
    write_images(tmp_path / "img_align_celeba", names, size=(178, 218))
    rows = ["image_id,partition"] + [f"{name},{partition}" for name, partition in zip(names, "000112")]
    (tmp_path / "list_eval_partition.csv").write_text("\n".join(rows), encoding="utf-8")

    sizes = [len(load_split("celeba", tmp_path, split, 128)) for split in ("train", "val", "test")]
    assert sizes == [3, 2, 1]
    assert load_split("celeba", tmp_path, "test", 128)[0][0].shape == (3, 128, 128)


def test_afhq_cat_dataset(tmp_path):
    write_images(tmp_path / "val" / "cat", ["a.jpg", "b.jpg"], size=(64, 64))
    dataset = load_split("afhq_cat", tmp_path, "val", 32)
    assert len(dataset) == 2 and dataset[1][0].shape == (3, 32, 32)
    with pytest.raises(FileNotFoundError, match="test"):
        load_split("afhq_cat", tmp_path, "test", 32)


def test_validation_images_of_each_dataset():
    assert validation_start("cifar10") == DEFAULT_VAL_START_IDX  # CIFAR-10 validates on its test split
    assert validation_start("celeba") == 0
    with pytest.raises(ValueError, match="32"):
        load_split("cifar10", "data", "val", image_size=128)
