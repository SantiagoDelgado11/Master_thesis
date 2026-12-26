import os
import random

import numpy as np
import torch

from utils.torchvision_compat import patch_torchvision_fake_registration

patch_torchvision_fake_registration()

import torchvision


def save_checkpoint(state, filename="checkpoint.pth.tar"):
    """Save a training checkpoint atomically.

    The file is written to a temporary path and then renamed, so an interruption
    mid-write never leaves a truncated checkpoint in place of the previous one.
    """
    tmp_filename = f"{filename}.tmp"
    torch.save(state, tmp_filename, _use_new_zipfile_serialization=True)
    os.replace(tmp_filename, filename)
    print(f"Checkpoint saved to {filename}")


def save_images(images, path, **kwargs):
    if images.shape[0] == 2:
        images = images[0].unsqueeze(0)
    grid = torchvision.utils.make_grid(images, normalize=True, **kwargs)
    torchvision.utils.save_image(images, path)
    return grid


def set_seed(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_metrics(save_path):
    """Create the output folders of a run: sample images and the per-epoch loss log."""
    images_path = save_path + "/images"
    metrics_path = save_path + "/metrics"

    os.makedirs(images_path, exist_ok=True)
    os.makedirs(metrics_path, exist_ok=True)

    return images_path, metrics_path
