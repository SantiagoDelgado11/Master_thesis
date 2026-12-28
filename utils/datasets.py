"""Image datasets of the scripts: CIFAR-10 and folders of images (CelebA, AFHQ-Cat or any other).

Every dataset returns ``(image, 0)`` with the image as a (C, H, W) tensor in [0, 1], like
torchvision's CIFAR10 with ``ToTensor``; the scripts map it to [-1, 1].

    dataset    --data_dir contains                                   preprocessing
    cifar10    cifar-10-batches-py (downloaded if missing)           none (32 x 32)
    celeba     img_align_celeba/ and list_eval_partition.csv|.txt    centre crop 178, resize
    afhq_cat   train/cat, val/cat and test/cat (or train, val, test)  resize
    folder     train/, val/ and test/ with images at any depth       resize short side, centre crop

CelebA and AFHQ-Cat are read as the flow matching models published with PnP-Flow were trained
(annegnx/PnP-Flow, ``pnpflow/dataloaders.py``): 128 x 128 and 256 x 256.

Splits. ``train`` feeds the agent's episodes, ``val`` tunes the solvers and chooses the best
agent, ``test`` is for the reported numbers. CIFAR-10 has no validation split: its validation
images are the test split from index ``DEFAULT_VAL_START_IDX`` on (``validation_start``).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from utils.torchvision_compat import patch_torchvision_fake_registration

patch_torchvision_fake_registration()

from torchvision import transforms
from torchvision.datasets import CIFAR10

from utils.ppo_utils import DEFAULT_VAL_START_IDX

DATASETS = ("cifar10", "celeba", "afhq_cat", "folder")
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CELEBA_PARTITIONS = {"train": "0", "val": "1", "test": "2"}


class ImageFiles(Dataset):
    """A fixed, sorted list of image files."""

    def __init__(self, files: list[Path], transform) -> None:
        if not files:
            raise FileNotFoundError("The dataset split has no images.")
        self.files = files
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        with Image.open(self.files[index]) as image:
            return self.transform(image.convert("RGB")), 0


def _images_in(folder: Path) -> list[Path]:
    return sorted(path for path in folder.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def _first_existing(candidates: list[Path], what: str) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{what} not found. Looked for: {', '.join(str(c) for c in candidates)}")


def _celeba_files(root: Path, split: str) -> list[Path]:
    # The Kaggle archive nests the image folder once more; the official one does not.
    images = _first_existing(
        [root / "img_align_celeba" / "img_align_celeba", root / "img_align_celeba"], "CelebA images"
    )
    partition = _first_existing(
        [root / "list_eval_partition.csv", root / "list_eval_partition.txt"], "CelebA partition file"
    )
    wanted = CELEBA_PARTITIONS[split]
    names = []
    for line in partition.read_text(encoding="utf-8").splitlines():
        fields = line.replace(",", " ").split()
        if len(fields) == 2 and fields[1] == wanted:  # the header line of the .csv never matches
            names.append(fields[0])
    return [images / name for name in sorted(names)]


def load_split(dataset: str, data_dir: str | Path, split: str, image_size: int) -> Dataset:
    """One split of a dataset, as (image in [0, 1], 0) items of side ``image_size``."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {DATASETS}.")
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}'. Expected one of {SPLITS}.")
    root = Path(data_dir)
    size = (image_size, image_size)

    if dataset == "cifar10":
        if image_size != 32:
            raise ValueError("CIFAR-10 images are 32 x 32: pass --image_size 32 or another --dataset.")
        return CIFAR10(root=str(root), train=split == "train", download=True, transform=transforms.ToTensor())

    if dataset == "celeba":
        transform = transforms.Compose(
            [transforms.CenterCrop(178), transforms.Resize(size), transforms.ToTensor()]
        )
        return ImageFiles(_celeba_files(root, split), transform)

    if dataset == "afhq_cat":
        folder = _first_existing([root / split / "cat", root / split], f"AFHQ-Cat '{split}' images")
        return ImageFiles(_images_in(folder), transforms.Compose([transforms.Resize(size), transforms.ToTensor()]))

    folder = _first_existing([root / split], f"'{split}' images")
    transform = transforms.Compose(
        [transforms.Resize(image_size), transforms.CenterCrop(image_size), transforms.ToTensor()]
    )
    return ImageFiles(_images_in(folder), transform)


def validation_start(dataset: str) -> int:
    """First validation image inside the ``val`` split (CIFAR-10 shares its test split)."""
    return DEFAULT_VAL_START_IDX if dataset == "cifar10" else 0


def add_dataset_arguments(parser, default_dir: str = "data") -> None:
    parser.add_argument("--dataset", type=str, default="cifar10", choices=DATASETS)
    parser.add_argument(
        "--data_dir", type=str, default=default_dir, help="Folder of the dataset (layout: utils/datasets.py)"
    )
