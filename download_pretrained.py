"""Download a flow matching model published by other authors and check that it loads here.

    python download_pretrained.py pnpflow_celeba
    python download_pretrained.py pnpflow_afhq_cat

Models (pixel space, t = 0 noise and t = 1 data, images in [-1, 1]: the convention of this
project, so the five solvers use them as they are):

    pnpflow_celeba    CelebA 128 x 128     OT flow matching, U-Net of 34 M parameters (138 MB)
    pnpflow_afhq_cat  AFHQ-Cat 256 x 256   same U-Net family, 31 M parameters (124 MB)

Both come from the repository of PnP-Flow (Martin et al., ICLR 2025, github.com/annegnx/PnP-Flow),
which hosts them on Google Drive. Flower's repository (mehrsapo/flower) publishes checkpoints
with the same layout for the same two datasets; those have not been tried here. They are research
checkpoints without a stated licence: cite the paper when using them.

The file is saved as weights/pretrained/<name>/model_final.pt and is then passed to every script
with --weights, together with --image_size and --dataset (the commands are printed at the end).
"""

from __future__ import annotations

import argparse
import os
import shutil
import urllib.request
from pathlib import Path

from utils.flow_matching import load_velocity_model

MODELS = {
    "pnpflow_celeba": {"drive_id": "1ZZ6S-PGRx-tOPkr4Gt3A6RN-PChabnD6", "image_size": 128, "dataset": "celeba"},
    "pnpflow_afhq_cat": {"drive_id": "1FpD3cYpgtM8-KJ3Qk48fcjtr1Ne_IMOF", "image_size": 256, "dataset": "afhq_cat"},
}
DRIVE_URL = "https://drive.usercontent.google.com/download?id={drive_id}&export=download&confirm=t"


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request) as response, open(partial, "wb") as handle:
        shutil.copyfileobj(response, handle, length=1 << 20)
    with open(partial, "rb") as handle:
        is_checkpoint = handle.read(2) == b"PK"  # torch.save writes a zip archive
    if not is_checkpoint:
        partial.unlink()
        raise RuntimeError(
            "Google Drive did not return the checkpoint (download quota or changed link). "
            f"Download it by hand from the PnP-Flow README and save it as {path}."
        )
    os.replace(partial, path)


def main(opt) -> None:
    model = MODELS[opt.name]
    path = Path(opt.output_dir) / opt.name / "model_final.pt"
    if path.exists():
        print(f"Already downloaded: {path}")
    else:
        print(f"Downloading {opt.name} to {path} ...")
        download(DRIVE_URL.format(drive_id=model["drive_id"]), path)

    # Strict load into the architecture: fails if the file is not the expected model.
    network = load_velocity_model(path, image_size=model["image_size"], device="cpu")
    parameters = sum(p.numel() for p in network.parameters()) / 1e6
    print(f"Loaded: {parameters:.1f} M parameters, {model['image_size']} x {model['image_size']} images.")

    common = (
        f'--weights "{path.as_posix()}" --image_size {model["image_size"]} '
        f'--dataset {model["dataset"]} --data_dir <folder of the images>'
    )
    config = f"configs/solvers_{opt.name}.json"
    print("\nNext steps (image layout: utils/datasets.py):")
    print(f"  python tune_solvers.py {common} --solver_config {config} --write_config --batch_size 8")
    print(f"  python run_training.py {common} --solver_config {config} --checkpoint_dir weights/ppo_{opt.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download a published flow matching model.")
    parser.add_argument("name", choices=sorted(MODELS))
    parser.add_argument("--output_dir", type=str, default="weights/pretrained")
    main(parser.parse_args())
