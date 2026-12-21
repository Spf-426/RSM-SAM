from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import ORSISODDataset
from model import build_model


IMG_EXTS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
)


def collect_images(folder: str | Path) -> dict[str, Path]:
    """Collect original images and index them by filename stem."""
    folder = Path(folder)
    image_map: dict[str, Path] = {}

    for ext in IMG_EXTS:
        for path in folder.glob("*" + ext):
            image_map[path.stem] = path
        for path in folder.glob("*" + ext.upper()):
            image_map[path.stem] = path

    return dict(sorted(image_map.items()))


def make_dataset(
    img_dir: str,
    mask_dir: str,
    size: int,
):
    """Build the existing RSM_SAM test dataset."""
    attempts = [
        dict(size=size, training=False),
        dict(size=size),
        {},
    ]

    last_error: Exception | None = None

    for kwargs in attempts:
        try:
            return ORSISODDataset(
                img_dir,
                mask_dir,
                **kwargs,
            )
        except TypeError as exc:
            last_error = exc

    raise TypeError(
        "Unable to construct ORSISODDataset with the known interfaces."
    ) from last_error


def fetch_batch(batch: Any) -> tuple[torch.Tensor, Any]:
    if isinstance(batch, dict):
        image = batch.get("image")
        if image is None:
            image = batch.get("img")
        if image is None:
            image = batch.get("images")

        name = batch.get("name")
        if name is None:
            name = batch.get("filename")
        if name is None:
            name = batch.get("id")

        return image, name

    if isinstance(batch, (list, tuple)) and len(batch) >= 1:
        image = batch[0]
        name = batch[2] if len(batch) >= 3 else None
        return image, name

    raise TypeError(f"Unsupported batch type: {type(batch)}")


def normalize_name(name: Any, fallback: str) -> str:
    if name is None:
        return fallback

    if isinstance(name, (list, tuple)):
        name = name[0]

    if isinstance(name, bytes):
        name = name.decode("utf-8")

    normalized = Path(str(name)).stem
    return normalized if normalized else fallback


def get_main_logit(output: dict[str, Any]) -> torch.Tensor:
    logits = output["logits"]

    if isinstance(logits, torch.Tensor):
        return logits

    if isinstance(logits, (list, tuple)):
        if not logits:
            raise RuntimeError("The model returned an empty logits list.")
        return logits[0]

    raise TypeError(f"Unsupported logits type: {type(logits)}")


def probability_to_u8(probability: torch.Tensor) -> np.ndarray:
    array = probability.detach().cpu().numpy()
    array = np.clip(array, 0.0, 1.0)
    return np.round(array * 255.0).astype(np.uint8)


def extract_model_state(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    for key in ("model", "state_dict", "model_state_dict", "net"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value

    if checkpoint and all(
        isinstance(value, torch.Tensor)
        for value in checkpoint.values()
    ):
        return checkpoint

    raise KeyError(
        "Checkpoint does not contain model/state_dict/model_state_dict/net."
    )


def resolve_checkpoint(path: str | Path) -> Path:
    """A directory always resolves to its MAE-selected checkpoint."""
    path = Path(path)

    if path.is_dir():
        path = path / "best_score.pth"

    if not path.exists():
        raise FileNotFoundError(str(path))

    return path


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
) -> Path:
    checkpoint_path = resolve_checkpoint(checkpoint_path)

    checkpoint = torch.load(
        str(checkpoint_path),
        map_location="cpu",
    )
    state = extract_model_state(checkpoint)

    if state and all(key.startswith("module.") for key in state):
        state = {
            key[len("module."):]: value
            for key, value in state.items()
        }

    message = model.load_state_dict(
        state,
        strict=False,
    )

    missing = list(message.missing_keys)
    unexpected = list(message.unexpected_keys)

    print("[Load checkpoint]", checkpoint_path)
    print("[missing]", len(missing))
    print("[unexpected]", len(unexpected))

    if missing:
        print("[missing preview]", missing[:20])
    if unexpected:
        print("[unexpected preview]", unexpected[:20])

    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint/model mismatch detected. The clean RSM_SAM "
            "checkpoint must exactly match the clean RSM_SAM structure."
        )

    return checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate original-resolution predictions from the "
            "MAE-selected RSM_SAM checkpoint."
        )
    )

    parser.add_argument("--img-dir", required=True)
    parser.add_argument("--mask-dir", required=True)
    parser.add_argument(
        "--ckpt",
        required=True,
        help=(
            "Path to best_score.pth or to an experiment directory "
            "containing best_score.pth."
        ),
    )
    parser.add_argument("--save-dir", required=True)

    parser.add_argument(
        "--ablation-mode",
        choices=["decoder", "rpa", "full"],
        default="full",
    )
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--encoder", default="sam2")
    parser.add_argument(
        "--sam2-repo",
        default=str(Path.home() / "sam2"),
    )
    parser.add_argument(
        "--sam2-config",
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
    )
    parser.add_argument(
        "--sam2-ckpt",
        default=None,
    )
    parser.add_argument("--timm-name", default="pvt_v2_b2")
    parser.add_argument("--channels", type=int, default=256)

    parser.add_argument("--unfreeze-encoder", action="store_true")
    parser.add_argument("--no-adapter", action="store_true")
    parser.add_argument("--no-hrsc", action="store_true")
    parser.add_argument("--hard-start-epoch", type=int, default=999)
    parser.add_argument("--proto-momentum", type=float, default=0.99)

    args = parser.parse_args()
    if args.sam2_ckpt is None:
        args.sam2_ckpt = str(Path(args.sam2_repo) / "checkpoints" / "sam2.1_hiera_large.pt")
    return args


def main() -> None:
    args = parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    image_map = collect_images(args.img_dir)
    image_names = list(image_map.keys())

    if not image_names:
        raise RuntimeError(f"No images found in {args.img_dir}")

    dataset = make_dataset(
        img_dir=args.img_dir,
        mask_dir=args.mask_dir,
        size=args.size,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("[Build model]")
    print("[ablation_mode]", args.ablation_mode)
    print("[device]", device)

    model = build_model(args).to(device)
    loaded_path = load_checkpoint(model, args.ckpt)
    model.eval()

    with torch.no_grad():
        for index, batch in enumerate(
            tqdm(loader, desc="Predict")
        ):
            image, name = fetch_batch(batch)

            if image is None:
                raise RuntimeError(
                    f"The dataset returned no image tensor at index {index}."
                )

            if index >= len(image_names):
                raise RuntimeError(
                    "Dataset length/order does not match the original "
                    "image list."
                )

            image = image.to(
                device,
                non_blocking=True,
            ).float()

            fallback = image_names[index]
            name = normalize_name(name, fallback)

            if name in image_map:
                raw_path = image_map[name]
            else:
                raw_path = image_map[fallback]
                name = fallback

            with Image.open(raw_path) as raw_image:
                width, height = raw_image.size

            output = model(x=image)

            logit = get_main_logit(output)
            logit = F.interpolate(
                logit,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )

            probability = torch.sigmoid(logit)
            prediction = probability_to_u8(
                probability[0, 0]
            )

            Image.fromarray(
                prediction,
                mode="L",
            ).save(save_dir / f"{name}.png")

    print("[Checkpoint used]", loaded_path)
    print("[Done] predictions saved to:", save_dir)


if __name__ == "__main__":
    main()
