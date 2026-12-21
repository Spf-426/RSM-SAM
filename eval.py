# -*-coding:utf-8-*-
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from py_sod_metrics import (
    Emeasure,
    Fmeasure,
    MAE,
    Smeasure,
)


IMAGE_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
)


def collect_images(folder: str | Path) -> dict[str, Path]:
    folder = Path(folder)
    image_map: dict[str, Path] = {}

    for extension in IMAGE_EXTENSIONS:
        for path in folder.glob("*" + extension):
            image_map[path.stem] = path
        for path in folder.glob("*" + extension.upper()):
            image_map[path.stem] = path

    return dict(sorted(image_map.items()))


def load_grayscale(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(
            image.convert("L"),
            dtype=np.uint8,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate RSM_SAM prediction PNG files and print "
            "S-measure, MAE, F-measure and E-measure summaries."
        )
    )

    parser.add_argument(
        "--pred_path",
        "--pred-path",
        dest="pred_path",
        required=True,
    )
    parser.add_argument(
        "--gt_path",
        "--gt-path",
        dest="gt_path",
        required=True,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    prediction_map = collect_images(
        args.pred_path
    )
    ground_truth_map = collect_images(
        args.gt_path
    )

    if not prediction_map:
        raise RuntimeError(
            f"No prediction images found in {args.pred_path}"
        )

    if not ground_truth_map:
        raise RuntimeError(
            f"No ground-truth images found in {args.gt_path}"
        )

    missing_predictions = sorted(
        set(ground_truth_map)
        - set(prediction_map)
    )
    extra_predictions = sorted(
        set(prediction_map)
        - set(ground_truth_map)
    )

    if missing_predictions:
        raise RuntimeError(
            "Missing prediction files for stems: "
            f"{missing_predictions[:20]}"
        )

    if extra_predictions:
        print(
            "[Warning] Extra prediction files are ignored:",
            extra_predictions[:20],
        )

    sample_names = sorted(
        ground_truth_map.keys()
    )

    s_measure = Smeasure()
    mae = MAE()
    f_measure = Fmeasure()
    e_measure = Emeasure()

    for name in tqdm(
        sample_names,
        desc="Eval",
    ):
        prediction = load_grayscale(
            prediction_map[name]
        )
        ground_truth = load_grayscale(
            ground_truth_map[name]
        )

        if prediction.shape != ground_truth.shape:
            raise RuntimeError(
                f"Shape mismatch for '{name}': "
                f"prediction={prediction.shape}, "
                f"ground_truth={ground_truth.shape}"
            )

        s_measure.step(
            pred=prediction,
            gt=ground_truth,
        )
        mae.step(
            pred=prediction,
            gt=ground_truth,
        )
        f_measure.step(
            pred=prediction,
            gt=ground_truth,
        )
        e_measure.step(
            pred=prediction,
            gt=ground_truth,
        )

    fm_results = (
        f_measure.get_results()["fm"]
    )
    em_results = (
        e_measure.get_results()["em"]
    )

    results1 = {
        "Smeasure": float(
            s_measure.get_results()["sm"]
        ),
        "MAE": float(
            mae.get_results()["mae"]
        ),
    }

    results2 = {
        "maxFm": float(
            fm_results["curve"].max()
        ),
        "meanFm": float(
            fm_results["curve"].mean()
        ),
        "adpFm": float(
            fm_results["adp"]
        ),
    }

    results3 = {
        "maxEm": float(
            em_results["curve"].max()
        ),
        "meanEm": float(
            em_results["curve"].mean()
        ),
        "adpEm": float(
            em_results["adp"]
        ),
    }

    print("=== Summary ===")
    print("results1:", results1)
    print("results2:", results2)
    print("results3:", results3)


if __name__ == "__main__":
    main()