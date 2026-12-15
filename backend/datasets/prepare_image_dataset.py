"""Dataset ingestion & split preparation for separated image forensics pipelines.

Strictly separates:
1. `ai_generated` (CIFAKE: REAL vs AI_GENERATED)
2. `manipulated` (Tampering/Splicing datasets, e.g. CASIA2/IMD2020: AUTHENTIC vs MANIPULATED)

Labels are never mixed across these two tasks.
"""

import argparse
import shutil
from pathlib import Path

from backend.utils.config import get_settings


def prepare_cifake_from_huggingface(output_dir: Path, max_per_class: int = 1500) -> None:
    """Download a balanced subset of CIFAKE from HuggingFace Hub into train/val/test."""
    from datasets import load_dataset

    ds = load_dataset("dragonintelligence/CIFAKE-image-dataset")
    train_split = ds["train"]

    label_feature = train_split.features.get("label")
    has_int2str = hasattr(label_feature, "int2str")
    fallback_map = {0: "REAL", 1: "FAKE"}

    for split_name in ("train", "val", "test"):
        for cls_name in ("real", "ai_generated"):
            (output_dir / split_name / cls_name).mkdir(parents=True, exist_ok=True)

    collected: dict[str, list] = {"real": [], "ai_generated": []}
    for row in train_split:
        lbl = int(row["label"])
        lbl_str = str(label_feature.int2str(lbl) if has_int2str else fallback_map.get(lbl, "FAKE")).upper()
        cls_key = "real" if "REAL" in lbl_str else "ai_generated"
        if len(collected[cls_key]) < max_per_class:
            collected[cls_key].append(row["image"])
        if len(collected["real"]) >= max_per_class and len(collected["ai_generated"]) >= max_per_class:
            break

    for cls_key, images in collected.items():
        n = len(images)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)
        splits = {
            "train": images[:n_train],
            "val": images[n_train : n_train + n_val],
            "test": images[n_train + n_val :],
        }
        for split_name, imgs in splits.items():
            for idx, img in enumerate(imgs):
                img.convert("RGB").save(output_dir / split_name / cls_key / f"{cls_key}_{idx}.png")

    print(
        f"Prepared CIFAKE dataset in {output_dir}: "
        f"real={len(collected['real'])}, ai_generated={len(collected['ai_generated'])}"
    )


def prepare_manipulation_from_folders(
    authentic_dir: Path,
    manipulated_dir: Path,
    output_dir: Path,
    max_per_class: int | None = None,
) -> None:
    """Organize a labeled manipulation dataset (authentic vs manipulated) into train/val/test."""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    auth_files = [p for p in authentic_dir.rglob("*") if p.suffix.lower() in exts]
    manip_files = [p for p in manipulated_dir.rglob("*") if p.suffix.lower() in exts]

    if max_per_class:
        auth_files = auth_files[:max_per_class]
        manip_files = manip_files[:max_per_class]

    if not auth_files or not manip_files:
        raise ValueError("Both authentic_dir and manipulated_dir must contain valid image files.")

    for cls_key, files in (("authentic", auth_files), ("manipulated", manip_files)):
        n = len(files)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)
        splits = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }
        for split_name, split_files in splits.items():
            dest = output_dir / split_name / cls_key
            dest.mkdir(parents=True, exist_ok=True)
            for idx, src in enumerate(split_files):
                shutil.copy2(src, dest / f"{cls_key}_{idx}{src.suffix.lower()}")

    print(
        f"Prepared manipulation dataset in {output_dir}: "
        f"authentic={len(auth_files)}, manipulated={len(manip_files)}"
    )


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Prepare image forensics datasets.")
    parser.add_argument("--task", choices=["ai_generated", "manipulated"], required=True)
    parser.add_argument("--max-per-class", type=int, default=1500)
    parser.add_argument("--authentic-dir", type=Path, default=None)
    parser.add_argument("--manipulated-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.task == "ai_generated":
        out = settings.resolved_datasets_dir / "images" / "ai_generated"
        prepare_cifake_from_huggingface(out, max_per_class=args.max_per_class)
    else:
        if not args.authentic_dir or not args.manipulated_dir:
            raise ValueError("--authentic-dir and --manipulated-dir are required for manipulated task.")
        out = settings.resolved_datasets_dir / "images" / "manipulated"
        prepare_manipulation_from_folders(
            args.authentic_dir,
            args.manipulated_dir,
            out,
            max_per_class=args.max_per_class,
        )


if __name__ == "__main__":
    main()
