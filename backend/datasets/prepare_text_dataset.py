"""Dataset ingestion and preprocessing script for text fake news detection.

Supports:
1. Local CSV files (e.g. WELFake_Dataset.csv with title, text, label columns).
2. Standard public HuggingFace datasets (e.g. GonzaloA/fake_news).

Outputs clean train.csv, val.csv, and test.csv splits under backend/datasets/processed/text/.
"""

import argparse
from pathlib import Path

import pandas as pd

from backend.utils.config import get_settings
from backend.utils.validators import sanitize_text


def _normalize_label(val: object, *, one_is_real: bool = True) -> int | None:
    """Normalize source labels into TruthGuard canonical format: 0=REAL, 1=FAKE."""
    if pd.isna(val):
        return None
    if isinstance(val, (int, float)):
        iv = int(val)
        if iv not in (0, 1):
            return None
        # Standard WELFake and GonzaloA/fake_news encode 0=Fake, 1=Real
        return (0 if iv == 1 else 1) if one_is_real else iv
    s = str(val).strip().lower()
    if s in {"fake", "false", "unreliable"}:
        return 1
    if s in {"real", "true", "reliable"}:
        return 0
    if s in {"0", "1"}:
        iv = int(s)
        return (0 if iv == 1 else 1) if one_is_real else iv
    return None


def prepare_from_csv(
    csv_path: Path,
    max_samples: int | None = None,
    *,
    one_is_real: bool = True,
) -> pd.DataFrame:
    """Load and normalize a local WELFake/FakeNews CSV file."""
    df = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in df.columns}

    title_col = cols.get("title") or cols.get("headline")
    text_col = cols.get("text") or cols.get("article") or cols.get("content")
    label_col = cols.get("label") or cols.get("target")

    if not text_col or not label_col:
        raise ValueError(
            f"CSV must contain 'text' (or 'article') and 'label' columns. Found: {list(df.columns)}"
        )

    records = []
    for _, row in df.iterrows():
        label = _normalize_label(row[label_col], one_is_real=one_is_real)
        if label is None:
            continue
        title = sanitize_text(str(row[title_col])) if title_col and pd.notna(row[title_col]) else ""
        body = sanitize_text(str(row[text_col])) if pd.notna(row[text_col]) else ""
        combined = "\n\n".join(part for part in (title, body) if part)
        if len(combined) < 20:
            continue
        records.append({"title": title, "text": body, "combined_text": combined, "label": label})
        if max_samples and len(records) >= max_samples:
            break

    return pd.DataFrame(records)


def prepare_from_huggingface(
    dataset_name: str,
    max_samples: int | None = None,
    *,
    one_is_real: bool = True,
) -> pd.DataFrame:
    """Download and normalize a public fake news dataset from HuggingFace Hub."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name)
    frames = []
    for split_name in ds.keys():
        split_df = ds[split_name].to_pandas()
        cols = {c.lower().strip(): c for c in split_df.columns}
        title_col = cols.get("title") or cols.get("headline")
        text_col = cols.get("text") or cols.get("article") or cols.get("content")
        label_col = cols.get("label")
        if not text_col or not label_col:
            continue

        for _, row in split_df.iterrows():
            label = _normalize_label(row[label_col], one_is_real=one_is_real)
            if label is None:
                continue
            title = sanitize_text(str(row[title_col])) if title_col and pd.notna(row[title_col]) else ""
            body = sanitize_text(str(row[text_col])) if pd.notna(row[text_col]) else ""
            combined = "\n\n".join(part for part in (title, body) if part)
            if len(combined) < 20:
                continue
            frames.append({"title": title, "text": body, "combined_text": combined, "label": label})
            if max_samples and len(frames) >= max_samples:
                break
        if max_samples and len(frames) >= max_samples:
            break

    if not frames:
        raise RuntimeError(f"No valid records extracted from HuggingFace dataset '{dataset_name}'.")
    return pd.DataFrame(frames)


def save_splits(df: pd.DataFrame, output_dir: Path, seed: int = 42) -> None:
    """Shuffle and split DataFrame into train (80%), val (10%), test (10%)."""
    from sklearn.model_selection import train_test_split

    df = df.drop_duplicates(subset=["combined_text"]).reset_index(drop=True)
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=seed, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=seed, stratify=temp_df["label"]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    print(
        f"Saved text dataset splits to {output_dir}: "
        f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )


def main() -> None:
    settings = get_settings()
    default_out = settings.resolved_datasets_dir / "processed" / "text"

    parser = argparse.ArgumentParser(description="Prepare text fake news dataset splits.")
    parser.add_argument("--source", choices=["huggingface", "csv"], default="huggingface")
    parser.add_argument("--dataset-name", default="GonzaloA/fake_news")
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=6000)
    parser.add_argument("--output-dir", type=Path, default=default_out)
    parser.add_argument(
        "--zero-is-real",
        action="store_true",
        help="Set if input source encodes 0=REAL, 1=FAKE (default assumes 0=FAKE, 1=REAL).",
    )
    args = parser.parse_args()

    one_is_real = not args.zero_is_real
    if args.source == "csv":
        if not args.input_csv or not args.input_csv.is_file():
            raise FileNotFoundError(f"CSV file not found: {args.input_csv}")
        df = prepare_from_csv(args.input_csv, max_samples=args.max_samples, one_is_real=one_is_real)
    else:
        df = prepare_from_huggingface(
            args.dataset_name, max_samples=args.max_samples, one_is_real=one_is_real
        )

    save_splits(df, args.output_dir)


if __name__ == "__main__":
    main()
