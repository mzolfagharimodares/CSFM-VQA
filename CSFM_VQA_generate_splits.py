#!/usr/bin/env python3
"""Leakage-safe image-level split generation for CSFM-VQA.

Protocol implemented according to the CSFM-VQA paper:
- 80/20 image-level train/test split
- all QA pairs of an image remain in the same partition
- five-fold CV only on training images
- no answer-based stratification or weighting
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split


def load_metadata(args):
    if args.source == "csv":
        if not args.input_csv:
            raise ValueError("--input-csv is required for csv source")
        df = pd.read_csv(args.input_csv)
    else:
        from datasets import load_dataset

        dataset = load_dataset(
            args.dataset_id,
            split=args.hf_split
        )

        required = {
            args.image_col,
            "question",
            "answer"
        }

        missing = required - set(dataset.column_names)

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        df = dataset.to_pandas()

    if "row_index" not in df.columns:
        df.insert(
            0,
            "row_index",
            np.arange(len(df))
        )

    return df


def validate(df, image_col):

    required = {
        image_col,
        "question",
        "answer"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError(
            "Empty metadata file."
        )

    df = df.copy()

    df[image_col] = (
        df[image_col]
        .astype(str)
        .str.strip()
    )

    if df[image_col].eq("").any():
        raise ValueError(
            "Empty image identifiers found."
        )

    return df


def export(df, ids, image_col, filename):

    df[
        df[image_col].isin(ids)
    ].to_csv(
        filename,
        index=False
    )


def generate(args):

    df = validate(
        load_metadata(args),
        args.image_col
    )

    image_ids = (
        df[args.image_col]
        .drop_duplicates()
        .values
    )

    train_ids, test_ids = train_test_split(
        image_ids,
        test_size=args.test_size,
        random_state=args.seed,
        shuffle=True
    )

    train_ids = set(map(str, train_ids))
    test_ids = set(map(str, test_ids))

    if train_ids & test_ids:
        raise RuntimeError(
            "Leakage detected between train and test."
        )

    output = Path(args.output_dir)
    output.mkdir(
        parents=True,
        exist_ok=True
    )

    export(
        df,
        train_ids,
        args.image_col,
        output / "train.csv"
    )

    export(
        df,
        test_ids,
        args.image_col,
        output / "test.csv"
    )

    manifest = {
        "protocol":
            "CSFM-VQA image-level split",
        "train_fraction":
            1 - args.test_size,
        "test_fraction":
            args.test_size,
        "seed":
            args.seed,
        "image_column":
            args.image_col,
        "n_images":
            len(image_ids),
        "train_images":
            len(train_ids),
        "test_images":
            len(test_ids),
        "train_qa_pairs":
            int(df[args.image_col].isin(train_ids).sum()),
        "test_qa_pairs":
            int(df[args.image_col].isin(test_ids).sum())
    }

    cv_dir = output / "cv_folds"
    cv_dir.mkdir(exist_ok=True)

    kfold = KFold(
        n_splits=args.n_folds,
        shuffle=True,
        random_state=args.seed
    )

    train_array = np.array(
        sorted(train_ids)
    )

    for i, (tr, val) in enumerate(
        kfold.split(train_array),
        start=1
    ):

        fold = cv_dir / f"fold_{i}"
        fold.mkdir(exist_ok=True)

        export(
            df,
            set(train_array[tr]),
            args.image_col,
            fold / "train.csv"
        )

        export(
            df,
            set(train_array[val]),
            args.image_col,
            fold / "validation.csv"
        )

    (output / "split_manifest.json").write_text(
        json.dumps(
            manifest,
            indent=4
        ),
        encoding="utf-8"
    )

    print(json.dumps(manifest, indent=4))


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        choices=["hf", "csv"],
        default="hf"
    )

    parser.add_argument(
        "--dataset-id",
        default="SimulaMet-HOST/Kvasir-VQA"
    )

    parser.add_argument(
        "--hf-split",
        default="raw"
    )

    parser.add_argument(
        "--input-csv"
    )

    parser.add_argument(
        "--output-dir",
        default="splits"
    )

    parser.add_argument(
        "--image-col",
        default="img_id"
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--n-folds",
        type=int,
        default=5
    )

    return parser.parse_args()


if __name__ == "__main__":
    generate(parse_args())
