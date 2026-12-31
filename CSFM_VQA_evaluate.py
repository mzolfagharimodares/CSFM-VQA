#!/usr/bin/env python3
"""
Evaluation script for CSFM-VQA.

This implementation follows the paper specification:
- BLEU-1, BLEU-2, BLEU-3, BLEU-4
- METEOR
- ROUGE-1, ROUGE-2, ROUGE-L

No class weighting, answer-class evaluation, yes/no accuracy,
or multi-answer F1 are included because they are not part of the
reported CSFM-VQA methodology.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


def normalize_text(text):
    if pd.isna(text):
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold().strip()
    text = re.sub(r"\s+", " ", text)
    return text.rstrip(" .!?,")


def tokenize(text):
    return normalize_text(text).split()


def compute_bleu(predictions, references, n):
    from nltk.translate.bleu_score import (
        corpus_bleu,
        SmoothingFunction
    )

    weights = {
        1: (1, 0, 0, 0),
        2: (0.5, 0.5, 0, 0),
        3: (1/3, 1/3, 1/3, 0),
        4: (0.25, 0.25, 0.25, 0.25)
    }

    refs = [[tokenize(r)] for r in references]
    hyps = [tokenize(p) for p in predictions]

    return float(
        corpus_bleu(
            refs,
            hyps,
            weights=weights[n],
            smoothing_function=SmoothingFunction().method1
        )
    )


def compute_meteor(predictions, references):
    from nltk.translate.meteor_score import meteor_score

    scores = []

    for p, r in zip(predictions, references):
        scores.append(
            meteor_score(
                [tokenize(r)],
                tokenize(p)
            )
        )

    return float(sum(scores) / len(scores))


def lcs_length(x, y):
    table = [[0]*(len(y)+1) for _ in range(len(x)+1)]

    for i, a in enumerate(x, 1):
        for j, b in enumerate(y, 1):
            if a == b:
                table[i][j] = table[i-1][j-1]+1
            else:
                table[i][j] = max(
                    table[i-1][j],
                    table[i][j-1]
                )

    return table[-1][-1]


def rouge_n(predictions, references, n):

    scores = []

    for p, r in zip(predictions, references):

        p_tokens = tokenize(p)
        r_tokens = tokenize(r)

        pgrams = [
            tuple(p_tokens[i:i+n])
            for i in range(len(p_tokens)-n+1)
        ]

        rgrams = [
            tuple(r_tokens[i:i+n])
            for i in range(len(r_tokens)-n+1)
        ]

        overlap = len(set(pgrams) & set(rgrams))

        denom = len(rgrams)

        scores.append(
            overlap / denom if denom else 0
        )

    return float(sum(scores)/len(scores))


def rouge_l(predictions, references):

    scores = []

    for p, r in zip(predictions, references):

        p_tokens = tokenize(p)
        r_tokens = tokenize(r)

        if not p_tokens or not r_tokens:
            scores.append(0)
            continue

        lcs = lcs_length(
            p_tokens,
            r_tokens
        )

        precision = lcs / len(p_tokens)
        recall = lcs / len(r_tokens)

        if precision + recall == 0:
            scores.append(0)
        else:
            scores.append(
                2*precision*recall /
                (precision+recall)
            )

    return float(sum(scores)/len(scores))


def evaluate(args):

    df = pd.read_csv(args.input)

    predictions = (
        df[args.prediction_column]
        .fillna("")
        .astype(str)
        .tolist()
    )

    references = (
        df[args.reference_column]
        .fillna("")
        .astype(str)
        .tolist()
    )

    result = {

        "evaluation_protocol":
            "CSFM-VQA custom image-level test split",

        "number_of_samples":
            len(df),

        "BLEU-1":
            compute_bleu(predictions, references, 1),

        "BLEU-2":
            compute_bleu(predictions, references, 2),

        "BLEU-3":
            compute_bleu(predictions, references, 3),

        "BLEU-4":
            compute_bleu(predictions, references, 4),

        "METEOR":
            compute_meteor(predictions, references),

        "ROUGE-1":
            rouge_n(predictions, references, 1),

        "ROUGE-2":
            rouge_n(predictions, references, 2),

        "ROUGE-L":
            rouge_l(predictions, references)
    }

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--output",
        default="results/evaluation.json"
    )

    parser.add_argument(
        "--prediction-column",
        default="prediction"
    )

    parser.add_argument(
        "--reference-column",
        default="ground_truth"
    )

    args = parser.parse_args()

    result = evaluate(args)

    Path(args.output).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    Path(args.output).write_text(
        json.dumps(
            result,
            indent=4
        ),
        encoding="utf-8"
    )

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
