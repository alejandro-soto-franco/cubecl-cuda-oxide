"""Train the inference fixture from the UCI Iris zip (NumPy required)."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def train(archive: Path) -> dict:
    """Fit a 4 → 16 → 3 ReLU classifier and retain a fixed held-out split."""
    with ZipFile(archive) as data:
        rows = [line.split(",") for line in data.read("bezdekIris.data").decode().splitlines() if line]
    features = np.asarray([row[:4] for row in rows], dtype=np.float64)
    classes = sorted({row[4] for row in rows})
    labels = np.asarray([classes.index(row[4]) for row in rows])
    held_out = np.arange(len(rows)) % 5 == 4
    fit, expected = features[~held_out], labels[~held_out]
    location, scale = fit.mean(axis=0), fit.std(axis=0)
    fit = (fit - location) / scale
    rng = np.random.default_rng(7)
    w1 = rng.normal(0, 0.25, (4, 16))
    w2 = rng.normal(0, 0.25, (16, 3))
    b1, b2 = np.zeros(16), np.zeros(3)
    for _ in range(1200):
        pre = fit @ w1 + b1
        hidden = np.maximum(pre, 0)
        logits = hidden @ w2 + b2
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        prob[np.arange(len(fit)), expected] -= 1
        grad_out = prob / len(fit)
        grad_hidden = (grad_out @ w2.T) * (pre > 0)
        w2 -= 0.08 * (hidden.T @ grad_out)
        b2 -= 0.08 * grad_out.sum(axis=0)
        w1 -= 0.08 * (fit.T @ grad_hidden)
        b1 -= 0.08 * grad_hidden.sum(axis=0)

    def f32(values):
        return np.asarray(values, dtype=np.float32).ravel().tolist()

    return {
        "inputs": f32((features[held_out] - location) / scale),
        "labels": labels[held_out].tolist(),
        "weight1_transposed": f32(w1.T),
        "bias1": f32(b1),
        "weight2_transposed": f32(w2.T),
        "bias2": f32(b2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(train(args.archive), indent=2) + "\n")
