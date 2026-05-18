"""Evaluate TB-PSE predictions from the de-identified demo."""

from __future__ import annotations

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = ROOT / "outputs" / "test_predictions.npz"


def main() -> None:
    pred = np.load(PRED_PATH)
    mu = pred["mu"]
    std = np.maximum(pred["std"], 1e-6)
    y_true = pred["y_true"]

    err = mu - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mre = float(np.mean(np.abs(np.abs(mu) - np.abs(y_true)) / (np.abs(y_true) + 1.0)))
    avg_std = float(np.mean(std))

    coverage_80 = float(np.mean((y_true >= mu - 1.2816 * std) & (y_true <= mu + 1.2816 * std)))
    coverage_95 = float(np.mean((y_true >= mu - 1.9600 * std) & (y_true <= mu + 1.9600 * std)))

    print("Evaluation on de-identified test split")
    print(f"RMSE: {rmse:.6f}")
    print(f"MRE: {mre:.6f}")
    print(f"Mean predicted STD: {avg_std:.6f}")
    print(f"Approx. 80% interval coverage: {coverage_80:.6f}")
    print(f"Approx. 95% interval coverage: {coverage_95:.6f}")


if __name__ == "__main__":
    main()
