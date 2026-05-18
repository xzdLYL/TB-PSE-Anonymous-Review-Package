"""Train TB-PSE on the de-identified review subset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from tbpse_model import TBPSE, tbpse_loss


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "deidentified_tbpse_subset.npz"
OUT_DIR = ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    OUT_DIR.mkdir(exist_ok=True)

    data = np.load(DATA_PATH)
    x = data["sensor_input"].astype("float32")
    y = data["field_target"].astype("float32")
    train_idx = data["train_indices"]
    test_idx = data["test_indices"]

    train_ds = TensorDataset(torch.from_numpy(x[train_idx]), torch.from_numpy(y[train_idx]))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TBPSE(input_dim=x.shape[1], output_dim=y.shape[1], hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20)

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            mu, std = model(xb)
            loss = tbpse_loss(yb, mu, std)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * xb.shape[0]
        mean_loss = total / len(train_ds)
        scheduler.step(mean_loss)
        if epoch % 50 == 0 or epoch == args.epochs - 1:
            print(f"epoch={epoch:04d} loss={mean_loss:.6f}")

    ckpt_path = OUT_DIR / "tbpse_demo_checkpoint.pt"
    torch.save({"model_state": model.state_dict(), "input_dim": x.shape[1], "output_dim": y.shape[1]}, ckpt_path)

    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(x[test_idx]).to(device)
        mu, std = model(xt)
    np.savez(
        OUT_DIR / "test_predictions.npz",
        mu=mu.cpu().numpy(),
        std=std.cpu().numpy(),
        y_true=y[test_idx],
        test_indices=test_idx,
    )
    print(f"Saved {ckpt_path}")
    print(f"Saved {OUT_DIR / 'test_predictions.npz'}")


if __name__ == "__main__":
    main()
