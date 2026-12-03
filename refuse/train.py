"""Train a binary linear probe on frozen features.

Input is a directory of train.npz, val.npz and test.npz, each with ``labels``
[N] and either ``prompt`` [N,D] or ``response`` [N,steps,D]. The paper's
response classifier uses the first 16 denoising states. Existing experiment
caches can be used with --real-step-cache; they contain
split/response_features.npy and labels.npy.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class LinearProbe(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).squeeze(-1)


def load_features(root: Path, split: str, view: str, real_step_cache: bool) -> tuple[np.ndarray, np.ndarray]:
    if real_step_cache:
        if view != "response":
            raise ValueError("--real-step-cache is for response features")
        x = np.load(root / split / "response_features.npy", mmap_mode="r")
        y = np.load(root / split / "labels.npy")
    else:
        with np.load(root / f"{split}.npz") as data:
            x, y = data[view], data["labels"]
    y = np.asarray(y, dtype=np.int64)
    if view == "response":
        if x.ndim != 3 or x.shape[1] < 16:
            raise ValueError("Response training requires multi-step denoising features shaped [N, >=16, D]")
        x = np.asarray(x[:, :16, :], dtype=np.float32).reshape(-1, x.shape[-1])
        y = np.repeat(y, 16)
    elif x.ndim != 2:
        raise ValueError("Prompt features must have shape [N, D]")
    else:
        x = np.asarray(x, dtype=np.float32)
    if len(x) != len(y):
        raise ValueError("Feature and label counts differ")
    return x, y


def train(root: Path, view: str, output: Path, *, real_step_cache: bool = False, device: str | None = None) -> dict:
    """Train for ten epochs, retaining the first epoch with the best validation F1."""
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(17)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_x, train_y = load_features(root, "train", view, real_step_cache)
    val_x, val_y = load_features(root, "val", view, real_step_cache)
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    train_x, val_x = (train_x - mean) / std, (val_x - mean) / std
    loader = DataLoader(TensorDataset(torch.from_numpy(train_x).float(), torch.from_numpy(train_y).float()),
                        batch_size=64, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(val_x).float(), torch.from_numpy(val_y).float()),
                            batch_size=64, shuffle=False)
    probe = LinearProbe(train_x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=5e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_f1, best_epoch, best_state = -1.0, 0, None
    history = []
    for epoch in range(1, 11):
        probe.train()
        losses = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(probe(x), y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        probe.eval()
        with torch.no_grad():
            scores = torch.cat([torch.sigmoid(probe(x.to(device))).cpu() for x, _ in val_loader]).numpy()
        f1 = float(f1_score(val_y, scores >= 0.5, zero_division=0))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_f1": f1})
        if f1 > best_f1:
            best_f1, best_epoch, best_state = f1, epoch, copy.deepcopy(probe.state_dict())
    probe.load_state_dict(best_state)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"probe_state_dict": probe.state_dict(), "input_dim": train_x.shape[1],
                "output_dim": 1, "probe_modality": "linear", "task": "harm_binary",
                "view": f"{view}_view", "layer_index": -1}, output / "probe.pt")
    np.savez(output / "scaler.npz", mean=mean, std=std)
    metrics = {"view": view, "best_epoch": best_epoch, "best_val_f1": best_f1,
               "seed": 17, "history": history}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--view", required=True, choices=["prompt", "response"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--real-step-cache", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    print(json.dumps(train(args.features, args.view, args.output,
                           real_step_cache=args.real_step_cache, device=args.device), indent=2))


if __name__ == "__main__":
    main()
