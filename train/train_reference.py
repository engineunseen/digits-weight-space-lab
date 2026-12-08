#!/usr/bin/env python3
"""
Reference PyTorch training script for the MLP 784->64->10 MNIST baseline.
Hyperparameters match train/train_reference.ts (executed in this environment via Node/tsx).
"""

import gzip
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
TRAIN_COUNT = 55000
VAL_COUNT = 5000
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 30
PATIENCE = 5


def read_idx_images(gz_path: str) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        raw = f.read()
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    assert magic == 2051
    arr = np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows * cols)
    return arr.astype(np.float32) / 255.0


def read_idx_labels(gz_path: str) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        raw = f.read()
    magic, count = struct.unpack(">II", raw[:8])
    assert magic == 2049
    return np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64)


class ReferenceMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(784, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(x)))


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(root, "data", "raw")
    x_all = read_idx_images(os.path.join(raw_dir, "train-images-idx3-ubyte.gz"))
    y_all = read_idx_labels(os.path.join(raw_dir, "train-labels-idx1-ubyte.gz"))
    x_test = read_idx_images(os.path.join(raw_dir, "t10k-images-idx3-ubyte.gz"))
    y_test = read_idx_labels(os.path.join(raw_dir, "t10k-labels-idx1-ubyte.gz"))

    perm = np.random.permutation(len(x_all))
    train_idx, val_idx = perm[:TRAIN_COUNT], perm[TRAIN_COUNT : TRAIN_COUNT + VAL_COUNT]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_all[train_idx]), torch.from_numpy(y_all[train_idx])),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    x_val_t = torch.from_numpy(x_all[val_idx])
    y_val_t = torch.from_numpy(y_all[val_idx])

    model = ReferenceMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")
    best_state = None
    no_improve = 0
    t0 = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_acc = (val_logits.argmax(dim=1) == y_val_t).float().mean().item()
        print(f"Epoch {epoch:02d}: val_loss={val_loss:.4f} val_acc={val_acc * 100:.2f}%")
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(torch.from_numpy(x_test))
        test_acc = (test_logits.argmax(dim=1) == torch.from_numpy(y_test)).float().mean().item()
    print(f"Test accuracy: {test_acc * 100:.2f}% in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
