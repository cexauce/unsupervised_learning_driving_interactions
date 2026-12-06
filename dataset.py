import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class TimeSeriesDataset(Dataset):
    def __init__(self, data, transform=None):
        # data : array of time series, shape [N, T, features]
        self.data = torch.as_tensor(data, dtype=torch.float32)
        print("data shape :", tuple(self.data.shape))
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        if self.transform:
            sample = self.transform(sample)
        return sample, idx  # returning idx as dummy label


def load_encounters_csv(path):
    """Load the relative polar coordinates CSV.

    Expected layout: one row per (encounter, time step), an `encounter_id` column, and the
    features (r, cos(theta), sin(theta)) from the third column on. Every encounter must have
    the same number of time steps.
    Returns a float32 array of shape [N_encounters, T, features], in order of first appearance.
    """
    df = pd.read_csv(path)
    feature_cols = df.columns[2:]
    groups = [g[feature_cols].to_numpy() for _, g in df.groupby("encounter_id", sort=False)]
    lengths = {len(g) for g in groups}
    if len(lengths) != 1:
        raise ValueError("encounters have different lengths: {}".format(sorted(lengths)))
    return np.stack(groups).astype(np.float32)


def synthetic_encounters(n=2500, T=200, dt=0.1, seed=0):
    """Generate fake two-vehicle encounters as relative polar coordinates (r, cos, sin).

    Vehicle 1 drives along x; vehicle 2 follows, overtakes, comes head-on or crosses.
    Only meant to check that the training pipeline runs, not as a substitute for real data.
    Returns (data [n, T, 3] float32, labels [n] int).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T) * dt
    data = np.empty((n, T, 3), dtype=np.float32)
    labels = rng.integers(0, 4, size=n)
    for i, kind in enumerate(labels):
        v1 = rng.uniform(8, 20)
        p1 = np.stack([v1 * t, np.zeros(T)], axis=1)
        if kind == 0:  # following
            p2 = np.stack([v1 * t - rng.uniform(10, 50), np.zeros(T)], axis=1)
        elif kind == 1:  # overtaking
            v2 = v1 + rng.uniform(3, 8)
            p2 = np.stack([v2 * t - rng.uniform(20, 60), np.full(T, 3.5)], axis=1)
        elif kind == 2:  # head-on, adjacent lane
            v2 = rng.uniform(8, 20)
            p2 = np.stack([rng.uniform(150, 300) - v2 * t, np.full(T, 3.5)], axis=1)
        else:  # crossing
            v2 = rng.uniform(5, 15)
            p2 = np.stack([np.full(T, v1 * T * dt / 2), v2 * t - v2 * T * dt / 2], axis=1)
        d = p2 - p1 + rng.normal(0, 0.5, size=(T, 2))
        theta = np.arctan2(d[:, 1], d[:, 0]) + rng.uniform(-np.pi, np.pi)  # random heading
        data[i, :, 0] = np.hypot(d[:, 0], d[:, 1])
        data[i, :, 1] = np.cos(theta)
        data[i, :, 2] = np.sin(theta)
    return data, labels
