import torch
from torch.utils.data import Dataset, DataLoader



import os
import pandas as pd
from torchvision.io import read_image




class TimeSeriesDataset(Dataset):
    def __init__(self, data, transform=None):
        self.data = data  # assuming data is a list or numpy array of time series
        print("data shape :", data.shape)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        if self.transform:
            sample = self.transform(sample)
        return sample, idx  # returning idx as dummy label