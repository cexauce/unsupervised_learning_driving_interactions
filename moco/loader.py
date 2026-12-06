# Copyright (c) Meta Platforms, Inc. and affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import random

from PIL import ImageFilter
import torch


class TwoCropsTransform:
    """Take two random crops of one image as the query and key."""

    def __init__(self, base_transform):
        self.base_transform = base_transform

    def __call__(self, x):
        q = self.base_transform(x)
        k = self.base_transform(x)
        return [q, k]


class GaussianBlur:
    """Gaussian blur augmentation in SimCLR https://arxiv.org/abs/2002.05709"""

    def __init__(self, sigma=[0.1, 2.0]):
        self.sigma = sigma

    def __call__(self, x):
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
        return x


# Trajectory augmentations
# All operate on a torch tensor x : [T, 3] = [time, (r, cos(theta), sin(theta))]
# and return a new tensor (the input is never modified in place).


# Data Augmentation
# by switching the reference
class AugReferenceSwitch :
    def __call__(self, x):
        # r, cos(theta), sin(theta) -> r, - cos(theta), - sin(theta) because theta-> theta + Pi
        x_ = x.clone()
        x_[:, 1:3] = -x[:, 1:3]
        return x_


# Data Augmentation by adding noise to r
class AugNoiseR :
    def __init__(self, magnitude=.5):
        self.magnitude = magnitude
    def __call__(self, x):
        # Gaussian noise on the r component with the given magnitude (same unit as r)
        x_ = x.clone()
        x_[:, 0] = x[:, 0] + torch.randn(x.shape[0]) * self.magnitude
        return x_


# Data Augmentation by adding noise to Theta
class AugNoiseTheta :
    def __init__(self, magnitude=1e-3):
        self.magnitude = magnitude
    def __call__(self, x):
        # Add random noise (radians) to the theta component with the given magnitude
        theta = torch.atan2(x[:, 2], x[:, 1])   # theta = arctan(y/x)
        theta = theta + torch.randn(x.shape[0]) * self.magnitude
        x_ = x.clone()
        x_[:, 1] = torch.cos(theta)
        x_[:, 2] = torch.sin(theta)
        return x_


# Standardize the features (applied after the augmentations)
class Normalize :
    def __init__(self, mean, std):
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.std = torch.as_tensor(std, dtype=torch.float32)
    def __call__(self, x):
        return (x - self.mean) / self.std
