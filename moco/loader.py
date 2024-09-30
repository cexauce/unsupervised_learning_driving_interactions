# Copyright (c) Meta Platforms, Inc. and affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import random

from PIL import ImageFilter
import torch
import numpy as np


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


# Data Augmentation
# by switching the reference
class AugReferenceSwitch :
    def __init__(self):
        pass
    def __call__(self, x):
        # x : [200, 3]
        # r, cos(theta), sin(theta) -> r, - cos(theta), - sin(theta) because theta-> theta + Pi

        # Make a copy of x to avoid modifying the original array
        x_ = np.copy(x)

        # Flip the signs of cos(theta) and sin(theta)
        x_[:, 1] = -x[:, 1]  # Flip sign of cos(theta)
        x_[:, 2] = -x[:, 2]  # Flip sign of sin(theta)

        return x_


# Data Augmentation by adding noise to r
class AugNoiseR :
    def __init__(self, magnitude=.5):
        self.magnitude = magnitude
    def __call__(self, x):
        #print("Augment x shape :",x.shape)

        # Generate random noise for the r component with the given magnitude

        if x.shape[1] == 1:
            noise = torch.mul(torch.rand(200) , self.magnitude)
            return x + noise
        else :
            noise = np.random.randn(x.shape[0], 1)  * self.magnitude
            x[:,0] = x[:,0] + noise
            return x


# Data Augmentation by adding noise to Theta
class AugNoiseTheta :
    def __init__(self, magnitude=1e-3):
        self.magnitude = magnitude
    def __call__(self, x):
        #print("Augment x shape :",x.shape)

        # Add random noise to the theta component with the given magnitude
        theta = np.arctan2(x[:,2] , x[:,1])   # theta = arctan(y/x)
        # add noise to theta
        noise = np.random.randn(x.shape[0], 1) * self.magnitude
        theta = np.clip(theta + noise, a_min=-np.pi/2, a_max=np.pi/2)
        x[:, 1] = np.cos(theta)
        x[:, 2] = np.sin(theta)
        return x


