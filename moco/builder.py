# Copyright (c) Meta Platforms, Inc. and affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleModel1(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_stack = nn.Sequential(
            nn.Linear(200, num_classes)
        )

    def forward(self, x):
        #x = self.flatten(x)
        return self.linear_stack(x)
        
class SimpleModel2(nn.Module):
    def __init__(self, num_classes):
        super(SimpleModel2, self).__init__()
        self.fc1 = nn.Linear(400, 200)
        self.fc2 = nn.Linear(200, num_classes)
        
    def forward(self, x):
        x = torch.flatten(x, 1)  # Flatten the input tensor
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class Simple1DNet(nn.Module):
    def __init__(self, input_length=200, num_classes=10):
        super(Simple1DNet, self).__init__()
        f = 5
        p = 1
        s = 1
        self.conv = nn.Conv1d(1, 16, kernel_size=f, stride=s, padding=p)
        self.pool = nn.MaxPool1d(2)
        # Assuming the input length is 200, calculate the flattened size after conv layers
        self.flatten = nn.Flatten()
        output_length =  (input_length-f+2*p)+1 #((input_length-f+2*p)/s)+1
        self.fc1 = nn.Linear(16 * output_length//2, num_classes)

    def forward(self, x):
        x = torch.reshape(x ,(-1,1, 200))
        x = F.relu(self.conv(x))
        x = self.pool(x)
        #x = self.flatten(x)
        #print("before reshape" ,x.shape)
        x = x.reshape((-1,1584))
        x = self.fc1(x)
        return x

class Simple1DNet3(nn.Module):
    def __init__(self, input_length=200, num_classes=128):
        super(Simple1DNet3, self).__init__()
        f = 5
        p = 1
        s = 1
        self.conv1 = nn.Conv1d(3, 16, kernel_size=f, stride=s, padding=p)
        self.pool = nn.MaxPool1d(2)
        # Assuming the input length is 200, calculate the flattened size after conv layers
        self.flatten = nn.Flatten()
        output_length = (input_length-f+2*p)+1 #((input_length-f+2*p)/s)+1
        self.fc1 = nn.Linear(16 * (output_length//2), num_classes)

    def forward(self, x):
        # x : [batch, time, features] -> [batch, features (channels), time]
        x = x.transpose(1, 2)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = self.flatten(x)  # 16 * output_length//2 = 16 * 198//2 = 1584
        x = self.fc1(x)
        return x


class SimpleLSTM(nn.Module):
    def __init__(self, input_size=3, hidden_size=128, num_layers=1, num_classes = 128):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)  # Fully connected layer for output

    def forward(self, x):
        # LSTM forward pass
        # x : [batch, time, features]
        out, (hn, cn) = self.lstm(x)
        out = self.fc(F.relu(out[:, -1, :]))  # Take the last output for final prediction
        return out
class MoCo(nn.Module):
    """
    Build a MoCo model with: a query encoder, a key encoder, and a queue
    https://arxiv.org/abs/1911.05722
    """

    def __init__(self, base_encoder, dim=128, K=65536, m=0.999, T=0.07, mlp=False):

        """
        dim: feature dimension (default: 128)
        K: queue size; number of negative keys (default: 65536)
        m: moco momentum of updating key encoder (default: 0.999)
        T: softmax temperature (default: 0.07)
        """
        super(MoCo, self).__init__()

        self.K = K
        self.m = m
        self.T = T

        # create the encoders
        # num_classes is the output fc dimension
        self.encoder_q = base_encoder(num_classes=dim)
        self.encoder_k = base_encoder(num_classes=dim)

        if mlp:  # hack: brute-force replacement of the last layer (named fc or fc1)
            fc = "fc" if hasattr(self.encoder_q, "fc") else "fc1"
            dim_mlp = getattr(self.encoder_q, fc).weight.shape[1]
            for encoder in (self.encoder_q, self.encoder_k):
                setattr(encoder, fc, nn.Sequential(
                    nn.Linear(dim_mlp, dim_mlp), nn.ReLU(), getattr(encoder, fc)
                ))

        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_k.data.copy_(param_q.data)  # initialize
            param_k.requires_grad = False  # not update by gradient

        # create the queue
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)

        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """
        Momentum update of the key encoder
        """
        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        # gather keys before updating queue
        keys = concat_all_gather(keys)

        batch_size = keys.shape[0]

        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0  # for simplicity

        # replace the keys at ptr (dequeue and enqueue)
        self.queue[:, ptr : ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.K  # move pointer

        self.queue_ptr[0] = ptr

    @torch.no_grad()
    def _batch_shuffle_ddp(self, x):
        """
        Batch shuffle, for making use of BatchNorm.
        *** Only support DistributedDataParallel (DDP) model. ***
        """
        # gather from all gpus
        batch_size_this = x.shape[0]
        x_gather = concat_all_gather(x)
        batch_size_all = x_gather.shape[0]

        num_gpus = batch_size_all // batch_size_this

        # random shuffle index
        idx_shuffle = torch.randperm(batch_size_all, device=x.device)

        # broadcast to all gpus
        torch.distributed.broadcast(idx_shuffle, src=0)

        # index for restoring
        idx_unshuffle = torch.argsort(idx_shuffle)

        # shuffled index for this gpu
        gpu_idx = torch.distributed.get_rank()
        idx_this = idx_shuffle.view(num_gpus, -1)[gpu_idx]

        return x_gather[idx_this], idx_unshuffle

    @torch.no_grad()
    def _batch_unshuffle_ddp(self, x, idx_unshuffle):
        """
        Undo batch shuffle.
        *** Only support DistributedDataParallel (DDP) model. ***
        """
        # gather from all gpus
        batch_size_this = x.shape[0]
        x_gather = concat_all_gather(x)
        batch_size_all = x_gather.shape[0]

        num_gpus = batch_size_all // batch_size_this

        # restored index for this gpu
        gpu_idx = torch.distributed.get_rank()
        idx_this = idx_unshuffle.view(num_gpus, -1)[gpu_idx]

        return x_gather[idx_this]

    def forward(self, im_q, im_k):
        """
        Input:
            im_q: a batch of query images
            im_k: a batch of key images
        Output:
            logits, targets
        """
        # compute query features
        q = self.encoder_q(im_q)  # queries: NxC
        q = nn.functional.normalize(q, dim=1)

        # compute key features
        with torch.no_grad():  # no gradient to keys
            self._momentum_update_key_encoder()  # update the key encoder

            if is_distributed():
                # shuffle for making use of BN
                im_k, idx_unshuffle = self._batch_shuffle_ddp(im_k)

            k = self.encoder_k(im_k)  # keys: NxC
            k = nn.functional.normalize(k, dim=1)

            if is_distributed():
                # undo shuffle
                k = self._batch_unshuffle_ddp(k, idx_unshuffle)

        # compute logits
        # Einstein sum is more intuitive
        # positive logits: Nx1

        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        # negative logits: NxK
        l_neg = torch.einsum("nc,ck->nk", [q, self.queue.clone().detach()])

        # logits: Nx(1+K)
        logits = torch.cat([l_pos, l_neg], dim=1)

        # apply temperature
        logits /= self.T

        # labels: positive key indicators
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)

        # dequeue and enqueue
        self._dequeue_and_enqueue(k)

        return logits, labels


# utils
def is_distributed():
    return torch.distributed.is_available() and torch.distributed.is_initialized()


@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    Returns the tensor unchanged when not running distributed (single process).
    """
    if not is_distributed():
        return tensor
    tensors_gather = [
        torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output
