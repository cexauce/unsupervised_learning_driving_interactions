# Unsupervised Interaction Classification

Colombe M'Boungou, Sascha Hornhauer — Center for Robotics (CAOR)

Identify and cluster typical **interactions between road agents** from their trajectories, **without
labels**.

<p align="center">
  <img src="docs/images/two_cars_intersection.jpg" width="700" alt="Two cars at a 4-way intersection: A turns left, B goes straight">
  <br>
  <em>A typical 2-car interaction: A and B arrive at a 4-way intersection at the same time. B has
  priority, so A waits, B goes straight, then A turns left.</em>
</p>

## Motivation

In road traffic, a social interaction is "a dynamic sequence of acts that mutually consider the
actions and reactions of individuals through information exchange process between two or more agents
to maximize benefits and minimize costs" (Wang et al., *Social Interactions for Autonomous Driving: A Review and Perspectives*, 2022).
Yielding at an intersection, overtaking, or letting a pedestrian cross are typical examples. There are
far too many such scenarios to enumerate, collect and annotate one by one, so we want to discover them
from data, in an unsupervised way.

This is useful for:

- **Autonomous driving.** Prediction methods based on physics and map data have no access to other
  agents' intentions. Knowing the typical interactions, including how human drivers bend the rules,
  helps predict what they will do. It also helps mine the rare interesting scenarios out of driving
  logs, where most samples are just the ego car driving straight, to build training and test sets.
- **Road safety and urban planning.** Analyzing infrastructure, traffic and accidents.

Unsupervised learning also scales to large datasets and can find patterns nobody anticipated. The
main challenges are the lack of labels, the large variability within each scenario (the same overtake
looks different depending on the driver, traffic, weather, ...), missing context (turn signals, traffic
signs), and evaluation: clustering metrics tell how well the data separates, not whether the clusters
are meaningful.

## Approach

We focus on **2-vehicle interactions** and learn a representation of them with contrastive learning.

1. **Finding driving encounters.** Pairs of GPS samples from two different vehicles that are less than
   100 m and 5 s apart are found with a KD-tree. They are grouped into temporally contiguous sequences
   per vehicle pair (a new encounter starts after a 10 min gap), and each encounter is resampled to
   200 time steps. *This preprocessing is not part of this repository; the training script starts
   from its output (see [Data](#data)).*
2. **Input encoding.** Each time step is the position of the other vehicle in **relative polar
   coordinates** `(r, cos θ, sin θ)`: `r` is the distance between the two vehicles and θ the angle to
   the other vehicle. Absolute coordinates are arbitrary and irrelevant to the interaction, and the
   signs of `cos θ` and `sin θ` directly tell where the other vehicle is relative to the ego vehicle.
3. **Contrastive learning.** An encoder (1D CNN or LSTM) is trained with
   [MoCo](https://arxiv.org/abs/1911.05722) to map each encounter to a 128-d vector, so that two
   augmented views of the same encounter are close and different encounters are far apart.
4. **Analysis of the embedding.** Clustering (each cluster should be a type of interaction), t-SNE
   visualization, nearest neighbours of an encounter, and outliers (Mahalanobis distance to a Gaussian
   fitted on the vectors).

The model was trained on **2,579 driving encounters** extracted from the University of Michigan
Safety Pilot Model Deployment (SPMD)
connected-vehicle dataset. Applying the same method to the HAIBRID dataset, interactions with more than
two agents (e.g. three cars at a junction, a car yielding to a pedestrian), and richer encoders are
next steps.

## Setup

Python 3.11 or newer. A GPU is used automatically when one is available; CPU works too (an
epoch on ~2500 encounters takes a few seconds with the LSTM).

```bash
conda create -n uic python=3.11 pip
conda activate uic
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision   # CPU only; skip for the CUDA build
pip install -r requirements.txt
```

[requirements.txt](requirements.txt) covers training and the feature analysis (scikit-learn,
matplotlib); its lower bounds are the versions this was tested with. Optional extras, not included:
`pip install jupyter` for `AnimateEncounter.py`, and detectron2 for `detection/`.

All commands below are run from the repository root.

## Data

The data is not in the repo. By default it is read from
`../Data/Relative Polar Coord r_cos_sin.csv`, a CSV with one row per (encounter, time step):

| (any)  | encounter_id | r     | cos θ  | sin θ  |
|--------|--------------|-------|--------|--------|
| 0      | 0            | 41.2  | 0.98   | 0.17   |
| 1      | 0            | 40.9  | 0.98   | 0.18   |
| ...    | ...          | ...   | ...    | ...    |

- Rows of an encounter are in time order; every encounter has the same number of steps (200).
- Column 1 is ignored (usually the saved index), `encounter_id` is column 2, and the features
  are columns 3 onwards.

## Training

```bash
# real data
python main_moco1.py "../Data/Relative Polar Coord r_cos_sin.csv" -b 64 --moco-k 1024 --save-dir runs/lstm

# synthetic encounters, to check that everything runs
python main_moco1.py --dummy --epochs 2 -b 64 --moco-k 1024
```

A checkpoint is saved to `--save-dir` after every epoch (`checkpoint_0000.pth.tar`, ...). It stores
the model, the optimizer, the encoder name and the normalization used for `r`.
Resume with `--resume runs/lstm/checkpoint_0099.pth.tar`.

Main options:

| Option | Default | Meaning |
|---|---|---|
| `CSV` (positional) | `../Data/Relative Polar Coord r_cos_sin.csv` | path to the data |
| `--dummy` | off | use synthetic encounters instead of the CSV |
| `-e, --encoder` | `lstm` | `lstm` or `conv1d` |
| `-b, --batch-size` | 256 | batch size |
| `--moco-k` | 65536 | number of negatives in the queue; **set it lower** (see below) |
| `--epochs` | 200 | number of epochs |
| `--lr`, `--cos` | 0.03 | learning rate; `--cos` for a cosine schedule (otherwise ÷10 at epochs 120 and 160) |
| `--noise-r` | 0.5 | std (meters) of the noise added to `r` to make the two views |
| `--aug-plus` | off | also flip the reference vehicle (θ → θ + π) half of the time and add noise to θ |
| `--mlp` | off | MLP projection head (MoCo v2) |
| `--moco-t` | 0.07 | softmax temperature (MoCo v2 uses 0.2) |
| `--save-dir` | `runs` | where checkpoints are written |
| `--resume` | | checkpoint to resume from |
| `--gpu` | | use one specific GPU |

**Choosing `--moco-k`:** keep it below the number of encounters (otherwise old copies of an
encounter are used as its own negatives) and a multiple of the batch size, e.g. `-b 64 --moco-k 1024`.

## Using the trained encoder

```python
import torch
import dataset, moco.builder, moco.loader
from main_moco1 import encoders

ckpt = torch.load("runs/lstm/checkpoint_0199.pth.tar", map_location="cpu")
state = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}
model = moco.builder.MoCo(encoders[ckpt["arch"]], K=state["queue"].shape[1])
model.load_state_dict(state)
model.eval()

data = dataset.load_encounters_csv("../Data/Relative Polar Coord r_cos_sin.csv")
x = moco.loader.Normalize(**ckpt["normalize"])(torch.as_tensor(data))
with torch.no_grad():
    features = model.encoder_q(x)  # [N_encounters, 128]
```

From there, e.g. `sklearn.cluster.KMeans` on `features` to get interaction groups, `sklearn.manifold.TSNE`
to visualize them, or `torch.cdist` to find the nearest neighbours of an encounter.

> Checkpoints in `checkpoints/` produced before December 2026 were trained on a scrambled
> version of the input (time and feature axes mixed up) and should be retrained.

## Repository layout

| Path | Content |
|---|---|
| `main_moco1.py` | MoCo training on encounter trajectories (**main script**) |
| `dataset.py` | CSV loader, synthetic encounter generator, `TimeSeriesDataset` |
| `moco/builder.py` | MoCo model (query/key encoders, queue) and the encoders `SimpleLSTM`, `Simple1DNet3` |
| `moco/loader.py` | trajectory augmentations (`AugNoiseR`, `AugNoiseTheta`, `AugReferenceSwitch`, `Normalize`) |
| `docs/` | project report and slides (`CAOR___Unsupervised_Interaction_Classification.pdf`, `Presentation.pdf/.pptx`); `docs/images/` holds the README images |
| `results/` | outputs of the analysis notebook (t-SNE plots, nearest neighbours); not tracked by git |
| `AnimateEncounter.py` | helper to animate an encounter from its GPS coordinates; paste into a Jupyter notebook (needs `jupyter`, it is not an importable module) |
| `main_moco.py`, `main_lincls.py`, `detection/` | original MoCo code for images (ImageNet), kept for reference |

Of the original image code, `main_moco.py` runs on CPU or a single GPU, e.g. on fake images:
`python main_moco.py -a resnet18 -b 64 --moco-k 1024 --dummy DIR`. `main_lincls.py` still requires
CUDA, and `detection/` requires detectron2 (see [detection/README.md](detection/README.md)).

## Credits and license

Based on the official [MoCo implementation](https://github.com/facebookresearch/moco) by Meta
(MIT license, see [LICENSE](LICENSE)):

```
@Article{he2019moco,
  author  = {Kaiming He and Haoqi Fan and Yuxin Wu and Saining Xie and Ross Girshick},
  title   = {Momentum Contrast for Unsupervised Visual Representation Learning},
  journal = {arXiv preprint arXiv:1911.05722},
  year    = {2019},
}
@Article{chen2020mocov2,
  author  = {Xinlei Chen and Haoqi Fan and Ross Girshick and Kaiming He},
  title   = {Improved Baselines with Momentum Contrastive Learning},
  journal = {arXiv preprint arXiv:2003.04297},
  year    = {2020},
}
```
