import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from training.data import load_revision_data

ROOT = Path(os.environ.get("MOBILEPLUS_ROOT", Path(__file__).resolve().parents[1]))


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_cpu_num(cpu_num: int):
    os.environ["OMP_NUM_THREADS"] = str(cpu_num)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
    os.environ["MKL_NUM_THREADS"] = str(cpu_num)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
    os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
    torch.set_num_threads(cpu_num)


def fedavg(states, counts):
    weights = np.asarray(counts, dtype=float) / sum(counts)
    return {
        key: sum(state[key] * float(w) for state, w in zip(states, weights))
        for key in states[0]
    }


def prepare():
    datasets, mean, std, metadata = load_revision_data(ROOT, "TRENTO", channels=[2])
    geo = pd.read_csv(
        ROOT / "datasets/core/trento/public/geo_nodes_metadata.csv"
    ).sort_values("node_id")
    groups = [(geo.grid_row.to_numpy() // 2 == k).nonzero()[0] for k in range(5)]
    assert sorted(np.concatenate(groups).tolist()) == list(range(95))
    return datasets, metadata, groups


def loss(prediction, truth, kind, valid=None):
    valid = truth != 0 if valid is None else valid
    error = prediction - truth
    return (error.square() if kind == "mse" else error.abs()).masked_fill(
        ~valid, 0
    ).sum() / valid.sum().clamp_min(1)
