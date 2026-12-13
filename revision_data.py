"""Timestamped, purged datasets for reviewer experiments; original NPZ files stay intact."""

import hashlib
from pathlib import Path

import numpy as np
import torch

FEATURE_NAMES = {
    "MILAN": ["sms", "calls", "internet"],
    "TRENTO": ["sms", "calls", "internet"],
    "SHANGHAI": ["call_duration", "call_count"],
}
SEASONAL_LAGS = (144, 1008)  # one day and one week at 10-minute resolution


def seasonal_windows(
    timeline, starts, history, horizon, availability_start, lags=SEASONAL_LAGS
):
    """Seasonal reference windows for forecast origins `starts`, on any device.

    A lag is valid only if its window lies inside the availability interval and ends
    before the forecast origin's observed history. This is the single definition of
    that rule; the CPU dataset and the GPU input cache both call it.
    Returns (seasonal [n, len(lags), history+horizon, ...], mask [n, len(lags)]).
    """
    starts = torch.as_tensor(starts, device=timeline.device, dtype=torch.long)
    length = history + horizon
    seasonal = timeline.new_zeros(len(starts), len(lags), length, *timeline.shape[1:])
    mask = timeline.new_zeros(len(starts), len(lags))
    offsets = torch.arange(length, device=timeline.device)
    for j, lag in enumerate(lags):
        begin = starts - lag
        valid = (begin >= availability_start) & (begin + length <= starts + history)
        seasonal[valid, j] = timeline[begin[valid, None] + offsets]
        mask[valid, j] = 1
    return seasonal, mask


class RevisionDataset(torch.utils.data.Dataset):
    def __init__(self, x, y, timeline, starts, availability_start):
        self.x, self.y = torch.from_numpy(x), torch.from_numpy(y)
        self.timeline = torch.from_numpy(timeline)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.availability_start = availability_start

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        w = self.x.shape[1]
        seasonal, mask = seasonal_windows(
            self.timeline,
            self.starts[index : index + 1],
            w,
            self.y.shape[1],
            self.availability_start,
        )
        start = int(self.starts[index])
        return {
            "x": self.x[index],
            "y": self.y[index],
            "seasonal": seasonal[0],
            "seasonal_mask": mask[0],
            "forecast_origin": torch.tensor(start + w),
        }


def load_revision_data(
    root, city, fraction=1.0, channels=None, *, replay_start_day=None
):
    if not 0 < fraction <= 1:
        raise ValueError("Training fraction must be in (0, 1]")
    root = Path(root)
    xs, ys, fingerprints = [], [], {}
    names = FEATURE_NAMES[city]
    channels = list(range(len(names))) if channels is None else list(channels)
    if (
        not channels
        or len(set(channels)) != len(channels)
        or any(i not in range(len(names)) for i in channels)
    ):
        raise ValueError("Invalid or repeated target channel indices")
    splits = ("train", "val", "test") if replay_start_day is None else ("train",)
    for split in splits:
        path = root / "datasets/core" / city.lower() / f"{split}.npz"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        fingerprints[split] = digest.hexdigest()
        with np.load(path) as data:
            raw_x, raw_y = data["x"], data["y"]
            xs.append(
                raw_x[..., channels + [len(names), len(names) + 1]].astype(np.float32)
            )
            ys.append(raw_y[..., channels].astype(np.float32))
            if not np.isfinite(xs[-1]).all() or not np.isfinite(ys[-1]).all():
                raise ValueError(
                    "Nonfinite input/target values require an explicit preprocessing policy"
                )
    w, h, c = xs[0].shape[1], ys[0].shape[1], len(channels)
    if replay_start_day is not None:
        # The validation and evaluation weeks are consecutive. Keep only
        # origins whose complete targets fit within their assigned interval.
        validation_start = (replay_start_day - 7) * 144 - w
        test_start = replay_start_day * 144 - w
        test_stop = (replay_start_day + 7) * 144 - w - h + 1
        if not h <= validation_start < test_start < test_stop <= len(xs[0]):
            raise ValueError("The replay must fit inside the original training archive")
        boundaries = (0, validation_start, test_start, test_stop)
        xs = [xs[0][first:last] for first, last in zip(boundaries, boundaries[1:])]
        ys = [ys[0][first:last] for first, last in zip(boundaries, boundaries[1:])]
    lengths = [len(x) for x in xs]
    offsets = np.cumsum([0] + lengths[:-1]).tolist()
    timeline = np.concatenate(
        [*(x[:, 0, :, :c] for x in xs), xs[-1][-1, 1:, :, :c], ys[-1][-1]], axis=0
    )
    for x, y, start in zip(xs, ys, offsets):
        for j in range(w):
            if not np.allclose(
                x[:, j, :, :c], timeline[start + j : start + j + len(x)], equal_nan=True
            ):
                raise ValueError("Inputs are not consecutive aligned windows")
        for j in range(h):
            if not np.allclose(
                y[:, j],
                timeline[start + w + j : start + w + j + len(y)],
                equal_nan=True,
            ):
                raise ValueError("Targets do not align with reconstructed observations")
    stops = [lengths[0] - h + 1, lengths[1] - h + 1, lengths[2]]
    if min(stops) < 1:
        raise ValueError("Splits too short to purge target overlaps")
    selected = max(1, int(stops[0] * fraction))
    availability_start = stops[0] - selected
    train_x = xs[0][availability_start : stops[0], ..., :c]
    mean = train_x.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    std = train_x.std(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-6)
    timeline = (timeline - mean) / std
    datasets = []
    ranges = []
    for i, (x, y, start, stop) in enumerate(zip(xs, ys, offsets, stops)):
        begin = availability_start if i == 0 else 0
        x = x[begin:stop].copy()
        x[..., :c] = (x[..., :c] - mean) / std
        starts = np.arange(start + begin, start + stop)
        datasets.append(
            RevisionDataset(x, y[begin:stop], timeline, starts, availability_start)
        )
        ranges.append(
            {
                "input_start": int(starts[0]),
                "first_target": int(starts[0] + w),
                "target_end_exclusive": int(starts[-1] + w + h),
            }
        )
    assert ranges[0]["target_end_exclusive"] <= ranges[1]["first_target"]
    assert ranges[1]["target_end_exclusive"] <= ranges[2]["first_target"]
    metadata = {
        "city": city,
        "channels": [names[j] for j in channels],
        "channel_indices": channels,
        "nodes": xs[0].shape[2],
        "history": w,
        "horizon": h,
        "original_split_sizes": lengths,
        "split_sizes": [len(ds) for ds in datasets],
        "ranges": ranges,
        "train_fraction": fraction,
        "availability_start": availability_start,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "sha256": fingerprints,
        "filtering": "provided nodes retained; original filter unknown",
        "aggregation": "provided grid pooling; sum for Milan/Trento per builder",
        "zero_fractions": {
            split: (ds.y.numpy() == 0).mean(axis=(0, 1, 2)).tolist()
            for split, ds in zip(("train", "val", "test"), datasets)
        },
    }
    if replay_start_day is not None:
        metadata["replay_start_day"] = replay_start_day
    return datasets, mean, std, metadata
