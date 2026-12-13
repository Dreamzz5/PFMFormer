"""Score the saved 12-step forecasts on the common nonzero test targets."""

import argparse
import os
from pathlib import Path

import numpy as np

CHANNELS = {
    "milan": ["sms", "calls", "internet"],
    "trento": ["sms", "calls", "internet"],
    "shanghai": ["call_duration", "call_count"],
}
NODES = {"trento": 94, "milan": 182, "shanghai": 320}


def metrics(y, p):
    if y.shape != p.shape or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite, matching targets and predictions")
    m = y != 0
    if not m.any():
        raise ValueError("No scored targets")
    z = y[m].astype(float)
    err = p[m].astype(float) - z
    rmse = np.sqrt(np.mean(err**2))
    return (
        len(err),
        abs(err).mean(),
        rmse,
        1 - (rmse / z.std()) ** 2 if z.std() else np.nan,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city", choices=CHANNELS)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    root = Path(os.getenv("MOBILEPLUS_ROOT", Path(__file__).resolve().parents[1]))
    city = args.city
    n = NODES[city]
    names = CHANNELS[city]
    with np.load(args.predictions) as f:
        np.testing.assert_array_equal(f["forecast_origin"], np.arange(7580, 8917))
        p = f["prediction"][:, :, :n]
    if p.ndim == 3:
        p = p[..., None]
    with np.load(root / "datasets/core" / city / "test.npz") as f:
        y = f["y"][:, :, :n, : len(names)].astype("float32")
    if city == "trento" and p.shape[-1] == 1:
        names = ["internet"]
        y = y[..., 2:3]
    if p.shape != y.shape or y.shape != (1337, 12, n, len(names)):
        raise ValueError((p.shape, y.shape))
    print("channel,horizon,count,mae,rmse,r2")
    for j, c in enumerate(names):
        for h in ["all", *range(1, 13)]:
            ix = slice(None) if h == "all" else h - 1
            print(c, h, *metrics(y[:, ix, :, j], p[:, ix, :, j]), sep=",")


if __name__ == "__main__":
    main()
