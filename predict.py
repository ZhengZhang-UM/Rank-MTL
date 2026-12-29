"""Inference on one person's cleaned EEG. No dataset or vehicle file is read."""

import numpy as np, pandas as pd, torch
from scipy.signal import periodogram
from pathlib import Path


def features(windows, trial, selected):
    x = np.asarray(windows, dtype=np.float32)
    trial = np.asarray(trial)
    selected = np.asarray(selected, dtype=bool)
    if x.ndim != 3 or x.shape[1:] != (29, 1000) or not np.isfinite(x).all():
        raise ValueError("Expected finite cleaned EEG [windows,29,1000] at 500 Hz")
    if trial.shape != selected.shape or trial.shape != (len(x),) or not selected.any():
        raise ValueError("Invalid trial metadata")
    a = x.astype("float64")
    r = (a @ a.transpose(0, 2, 1)).mean(0) / 1000
    val, u = np.linalg.eigh(r)
    if val.mean() <= 0:
        raise ValueError("Empty signal")
    align = (u * (0.95 * val + 0.05 * val.mean()) ** (-0.5)) @ u.T
    raw = x[selected]
    valid = raw.std(2) > 0
    if (valid.sum(1) < 20).any():
        raise ValueError("Fewer than 20 valid channels")
    ids = trial[selected]

    def de(z):
        f, p = periodogram(z, fs=500, window="hann")
        power = np.stack(
            [
                p[:, :, (f >= lo) & (f < hi)].sum(2) * 0.5
                for lo, hi in [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
            ],
            2,
        )
        v = 0.5 * np.log(2 * np.pi * np.e * np.maximum(power, 1e-20))
        v[~valid] = np.nan
        avg = pd.DataFrame(v.reshape(len(ids), 145)).groupby(ids, sort=False).mean()
        return (avg - avg.mean()).values, avg.values

    centered, absolute = de((align @ a[selected]).astype(x.dtype))
    return pd.unique(ids), np.hstack([centered, de(raw)[0], absolute])


from features import views


def predict(path, recipe="adaptive"):
    from paths import RUN

    root = RUN
    with np.load(path, allow_pickle=False) as data:
        ids, x = features(data["windows"], data["trial"], data["selected"])
    if len(ids) < 2:
        raise ValueError(
            "Include at least two trials of this driver for EEG centering."
        )
    out = pd.DataFrame({"trial": ids})
    for target in ["V", "A"]:
        if recipe not in ["STL", "adaptive", "decay"]:
            raise ValueError("Unknown recipe")
        with torch.inference_mode():
            model = torch.jit.load(
                str(root / f"{target}_{recipe}.pt"), map_location="cpu"
            )
            z = (
                model(
                    torch.tensor(
                        np.stack(
                            [views(x, r) for r in ["spatial", "regional", "spectral"]]
                        ),
                        dtype=torch.float32,
                    )
                )
                .mean(0)
                .numpy()
            )
        out[target + "_logit"] = z
        out[target + "_high"] = (z >= 0).astype(int)
    return out


if __name__ == "__main__":
    import sys

    print(predict(*sys.argv[1:]).to_csv(index=False))
