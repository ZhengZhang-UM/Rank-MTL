import numpy as np


def views(x, name):
    # [centered aligned DE, centered original DE, absolute aligned DE]
    if name == "dual":
        return x[:, :290]
    if name == "absolute":
        return x[:, 145:]
    if name in ["spatial", "regional", "spectral", "asym"]:
        if name == "regional":
            x = x[:, 145:]
        v = x[:, :290].reshape(len(x), 2, 29, 5)
        groups = [
            [0, 1, 2, 3, 4],
            [5, 6, 18, 28],
            [7, 16],
            [8, 10, 11, 12, 14, 15, 17, 21, 27],
            [9, 13, 19, 20, 22, 23, 24, 25, 26],
        ]
        if name == "asym":
            left = [0, 4, 5, 16, 17, 13, 14, 15, 24, 25, 26, 27, 28]
            right = [3, 1, 6, 7, 8, 9, 10, 11, 22, 20, 19, 21, 18]
            return (v[:, :, left] - v[:, :, right]).reshape(len(x), 130)
        if name == "spectral":
            v = v - v.mean(axis=3, keepdims=True)
        f = np.stack([np.nanmean(v[:, :, g], axis=2) for g in groups], axis=2)
        return f.reshape(len(x), 50)
    raise ValueError(name)
