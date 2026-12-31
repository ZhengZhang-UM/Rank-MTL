from pathlib import Path
import os, numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
from paths import RUN

os.chdir(RUN)
threadpool_limits(1)
t = pd.read_csv("trials.csv")
s = pd.read_csv("splits.csv", index_col=0)
lat = np.load("lateral.npy")
long = np.load("train_targets.npy")
y = np.load("ratings.npy")
folds = list(s) + ["refit"]


def normal(x):
    mu = np.nansum(x, 0) / np.maximum(np.isfinite(x).sum(0), 1)
    return mu, np.maximum(np.nan_to_num(x - mu).std(0), 1e-5)


def scale(x, fit):
    m, d = normal(x[fit])
    return np.clip(np.nan_to_num(x - m) / d, -5, 5)


def build():
    out = []
    for f, sid in enumerate(folds):
        role = (
            t.sid.map(s[sid]) if sid != "refit" else pd.Series("train", index=t.index)
        )
        tr, va, te = [role.eq(k).values for k in ["train", "val", "test"]]
        if f < 36:
            assert [t.sid[q].nunique() for q in [tr, va, te]] == [31, 4, 1] and (
                t.sid[te] == sid
            ).all()
        assert np.isnan(long[f, ~tr]).all()
        # Only training rows are passed to the driver teacher and regression targets.
        v = lat[tr]
        r = long[f, tr]
        ids = t.sid.values[tr]
        z = np.column_stack([r, v[:, [1, 4, 6, 41, 44, 45, 81, 84, 85]]])
        targets = np.zeros((len(t), 12))
        targets[tr] = scale(z, np.ones(len(z), bool))
        teacher = np.zeros((len(t), 2))
        # Driver-disjoint cross-fitted ridge teacher on lateral statistics.
        soft = np.full((len(ids), 2), np.nan)
        for held in np.array_split(
            np.random.default_rng(53).permutation(np.unique(ids)), 5
        ):
            b = np.isin(ids, held)
            a = ~b
            X = scale(v, a)
            Y = (y[tr][a] >= 5).astype(float)
            prior = Y.mean(0)
            coef = np.linalg.solve(
                X[a].T @ X[a] + 100 * np.eye(120), X[a].T @ (Y - prior)
            )
            soft[b] = np.clip(prior + X[b] @ coef, 0.025, 0.975)
        teacher[tr] = soft
        assert (
            np.isfinite(soft).all()
            and not targets[~tr].any()
            and not teacher[~tr].any()
        )
        out.append(
            [
                tr / tr.sum(),
                va / t.sid.map(t.sid.value_counts()).values / 4,
                te,
                targets,
                teacher,
            ]
        )
    np.savez(
        "folds.npz",
        **dict(
            zip(
                ["train", "val", "test", "targets", "teacher"], map(np.stack, zip(*out))
            )
        )
    )


if __name__ == "__main__":
    build()
