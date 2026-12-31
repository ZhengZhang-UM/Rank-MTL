"""Build a local benchmark from the released PPB-Emo CSVs or generate synthetic inputs."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt, butter, iirnotch, tf2sos
from predict import features
from paths import RUN

cols = ["NE_CH" + str(i) for i in range(1, 33) if i not in (3, 20, 27)]
sos = np.vstack(
    [
        tf2sos(*iirnotch(50, 30, fs=1000)),
        butter(4, [1, 40], fs=1000, btype="bandpass", output="sos"),
    ]
)


def clean(raw):
    new = []
    starts = []
    time = raw.UTC.to_numpy(dtype="int64")
    origin = int(time[0])
    time = time - origin
    assert (np.diff(time) > 0).all()
    x = raw[cols].values
    good = np.isfinite(x) & (abs(x) < 399900000)
    valid = good.sum(1) >= 20
    tt = time[valid]
    xx = x[valid]
    ok = good[valid]

    for ix in np.split(np.arange(len(tt)), np.where(np.diff(tt) > 50)[0] + 1):
        if len(ix) < 2 or tt[ix[-1]] - tt[ix[0]] < 1998:
            continue
        grid = np.arange(tt[ix[0]], tt[ix[-1]] + 1, 1)
        block = np.zeros((len(grid), 29))
        for c in range(29):
            ids = ix[ok[ix, c]]
            if len(ids) < 2:
                continue
            ts = tt[ids]
            if max(np.diff(ts).max(), ts[0] - grid[0], grid[-1] - ts[-1]) > 50:
                continue
            values = xx[ids, c]
            if np.ptp(values) < 1:
                continue
            block[:, c] = np.interp(grid, ts, values)
        use = np.ptp(block, axis=0) > 0
        if use.sum() < 20:
            continue
        h = block[:, use]
        h -= np.median(h, axis=0)
        h -= np.median(h, axis=1, keepdims=True)
        h = sosfiltfilt(sos, h, axis=0)
        h -= np.median(h, axis=0)
        mad = np.median(abs(h), axis=0) * 1.4826
        h = np.clip(h / np.maximum(mad, 1e-6), -8, 8)
        block[:, use] = h
        block = block[::2]
        for z0 in range(0, len(block) - 999, 1000):
            w = block[z0 : z0 + 1000]
            eligible = w.std(axis=0) > 1e-5
            if eligible.sum() < 20:
                continue
            w[:, ~eligible] = 0
            starts.append(origin + int(grid[0]) + 2 * z0)
            new.append(w.T.astype("float32"))

    return new, starts


def lateral(u, sec):
    grid = np.arange(0, 30, 0.05)
    trial = []
    for col in ["Steering wheel position", "Lateral acceleration", "Lateral velocity"]:
        a = np.interp(grid, sec, u[col])
        for seg in [a, *np.split(a, 3)]:
            dv = np.diff(seg)
            trial.extend(
                [
                    seg.mean(),
                    seg.std(),
                    np.mean(abs(seg)),
                    np.max(abs(seg)),
                    np.mean(abs(dv)),
                    dv.std(),
                    np.mean(np.signbit(dv[1:]) != np.signbit(dv[:-1])),
                    *np.quantile(seg, [0.1, 0.5, 0.9]),
                ]
            )

    return trial


def archive(args):
    lab = pd.read_excel(args.labels).set_index("PPB_Emo_dataset@Physiological_data")
    if not lab.index.is_unique or len(lab) != 240:
        raise ValueError("Expected 240 released PPB-Emo trials")
    for j, key in enumerate(sorted(lab.index)):
        sid = key.split("-")[-2]
        if Path(key).name != key or not sid.startswith("P") or not sid[1:].isdigit():
            raise ValueError(key)
        raw = pd.read_csv(
            args.eeg / sid / (key + ".csv"), usecols=cols + ["UTC", "rec_time"]
        )
        xs, starts = clean(raw)
        if not xs:
            continue
        db = pd.read_csv(args.driving / sid / (key.replace("@EEG", "@DBD") + ".csv"))

        def zero(frame, col):
            origin = frame.UTC - pd.to_timedelta(frame[col]).dt.total_seconds().mul(
                1000
            ).round().astype("int64")
            if origin.nunique() != 1:
                raise ValueError("Inconsistent recording clock")
            return origin.iloc[0]

        origin = zero(db, "rec-time")
        if origin != zero(raw, "rec_time"):
            raise ValueError("Mismatched UTC origins")
        t = db.UTC.to_numpy(dtype="int64")
        assert np.all(np.diff(t) > 0)
        accs = []
        for start in starts:
            end = start + 2000
            i = t.searchsorted(start, side="right") - 1
            k = t.searchsorted(end)
            acc = np.nan
            if i >= 0 and k < len(t) and np.diff(t[i : k + 1]).max() <= 100:
                acc = (
                    np.trapezoid(
                        np.interp(np.arange(start, end + 1), t, db.Acceleration)
                    )
                    / 2000
                )
            accs.append(acc)
        yield sid, j, np.asarray(xs), (
            np.asarray(starts) - origin
        ) / 1000, accs, lab.loc[key, ["valence", "arousal"]].to_numpy(float), lateral(
            db, (db.UTC - origin) / 1000
        )


def synthetic():
    rng = np.random.default_rng(10)
    for i in range(36):
        for j in range(2):
            yield f"S{i:02}", 2 * i + j, rng.normal(size=(3, 29, 1000)).astype(
                "float32"
            ), np.array([1.0, 11.0, 21.0]), rng.normal(size=3), rng.integers(
                1, 10, size=2
            ), rng.normal(
                size=120
            )


def build(records):
    rows = []
    all_windows = []
    lat = []
    ratings = {}
    for sid, j, xs, seconds, acc, y, v in records:
        ok = all(np.any((seconds >= lo) & (seconds <= lo + 8)) for lo in (0, 10, 20))
        for x, sec, a in zip(xs, seconds, acc):
            rows.append((sid, j, sec, a, ok and 0 <= sec <= 28))
            all_windows.append(x)
        if ok:
            ratings[j] = y
            lat.append(v)
    w = pd.DataFrame(rows, columns=["sid", "trial", "seconds", "acc", "selected"])
    selected = w[w.selected]
    t = selected[["sid", "trial"]].drop_duplicates().reset_index(drop=True)
    if len(t.sid.unique()) != 36:
        raise ValueError("This release expects exactly 36 retained drivers")
    ids = [
        k
        for k in np.random.default_rng(41).permutation(sorted(w.sid.unique()))
        if k in set(t.sid)
    ]
    s = pd.DataFrame(index=sorted(ids))
    for i, k in enumerate(ids):
        s[k] = np.select(
            [s.index == k, s.index.isin(np.roll(ids, -i - 1)[:4])],
            ["test", "val"],
            "train",
        )
    eeg = np.full((len(t), 435), np.nan)
    for k in ids:
        g = w[w.sid == k]
        args = dict(
            windows=np.stack([all_windows[i] for i in g.index]),
            trial=g.trial.values,
            selected=g.selected.values,
        )
        order, x = features(**args)
        eeg[t.set_index("trial").index.get_indexer(order)] = x
        if k == ids[0] or (len(order) >= 2 and not (RUN / "example.npz").exists()):
            if len(order) >= 2:
                np.savez_compressed(RUN / "example.npz", **args)
    y = np.stack([ratings[j] for j in t.trial])
    t["Vhigh"], t["Ahigh"] = (y >= 5).astype(int).T
    t.to_csv(RUN / "trials.csv", index=False)
    s.to_csv(RUN / "splits.csv", index_label="sid")
    np.save(RUN / "ratings.npy", y)
    np.save(RUN / "eeg.npy", eeg[:, :290])
    np.save(RUN / "aligned.npy", eeg[:, 290:])
    lat = pd.DataFrame(lat)
    np.save(RUN / "lateral.npy", (lat - lat.groupby(t.sid).transform("mean")).values)
    w = selected

    targets = []
    for fold in list(s) + ["refit"]:
        train = w if fold == "refit" else w[w.sid.map(s[fold]) == "train"]
        med = train.acc.groupby(train.seconds // 2).median()
        r = train.acc - (train.seconds // 2).map(med).fillna(train.acc.median())
        stats = (
            pd.concat(
                [
                    r.groupby(train.trial).mean(),
                    r.abs().groupby(train.trial).mean(),
                    r.groupby(train.trial).std(),
                ],
                axis=1,
            )
            .reindex(t.trial)
            .values
        )

        targets.append(stats)
    np.save(RUN / "train_targets.npy", np.stack(targets))
    print(len(t), "trials", len(w), "windows", len(ids), "drivers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    for arg in ["labels", "eeg", "driving"]:
        parser.add_argument("--" + arg, type=Path)
    args = parser.parse_args()
    if not args.demo and not all([args.labels, args.eeg, args.driving]):
        parser.error("Supply --demo or all three dataset paths")
    if RUN.exists() and any(RUN.iterdir()):
        raise SystemExit(
            "Choose an empty RANK_RUN directory to avoid mixing experiments."
        )
    RUN.mkdir(exist_ok=True, parents=True)
    build(synthetic() if args.demo else archive(args))
    import targets

    targets.build()
