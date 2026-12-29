from train import *
from itertools import product


def score(logits):
    y = (rating.T >= 4)[None, :, None, :]
    va = data["val"][:36, None, None, :]
    hit = (((logits >= 0) == y) * va).sum(-1)
    ce = ((np.logaddexp(0, logits) - y * logits) * va).sum(-1)
    return hit, ce


def evaluate():
    cols = {}
    meta = []
    for seed in seeds:
        for h in range(len(cfg)):
            p = np.load(f"r{h}_{seed}.npz")
            x = p["logit"].reshape(36, 2, 3, 3, len(t)).astype(float)
            assert np.allclose(
                score(x.reshape(36, 2, 9, len(t)))[0], p["acc"], atol=1e-6
            )
            for i, v in enumerate(regions):
                cols[seed, h, v] = x[:, :, i]
            cols[seed, h, "mix"] = x.mean(2)
    for h, v in product(range(len(cfg)), regions + ["mix"]):
        cols["avg", h, v] = np.mean([cols[ss, h, v] for ss in seeds], 0)
    # One matched setting per fold for all three arms. No test labels involved.
    chosen = []
    for policy, keys in [
        ("primary", [("avg", h, "mix") for h in range(4)]),
        ("view_select", [("avg", h, v) for h in range(4) for v in regions + ["mix"]]),
        ("seed_select", [(ss, h, "mix") for ss in seeds for h in range(4)]),
    ]:
        a = np.stack([cols[k] for k in keys])
        hits, ce = score(a)
        pick = np.lexsort((ce.mean(-1), -hits.mean(-1).round(7)), axis=0)[0]
        out = a[pick, np.arange(36)[:, None], np.arange(2)]
        cols[policy, "val", "val"] = out
        for i, j in np.ndindex(36, 2):
            chosen.append([policy, list(s)[i], "VA"[j], *keys[pick[i, j]]])
    pd.DataFrame(
        chosen, columns=["policy", "sid", "target", "seed", "setting", "view"]
    ).to_csv("choices.csv", index=False)
    for seed in seeds + ["avg"]:
        cols[seed, "all", "mix"] = np.mean([cols[seed, h, "mix"] for h in range(4)], 0)
    rows = []
    preds = []
    rng = np.random.default_rng(53)
    boot = rng.integers(0, 36, (20000, 36))
    test = data["test"][:36]
    assert (test.sum(0) == 1).all()
    for (seed, h, v), x in cols.items():
        va = score(x)[0].mean(0) * 100
        for j, k in enumerate("VA"):
            z = x[:, j].transpose(0, 2, 1)[test]
            idx = np.where(test)[1]
            y = rating[idx, j] >= 4
            correct = (z >= 0) == y[:, None]
            acc = (
                np.stack([correct[t.sid.values[idx] == sid].mean(0) for sid in s]) * 100
            )
            for a, arm in enumerate(methods):
                diff = acc[:, a] - acc[:, 0]
                lo, hi = np.percentile(diff[boot].mean(1), [2.5, 97.5])
                rows.append(
                    [
                        seed,
                        h,
                        v,
                        k,
                        arm,
                        acc[:, a].mean(),
                        diff.mean(),
                        lo,
                        hi,
                        correct[:, a].mean() * 100,
                        correct[~y, a].sum(),
                        correct[y, a].sum(),
                        (diff > 0).sum(),
                        (diff == 0).sum(),
                        (diff < 0).sum(),
                        va[j, a],
                    ]
                )
                preds.append(
                    pd.DataFrame(
                        dict(
                            seed=seed,
                            setting=h,
                            view=v,
                            target=k,
                            arm=arm,
                            trial=t.trial.values[idx],
                            sid=t.sid.values[idx],
                            label=y.astype(int),
                            logit=z[:, a],
                            correct=correct[:, a],
                        )
                    )
                )
    df = pd.DataFrame(
        rows,
        columns="seed setting view target arm ACC gain lo hi pooled low high win tie loss validation".split(),
    )
    df.to_csv("summary.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv("predictions.csv", index=False)
    print(
        df[(df.setting == "val") | ((df.seed == "avg") & (df.setting == "all"))]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    evaluate()
