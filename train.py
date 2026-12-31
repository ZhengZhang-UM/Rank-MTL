from pathlib import Path
import os, time, torch, numpy as np, pandas as pd
from torch.nn import functional as F
from features import views
from paths import RUN

os.chdir(RUN)
torch.set_num_threads(1)
device = (
    "cuda"
    if torch.cuda.is_available() and os.environ.get("RANK_DEVICE") != "cpu"
    else "cpu"
)


def gpu(x):
    return torch.as_tensor(x, device=device, dtype=torch.float32)


regions = ["spatial", "regional", "spectral"]
methods = ["STL", "adaptive", "decay"]
arms = methods * 3
seeds = [53, 17, 29, 71, 97]
# LR, dropout, ranking, within weight, auxiliary ratio, teacher coefficient
cfg = [
    (0.001, 0.40, 0.4, 0.8, 0.50, 0.60),
    (0.0006, 0.5, 0.7, 0.9, 0.25, 0.30),
    (0.0016, 0.3, 0.2, 0.65, 0.75, 0.10),
    (0.0008, 0.35, 1.0, 1.0, 0.35, 0.0),
]
DEFAULT_SEED, DEFAULT_SETTING = 7, 13
grid_settings = range(len(cfg))
cfg = dict(enumerate(cfg))
cfg[13] = (0.0009, 0.30, 0.30, 0.80, 1.25, 0.0)
K = len(arms)
s = pd.read_csv("splits.csv", index_col=0)
t = pd.read_csv("trials.csv")
data = dict(np.load("folds.npz"))
eeg = np.column_stack([np.load("eeg.npy"), np.load("aligned.npy")])
rating = np.load("ratings.npy")


def train(seed, setting, refit=None, *, electrode=False, no_rank=False):
    name = f"r{setting}_{seed}"
    lr, drop, rank_w, within, ratio, kd_w = cfg[setting]
    if electrode:
        name += "_electrode"
    if no_rank:
        name += "_no_rank"
        rank_w = 0.0
    if not np.array_equal(t[["Vhigh", "Ahigh"]].values, rating >= 5):
        raise ValueError("Re-run prepare.py in a fresh directory for threshold 5.")
    start = time.time()
    torch.manual_seed(seed)
    fold = slice(0, 36) if refit is None else slice(36, 37)
    nf = len(data["train"][fold])
    n = len(t)
    m = nf * 2

    def expand(x):
        return gpu(x).repeat_interleave(2 * K, 0)

    tr, va, targets = [expand(data[k][fold]) for k in ["train", "val", "targets"]]
    teacher = gpu(
        data["teacher"][fold].transpose(0, 2, 1).reshape(m, n)
    ).repeat_interleave(K, 0)
    nx = np.stack([views(eeg, r) for r in regions])
    d = 25
    if electrode:
        d = 145
        levels = eeg[:, :290].reshape(n, 2, 29, 5)
        contrast = levels - levels.mean(-1, keepdims=True)
        nx = np.stack([eeg[:, :290], eeg[:, 145:], contrast.reshape(n, 290)])
    norm = []
    for mask in data["train"][fold] > 0:
        q = nx[:, mask]
        mu = np.nansum(q, 1) / np.maximum(np.isfinite(q).sum(1), 1)
        norm.append([mu, np.maximum(np.nan_to_num(q - mu[:, None, :]).std(1), 1e-5)])
    norm = np.array(norm)
    X = torch.nan_to_num(
        (gpu(nx)[None] - gpu(norm[:, 0])[:, :, None, :])
        / gpu(norm[:, 1])[:, :, None, :]
    ).clamp(-5, 5)
    X = X[:, None, :, None].expand(-1, 2, -1, 3, -1, -1).reshape(m * K, n, 2 * d)
    y = gpu(rating.T).repeat(nf, 1).repeat_interleave(K, 0)
    signs = (y[:, :, None] - y[:, None, :]).sign()
    y = (y >= 5).float()
    same = gpu(np.equal.outer(t.sid.values, t.sid.values))
    pair = within * same / same.sum(1, keepdim=True) + (1 - within) * tr[:, None, :]
    assert not ((pair * (tr[:, None, :] == 0) * tr[:, :, None]).sum() > 0)

    def weights(a, b):
        return torch.nn.Parameter(
            (torch.randn(m, a, b, device=device) / a**0.5).repeat_interleave(K, 0)
        )

    def bias(a):
        return torch.nn.Parameter(torch.zeros(m * K, 1, a, device=device))

    W, B, S, T, G, H, U, C = (
        weights(d, 96),
        bias(96),
        weights(d, 96),
        bias(96),
        weights(192, 96),
        bias(96),
        weights(96, 4),
        bias(4),
    )
    # Independent auxiliary branch and expanded vehicle head, no new emotion inputs.
    gen = torch.Generator(device=device).manual_seed(139)

    def extra(a, b):
        return torch.nn.Parameter(
            (
                torch.randn(m, a, b, generator=gen, device=device) / a**0.5
            ).repeat_interleave(K, 0)
        )

    D, E, R, J = extra(96, 9), bias(9), extra(2 * d, 32), bias(32)
    params = [W, B, S, T, G, H, U, C, D, E, R, J]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.001, fused=(device == "cuda"))

    def arm(names):
        return gpu([a in names for a in arms]).repeat(m)

    split = arm(["decay"])[:, None, None]
    dyn = arm(["adaptive", "decay"])
    wide = arm(["decay"])[:, None]
    kd = arm(["decay"])[:, None]
    joint = 1 - arm(["STL"])

    def enc(x, w, b):
        return F.gelu(F.layer_norm(x @ w + b, (w.size(-1),)))

    def forward(training):
        a = enc(X[:, :, :d], W, B)
        b = enc(X[:, :, d:], S, T)
        g = (torch.cat((a, b), 2) @ G + H).sigmoid()
        z = g * a + (1 - g) * b + 0.15 * a * b
        if not training:
            return (z @ U + C)[:, :, 0]
        mask = (torch.rand(m, n, 96, device=device) > drop).repeat_interleave(K, 0) / (
            1 - drop
        )
        z = z * mask
        p = (z @ U + C)[:, :, 0]
        # 64 shared, 32 affect-only latent units plus 32 auxiliary-only units.
        private = enc(X, R, J) * mask[:, :, 64:]
        h = torch.cat((z[:, :, :64], z[:, :, 64:] * (1 - split) + private * split), 2)
        return p, torch.cat(((h @ U + C)[:, :, 1:], h @ D + E), 2)

    best = torch.full_like(joint, -1)
    mince = best + 1e6
    epoch = best.clone()
    saved = [w.detach().clone() for w in params[:8]]
    curve = []
    for ep in range(1, 71):
        opt.zero_grad(set_to_none=True)
        p, q = forward(True)
        ce = F.binary_cross_entropy_with_logits(p, y, reduction="none")
        rank = (F.softplus(-(p[:, :, None] - p[:, None, :]) * signs) * pair).sum(2)
        main = ((ce + rank_w * rank) * tr).sum()
        err = F.smooth_l1_loss(q, targets, reduction="none")
        aux = err[:, :, :3].mean(2) * (1 - wide) + err.mean(2) * wide
        soft = F.binary_cross_entropy_with_logits(p, teacher, reduction="none")
        extra_loss = ((aux + kd_w * kd * soft) * tr * joint[:, None]).sum()
        ga = torch.autograd.grad(main, params[:8], retain_graph=True)
        gb = torch.autograd.grad(extra_loss, params)
        # Asymmetric PCGrad on the shared EEG encoder only, with norm control.
        dot, na, nb = [
            sum((a * b).sum((1, 2)) for a, b in zip(left[:6], right[:6]))
            for left, right in [(ga, gb), (ga, ga), (gb, gb)]
        ]
        proj = dot.clamp(max=0) / (na + 1e-12) * dyn
        weight = 1 - dyn + dyn * (ratio * (na / (nb + 1e-12)).sqrt()).clamp(0.1, 2.0)
        weight = weight * (1 - 0.85 * kd[:, 0] * (ep - 1) / 69)
        for i, w in enumerate(params):
            if i < 6:
                w.grad = ga[i] + weight[:, None, None] * (
                    gb[i] - proj[:, None, None] * ga[i]
                )
            else:
                w.grad = gb[i] + ga[i] if i < 8 else gb[i]
        opt.step()
        with torch.no_grad():
            pred = forward(False)
            score = ((((pred >= 0) == y).float() * va).sum(1) * 1e6).round() / 1e6
            loss = (
                F.binary_cross_entropy_with_logits(pred, y, reduction="none") * va
            ).sum(1)
            update = (
                ((score > best) | ((score == best) & (loss < mince)))
                if refit is None
                else gpu(refit) == ep
            )
            for w, v in zip(params, saved):
                v.copy_(torch.where(update[:, None, None], w, v))
            best = torch.where(update, score, best)
            mince = torch.where(update, loss, mince)
            epoch = torch.where(update, float(ep), epoch)
            curve.append(torch.stack([score, loss]))
    with torch.no_grad():
        for w, v in zip(params, saved):
            w.copy_(v)
        pred = forward(False)
        assert (epoch > 0).all() and pred.isfinite().all()
    ck = dict(zip("W B S T G H U C".split(), [w.cpu() for w in saved]))
    ck.update(
        norm=torch.tensor(norm, dtype=torch.float32),
        arms=arms,
        folds=list(s),
        name=name,
    )
    if refit is not None:
        return ck
    torch.save(ck, name + ".pt")
    np.savez_compressed(
        name + ".npz",
        logit=pred.cpu().numpy().reshape(nf, 2, K, n),
        epoch=epoch.cpu().numpy().reshape(nf, 2, K),
        acc=best.cpu().numpy().reshape(nf, 2, K),
        ce=mince.cpu().numpy().reshape(nf, 2, K),
        curve=torch.stack(curve).cpu().numpy(),
    )
    print(
        name,
        round(time.time() - start, 2),
        "s peak MB",
        (torch.cuda.max_memory_allocated() // 2**20 if device == "cuda" else 0),
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run paired LOSO training. Default: the fixed exploratory configuration."
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Run all settings and initializations for fold-wise validation",
    )
    args = parser.parse_args()
    for seed in seeds if args.grid else [DEFAULT_SEED]:
        for setting in grid_settings if args.grid else [DEFAULT_SETTING]:
            train(seed, setting)
            if not args.grid:
                z = np.load(f"r{setting}_{seed}.npz")["logit"]
                for j, target in enumerate(["Valence", "Arousal"]):
                    for a, arm_name in enumerate(methods[:2]):
                        pred = z[:, j, a::3].mean(1) >= 0
                        acc = np.average(
                            pred == (rating[:, j] >= 5),
                            weights=data["test"][:36],
                            axis=1,
                        )
                        print(target, arm_name, round(acc.mean() * 100, 2))
