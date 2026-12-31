from train import *
from torch import nn


class Readout(nn.Module):
    """Stack of independent EEG-only heads. Each row has a stored EEG view index."""

    def __init__(self, records):
        super().__init__()
        for key in ["W", "S", "G", "U", "B", "T", "H", "C"]:
            value = torch.stack([w[key][index] for w, index, f, v in records])
            if key in ["U", "C"]:
                value = value[:, :, :1].clone()
            self.register_buffer(key, value)
        self.register_buffer("ids", torch.tensor([v for w, index, f, v in records]))
        norm = torch.stack([w["norm"][f, :, v] for w, index, f, v in records])
        self.register_buffer("mu", norm[:, 0:1])
        self.register_buffer("sd", norm[:, 1:2])

    def forward(self, eeg: torch.Tensor):
        x = torch.nan_to_num((eeg[self.ids] - self.mu) / self.sd).clamp(-5, 5)
        a = F.gelu(F.layer_norm(x[:, :, :25] @ self.W + self.B, [96]))
        b = F.gelu(F.layer_norm(x[:, :, 25:] @ self.S + self.T, [96]))
        g = (torch.cat([a, b], 2) @ self.G + self.H).sigmoid()
        return ((g * a + (1 - g) * b + 0.15 * a * b) @ self.U + self.C).squeeze(-1)


def check():
    x = torch.tensor(np.stack([views(eeg, r) for r in regions]), dtype=torch.float32)
    for seed in seeds:
        for h in range(4):
            stem = f"r{h}_{seed}"
            ck = torch.load(stem + ".pt", map_location="cpu", weights_only=True)
            y = np.load(stem + ".npz")["logit"]
            for f in range(36):
                rec = [(ck, f * 18 + i, f, i % 9 // 3) for i in range(18)]
                mask = data["test"][f]
                z = Readout(rec)(x[:, mask]).numpy()
                expected = y[f].reshape(18, len(t))[:, mask]
                np.testing.assert_allclose(z, expected, atol=1e-5)
                assert ((z >= 0) == (expected >= 0)).all()
    print("Checked all 12960 held-out heads", flush=True)


def export():
    pick = pd.read_csv("choices.csv")
    chosen = (
        pick[pick.policy == "primary"]
        .groupby("target")
        .setting.agg(lambda z: z.mode().min())
        .to_dict()
    )
    x = torch.tensor(np.stack([views(eeg, r) for r in regions]), dtype=torch.float32)
    out = []
    cache = {}
    for j, k in enumerate("VA"):
        h = int(chosen[k])
        for seed in seeds:
            epochs = (
                np.rint(np.median(np.load(f"r{h}_{seed}.npz")["epoch"], axis=0))
                .astype(int)
                .ravel()
            )
            if (h, seed) not in cache:
                cache[h, seed] = train(seed, h, epochs)
            for i in range(K):
                out.append(
                    [k, h, seed, regions[i // 3], methods[i % 3], epochs[j * K + i]]
                )
        for a, arm in enumerate(methods):
            rec = [
                (cache[h, ss], j * K + v * 3 + a, 0, v)
                for ss in seeds
                for v in range(3)
            ]
            model = Readout(rec).eval()
            filename = f"{k}_{arm}.pt"
            torch.jit.script(model).save(filename)
            torch.testing.assert_close(torch.jit.load(filename)(x), model(x))
    pd.DataFrame(
        out, columns=["target", "setting", "seed", "region", "method", "epoch"]
    ).to_csv("deploy.csv", index=False)
    print(chosen)


def fixed():
    """Refit on all drivers using the median validation epoch for each head."""
    epochs = (
        np.rint(np.median(np.load(f"r{DEFAULT_SETTING}_{DEFAULT_SEED}.npz")["epoch"], axis=0)).astype(int).ravel()
    )
    ck = train(DEFAULT_SEED, DEFAULT_SETTING, epochs)
    for j, target in enumerate("VA"):
        for a, arm in enumerate(methods[:2]):
            rec = [(ck, j * K + v * 3 + a, 0, v) for v in range(3)]
            torch.jit.script(Readout(rec).eval()).save(f"{target}_{arm}.pt")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", action="store_true")
    if parser.parse_args().grid:
        check()
        export()
    else:
        fixed()
