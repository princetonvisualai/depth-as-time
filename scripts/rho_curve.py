"""The depth schedule rho(i) of a one-step model: how much denoising is left after block i.

One-step generation (t = 1 -> r = 0). Read every block out with the model's own head,
x_0^i = z - u_i (see depth_strips.py), and compare it with the model's output x_0^L:

    rho(i) = d(x_0^i, x_0^L) / max_j d(x_0^j, x_0^L),     d = latent L2,  i = 1..L

computed per sample and averaged. rho(L) = 0. A curve that falls steadily with depth means the
blocks act like successive denoising steps.

    python scripts/rho_curve.py --teacher checkpoints/teachers/sit_b_2_meanflow_ema.pt --arch B/2 \
        --n 1000 --out outputs/rho_b2.png
"""
import argparse, json, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dat
from depth_strips import block_readouts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher"); p.add_argument("--arch", default="B/2", choices=list(dat.TEACHERS))
    p.add_argument("--student")
    p.add_argument("--n", type=int, default=1000, help="number of samples (random classes)")
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/rho.png")
    a = p.parse_args()
    dev = "cuda"
    model = dat.load_student(a.student, dev) if a.student else dat.load_teacher(a.teacher, a.arch, dev)
    g = torch.Generator(device=dev).manual_seed(a.seed)

    rho = []
    for i in range(0, a.n, a.batch):
        b = min(a.batch, a.n - i)
        z = torch.randn(b, 4, 32, 32, device=dev, generator=g)
        y = torch.randint(0, 1000, (b,), device=dev, generator=g)
        x0 = torch.stack([z - u for u in block_readouts(model, z, y, 1.0, 0.0)], 1)   # (b, L, 4, 32, 32)
        d = (x0 - x0[:, -1:]).flatten(2).norm(dim=2)                                  # (b, L)
        rho.append((d / d.max(1, keepdim=True).values).cpu())
    rho = torch.cat(rho).numpy()
    L = rho.shape[1]; blocks = np.arange(1, L + 1)
    mean, sd = rho.mean(0), rho.std(0)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(blocks, mean, "o-", color="#8c1c24", label=f"one-step readouts, {len(rho)} samples")
    ax.fill_between(blocks, mean - sd, mean + sd, color="#8c1c24", alpha=0.15)
    ax.set_xticks(blocks); ax.set_xlabel("block i"); ax.set_ylabel("rho(i)")
    ax.set_title("Depth schedule"); ax.legend()
    fig.tight_layout(); fig.savefig(a.out, dpi=150)
    json.dump({"block": blocks.tolist(), "rho_mean": mean.tolist(), "rho_std": sd.tolist(), "n": int(len(rho))},
              open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print("rho(i): " + " ".join(f"{v:.2f}" for v in mean))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
