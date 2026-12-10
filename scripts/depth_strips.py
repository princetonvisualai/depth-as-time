"""Depth as time: decode every block of ONE forward pass with the model's own output head.

For a MeanFlow model called on the interval (t -> r), block i's hidden state h_i is read out as
    u_i  = head(h_i)                      (the head W_out, as if the remaining blocks were skipped)
    x_r  = x_t - (t - r) * u_i            (--conv xr: the endpoint the model was asked for)
    x_0  = x_t - t * u_i                  (--conv x0: the clean-image estimate)
and VAE-decoded. Rows are sampler steps (each step is one network call), columns are the input
state followed by blocks 1..L. With --steps 1 the strip goes from noise to the image (denoise);
with --steps 3 each intermediate call first cleans the image up and then adds noise back toward
its noisy endpoint r (denoise, then renoise).

Works for a teacher (--teacher ckpt --arch B/2) or a compressed student (--student ckpt).

    python scripts/depth_strips.py --teacher checkpoints/teachers/sit_b_2_meanflow_ema.pt --arch B/2 \
        --steps 3 --cls 17 --conv xr --out outputs/strip_b2_3step_xr.png
"""
import argparse, os, sys
import torch
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dat
from dat.sit import SiT


@torch.no_grad()
def block_readouts(model, x, y, t, r):
    """Readout u_i of every block for one call on (t -> r). Returns a list of L tensors like x."""
    B = x.shape[0]
    t, r = t * torch.ones(B, device=x.device), r * torch.ones(B, device=x.device)
    h = model.x_embedder(x) + model.pos_embed
    c = model.t_embedder(t) + model.r_embedder(t - r) + model.y_embedder(y, False)
    us = []
    if isinstance(model, SiT):
        for blk in model.blocks:
            h = blk(h, c)
            us.append(model.unpatchify(model.final_layer(h, c)))
    else:  # student: shared blocks + depth clock
        for i, tau in enumerate(model.taus(x.device)):
            c_i = c + model.tau_embedder(tau.expand(B))
            h = model.blocks[i % model.n_unique](h, c_i)
            us.append(model.head(h, c_i))
    return us


@torch.no_grad()
def depth_trajectory(model, z, y, steps, conv="xr"):
    """rows[s] = [state entering step s] + [block readouts of step s]; also returns the final latent.
    The sampler itself uses the LAST block's readout (the model output): x <- x - (t - r) * u_L."""
    grid = torch.linspace(1.0, 0.0, steps + 1).tolist()
    rows, x = [], z
    for s in range(steps):
        t, r = grid[s], grid[s + 1]
        us = block_readouts(model, x, y, t, r)
        k = (t - r) if conv == "xr" else t
        rows.append([x] + [x - k * u for u in us])
        x = x - (t - r) * us[-1]
    return rows, x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", help="MeanFlow SiT teacher checkpoint")
    p.add_argument("--arch", default="B/2", choices=list(dat.TEACHERS))
    p.add_argument("--student", help="compressed student checkpoint (instead of --teacher)")
    p.add_argument("--steps", type=int, default=1, help="sampler steps = network calls = rows")
    p.add_argument("--conv", default="xr", choices=["xr", "x0"])
    p.add_argument("--cls", type=int, default=17, help="ImageNet class (17 = jay)")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--sample", type=int, default=0, help="which of 4 noise draws to show (paper: 0)")
    p.add_argument("--out", default="outputs/depth_strip.png")
    a = p.parse_args()
    dev = "cuda"
    model = dat.load_student(a.student, dev) if a.student else dat.load_teacher(a.teacher, a.arch, dev)
    vae = dat.load_vae(dev)

    g = torch.Generator(device=dev).manual_seed(a.seed)
    z = torch.randn(4, 4, 32, 32, device=dev, generator=g)[a.sample:a.sample + 1]
    y = torch.full((1,), a.cls, device=dev, dtype=torch.long)
    rows, _ = depth_trajectory(model, z, y, a.steps, a.conv)

    tiles = torch.cat([dat.decode(vae, lat) for row in rows for lat in row])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save_image(tiles, a.out, nrow=len(rows[0]), padding=2, pad_value=0.0)
    print(f"wrote {a.out}: {len(rows)} row(s) = sampler steps; columns = input, then blocks 1..{len(rows[0]) - 1}")


if __name__ == "__main__":
    main()
