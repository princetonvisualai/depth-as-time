"""Stage 2 of compression: FD-loss post-training of a distilled student (Yang et al., arXiv 2604.28190).

Distillation can only copy the teacher. This stage instead pulls the student's one-step samples
toward real ImageNet statistics: generate with guidance, VAE-decode, embed with three frozen
networks (SigLIP, Inception, MAE), and minimise the Frechet distance between the generated feature
distribution and the real one, each term normalised to unit scale:

    loss = sum_k FD_k / sg(FD_k)

The generated mean/covariance are running averages over recent batches (beta = 0.999). Real-image
statistics come precomputed (checkpoints/fd_stats/train_{siglip,inception,mae}.npz). All student
parameters train, at a small learning rate, for 20k steps.

Because the FD depends on the whole batch, gradients are accumulated in two passes so only one
micro-batch is ever held in memory: pass 1 embeds every micro-batch without a graph, the loss is
back-propagated to the features only, and pass 2 regenerates each micro-batch (same noise) and
pushes its share of that gradient through the generator.

    python scripts/fd_posttrain.py --student runs/distill_l2_nub1/latest.pt --cfg 1.5 \
        --batch_size 4 --accum 8 --out runs/fd_l2_nub1
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dat
from dat import fid
from dat.fd_loss import precompute_sigma_ref_sqrt, frechet_distance_loss

SPACES = {"siglip": "vit_base_patch16_siglip_224.v2_webli", "mae": "vit_base_patch16_224.mae", "inception": None}


class Features(torch.nn.Module):
    """Frozen feature network, images in [0, 1] -> features, differentiable w.r.t. the images."""

    def __init__(self, key, dev):
        super().__init__()
        self.key = key
        if key == "inception":
            self.net = fid.build_inception(dev)
        else:
            import timm
            self.net = timm.create_model(SPACES[key], pretrained=True, num_classes=0, img_size=224).to(dev).eval()
            cfg = self.net.pretrained_cfg
            self.register_buffer("mean", torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1))
        self.net.requires_grad_(False)

    def forward(self, img01):
        if self.key == "inception":
            return fid.features(self.net, img01)
        x = F.interpolate(img01, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        return self.net((x - self.mean) / self.std)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student", required=True, help="distilled student (output of distill.py)")
    p.add_argument("--out", required=True)
    p.add_argument("--stats_dir", default="checkpoints/fd_stats")
    p.add_argument("--spaces", nargs="+", default=["siglip", "inception", "mae"])
    p.add_argument("--cfg", type=float, default=1.5, help="guidance used to generate during training")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch_size", type=int, default=4, help="micro-batch")
    p.add_argument("--accum", type=int, default=8, help="micro-batches per FD estimate")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--beta", type=float, default=0.999, help="running average of generated feature moments")
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ckpt_every", type=int, default=5000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)

    model = dat.load_student(a.student, dev).train().requires_grad_(True)
    ema = dat.EMA(model, a.ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    vae = dat.load_vae(dev)
    feats, refs, moments = {}, {}, {}
    for k in a.spaces:
        feats[k] = Features(k, dev)
        d = np.load(os.path.join(a.stats_dir, f"train_{k}.npz"))
        mu, sg = (torch.tensor(d[x], device=dev, dtype=torch.float64) for x in ("mu", "sigma"))
        refs[k] = (mu, sg, precompute_sigma_ref_sqrt(sg))
        moments[k] = None

    start, ck_path = 0, os.path.join(a.out, "latest.pt")
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=dev)
        model.load_state_dict(ck["model"]); ema.shadow.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        moments = {k: (v[0].to(dev), v[1].to(dev)) for k, v in ck["moments"].items()}
        start = ck["step"]; print(f"resumed at step {start}", flush=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, a.steps - a.warmup))))

    def generate(z, y, grad):
        with torch.set_grad_enabled(grad):
            return dat.decode(vae, dat.generate(model, z, y, a.cfg))

    run, t0 = {k: 0.0 for k in a.spaces}, time.time()
    for step in range(start, a.steps):
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)

        # pass 1: features of every micro-batch, no graph
        seeds, f_all = [], {k: [] for k in a.spaces}
        with torch.no_grad():
            for _ in range(a.accum):
                z = torch.randn(a.batch_size, 4, 32, 32, device=dev)
                y = torch.randint(0, 1000, (a.batch_size,), device=dev)
                img = generate(z, y, grad=False)
                seeds.append((z, y))
                for k in a.spaces:
                    f_all[k].append(feats[k](img))
        leaf = {k: torch.cat(f_all[k]).detach().requires_grad_(True) for k in a.spaces}

        loss = 0.0
        for k in a.spaces:
            f = leaf[k].double()
            mu_b, m2_b = f.mean(0), f.T @ f / f.shape[0]
            if moments[k] is None:
                mu, m2 = mu_b, m2_b
            else:
                mu = a.beta * moments[k][0] + (1 - a.beta) * mu_b
                m2 = a.beta * moments[k][1] + (1 - a.beta) * m2_b
            sigma = m2 - mu[:, None] * mu[None, :]
            fd = frechet_distance_loss(refs[k][0], refs[k][1], mu, sigma, refs[k][2])
            loss = loss + fd / (fd.detach() + 1e-8)
            run[k] += float(fd)
            moments[k] = (mu.detach(), m2.detach())
        if not torch.isfinite(loss):
            continue
        loss.backward()                                    # gradient w.r.t. the features only

        # pass 2: regenerate each micro-batch with a graph and push its slice of the gradient through
        bs = a.batch_size
        for m, (z, y) in enumerate(seeds):
            img = generate(z, y, grad=True)
            for j, k in enumerate(a.spaces):
                feats[k](img).backward(leaf[k].grad[m * bs:(m + 1) * bs], retain_graph=j < len(a.spaces) - 1)
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step(); ema.update(model, step + 1)

        if (step + 1) % a.log_every == 0:
            ips = a.log_every * a.batch_size * a.accum / (time.time() - t0); t0 = time.time()
            print(f"step {step + 1}/{a.steps}  " + "  ".join(f"FD_{k} {run[k] / a.log_every:.3f}" for k in a.spaces)
                  + f"  lr {lr_at(step):.2e}  {ips:.0f} img/s", flush=True)
            run = {k: 0.0 for k in a.spaces}
        if (step + 1) % a.ckpt_every == 0 or step + 1 == a.steps:
            torch.save({"config": model.config, "ema": ema.shadow.state_dict(), "model": model.state_dict(),
                        "opt": opt.state_dict(), "step": step + 1, "args": vars(a),
                        "moments": {k: (v[0].cpu(), v[1].cpu()) for k, v in moments.items()}}, ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)
    print(f"done. EMA student in {ck_path}; score it with scripts/eval_fid.py", flush=True)


if __name__ == "__main__":
    main()
