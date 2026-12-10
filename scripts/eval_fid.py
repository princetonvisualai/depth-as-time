"""FID-50k of a student (or teacher) against the ADM ImageNet-256 reference statistics.

Samples: 50,000 one-step images, random classes, noise and labels drawn batch by batch from one
generator seeded with --seed (the protocol behind the paper's numbers). Several --cfg values are
scored in one run; the paper reports each model at its best guidance scale.

    python scripts/eval_fid.py --student checkpoints/students/l2_nub1_fd.pt --cfg 1.3 1.4 1.5 \
        --ref checkpoints/fid_stats/adm_in256_stats.npz --out outputs/fid_l2_nub1_fd.json
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dat
from dat import fid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student"); p.add_argument("--teacher")
    p.add_argument("--arch", default="L/2", choices=list(dat.TEACHERS))
    p.add_argument("--ref", default="checkpoints/fid_stats/adm_in256_stats.npz")
    p.add_argument("--cfg", type=float, nargs="+", default=[1.0])
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--n", type=int, default=50000)
    p.add_argument("--batch", type=int, default=100, help="samples per draw of noise and labels (part of the protocol)")
    p.add_argument("--decode_batch", type=int, default=25, help="VAE-decode this many at a time (memory only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    a = p.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    model = dat.load_student(a.student, dev) if a.student else dat.load_teacher(a.teacher, a.arch, dev)
    vae, inception = dat.load_vae(dev), fid.build_inception(dev)

    results = {}
    for cfg in a.cfg:
        g = torch.Generator(device=dev).manual_seed(a.seed)
        feats, t0 = [], time.time()
        with torch.no_grad():
            for i in range(0, a.n, a.batch):
                b = min(a.batch, a.n - i)
                z = torch.randn(b, 4, 32, 32, device=dev, generator=g)
                y = torch.randint(0, 1000, (b,), device=dev, generator=g)
                img = dat.decode(vae, dat.generate(model, z, y, cfg, a.steps), a.decode_batch)
                feats.append(fid.features(inception, img).cpu().numpy())
                if (i // a.batch) % 50 == 0:
                    print(f"  cfg {cfg}: {i + b}/{a.n}  {(i + b) / (time.time() - t0):.0f} img/s", flush=True)
        results[cfg] = fid.fid_of_features(np.concatenate(feats), a.ref)
        print(f"cfg {cfg}: FID-{a.n // 1000}k = {results[cfg]:.3f}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"model": a.student or a.teacher, "n": a.n, "steps": a.steps, "seed": a.seed,
                   "fid": {str(k): v for k, v in results.items()}}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
