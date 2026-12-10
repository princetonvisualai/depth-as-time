"""Generate images with a compressed student (or a teacher) in one network call.

    python scripts/sample.py --student checkpoints/students/l2_nub1_fd.pt --cfg 1.4 \
        --classes 207 360 387 974 88 979 417 279 --per_class 4 --out outputs/samples.png
"""
import argparse, os, sys
import torch
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student"); p.add_argument("--teacher")
    p.add_argument("--arch", default="L/2", choices=list(dat.TEACHERS))
    p.add_argument("--classes", type=int, nargs="+", default=[207, 360, 387, 974, 88, 979, 417, 279])
    p.add_argument("--per_class", type=int, default=4)
    p.add_argument("--cfg", type=float, default=1.4, help="guidance scale (1.0 = none, one forward pass)")
    p.add_argument("--steps", type=int, default=1, help="network calls (1 = one-step)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/samples.png")
    a = p.parse_args()
    dev = "cuda"
    model = dat.load_student(a.student, dev) if a.student else dat.load_teacher(a.teacher, a.arch, dev)
    vae = dat.load_vae(dev)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    y = torch.tensor(a.classes, device=dev).repeat_interleave(a.per_class)
    z = torch.randn(len(y), 4, 32, 32, device=dev, generator=g)
    with torch.no_grad():
        img = dat.decode(vae, dat.generate(model, z, y, a.cfg, a.steps))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save_image(img, a.out, nrow=a.per_class, padding=2)
    n = sum(q.numel() for q in model.parameters())
    print(f"wrote {a.out}  ({n / 1e6:.1f}M parameters, cfg {a.cfg}, {a.steps} step(s))")


if __name__ == "__main__":
    main()
