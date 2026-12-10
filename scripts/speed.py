"""Inference speed of a teacher and students: network time per image for one-step generation without
guidance (one network call). The VAE decode is the same for every model and is left out.

    python scripts/speed.py --teacher checkpoints/teachers/sit_l_2_meanflow_ema.pt --arch L/2 \
        --students checkpoints/students/l2_nub2_k{12,8,6,4}_fd_nocfg.pt --out outputs/speed.json
"""
import argparse, json, os, statistics, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dat


def ms_per_image(model, batch, bf16, reps=30, warmup=10):
    z = torch.randn(batch, 4, 32, 32, device="cuda")
    y = torch.randint(0, 1000, (batch,), device="cuda")
    one, zero = torch.ones(batch, device="cuda"), torch.zeros(batch, device="cuda")
    call = lambda: dat.velocity(model, z, y, one, zero)
    times = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        for i in range(warmup + reps):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); call(); e.record(); torch.cuda.synchronize()
            if i >= warmup:
                times.append(s.elapsed_time(e))
    return statistics.median(times) / batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", required=True); p.add_argument("--arch", default="L/2", choices=list(dat.TEACHERS))
    p.add_argument("--students", nargs="+", required=True)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 256])
    p.add_argument("--out", default="outputs/speed.json")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    models = [(f"teacher {a.arch}", a.teacher, None)] + [(os.path.basename(s)[:-3], None, s) for s in a.students]
    rows, base = [], {}
    for name, tpath, spath in models:
        m = dat.load_teacher(tpath, a.arch) if tpath else dat.load_student(spath)
        K = len(m.blocks) if tpath else m.config["n_iters"]
        row = {"model": name, "block_applications": K, "params_M": sum(q.numel() for q in m.parameters()) / 1e6}
        for prec in ["fp32", "bf16"]:
            for b in a.batches:
                t = ms_per_image(m, b, prec == "bf16")
                key = f"{prec}_b{b}"
                base.setdefault(key, t)
                row[key] = {"ms_per_image": t, "speedup": base[key] / t}
        rows.append(row)
        print(name, f"K={K}", "  ".join(f"{k}: {v['ms_per_image']:.2f} ms ({v['speedup']:.2f}x)"
                                         for k, v in row.items() if isinstance(v, dict)), flush=True)
        del m; torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "rows": rows}, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
