"""Stage 1 of compression: distill a MeanFlow SiT teacher (L blocks) into a weight-tied student.

No data is needed: inputs are Gaussian noise z and random class labels (10% of batches use the
null label, so the student also learns the unconditional output needed for guidance). Both models
run the one-step call (t = 1, r = 0). The student's i-th block application is matched to the
teacher's i-th block, plus the final output:

    loss = mean_i ||h_i^S - h_i^T||^2 / mean(h_i^T ^2)   +   lam * ||u^S - u^T||^2

Only the shared blocks and the depth clock train; the input layer, embedders and output head are
copied from the teacher and frozen.

Single GPU:   python scripts/distill.py --teacher checkpoints/teachers/sit_l_2_meanflow_ema.pt --arch L/2 \
                  --n_unique 1 --batch_size 32 --accum 8 --out runs/distill_l2_nub1
Multi-GPU:    torchrun --nproc_per_node 4 scripts/distill.py ... --batch_size 32 --accum 2
              (effective batch = batch_size x GPUs x accum; the paper used 256)
"""
import argparse, json, math, os, sys, time
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", required=True)
    p.add_argument("--arch", default="L/2", choices=list(dat.TEACHERS))
    p.add_argument("--n_unique", type=int, default=1, help="number of distinct blocks (1 = fully tied)")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=1_200_000)
    p.add_argument("--batch_size", type=int, default=32, help="per GPU, per micro-step")
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--anneal_from", type=int, default=1_050_000, help="cosine decay to 0 from here")
    p.add_argument("--lam", type=float, default=1.0, help="weight of the output-matching term")
    p.add_argument("--uncond_frac", type=float, default=0.1)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ckpt_every", type=int, default=10000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    world, rank, local = (int(os.environ.get(k, d)) for k, d in (("WORLD_SIZE", 1), ("RANK", 0), ("LOCAL_RANK", 0)))
    if world > 1:
        dist.init_process_group("nccl"); torch.cuda.set_device(local)
    dev, main_rank = f"cuda:{local}", rank == 0
    torch.backends.cuda.matmul.allow_tf32 = True

    # teacher, with a hook that records every block's output
    teacher = dat.load_teacher(a.teacher, a.arch, dev)
    t_hidden = []
    for blk in teacher.blocks:
        blk.register_forward_hook(lambda m, i, o: t_hidden.append(o))
    depth, hidden, heads, patch = dat.TEACHERS[a.arch]

    student = dat.TiedStudent(hidden_size=hidden, num_heads=heads, n_iters=depth,
                              n_unique=a.n_unique, patch_size=patch).to(dev)
    seeds = student.init_from_teacher(teacher.state_dict())
    for n, q in student.named_parameters():
        q.requires_grad_(n.startswith(("blocks.", "tau_embedder.")))
    params = [q for q in student.parameters() if q.requires_grad]
    if main_rank:
        print(f"student: {a.n_unique} unique block(s) x K={depth}, seeded from teacher block(s) {seeds}; "
              f"{student.num_parameters() / 1e6:.1f}M parameters, {sum(q.numel() for q in params) / 1e6:.1f}M trained",
              flush=True)
    if world > 1:
        for q in student.parameters():
            dist.broadcast(q.data, src=0)
    ema = dat.EMA(student, a.ema_decay)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)

    start, ck_path = 0, os.path.join(a.out, "latest.pt")
    if os.path.exists(ck_path):                                   # resume
        ck = torch.load(ck_path, map_location=dev)
        student.load_state_dict(ck["model"]); ema.shadow.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); start = ck["step"]
        if main_rank: print(f"resumed at step {start}", flush=True)
    elif main_rank:
        os.makedirs(a.out, exist_ok=True)
        json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * s / a.warmup
        if s >= a.anneal_from:
            return 0.5 * a.lr * (1 + math.cos(math.pi * min(1.0, (s - a.anneal_from) / max(1, a.steps - a.anneal_from))))
        return a.lr

    torch.manual_seed(a.seed + 1000 + rank)
    B, t0, run = a.batch_size, time.time(), [0.0, 0.0]
    for step in range(start, a.steps):
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            z = torch.randn(B, 4, 32, 32, device=dev)
            if torch.rand(()) < a.uncond_frac:
                y = torch.full((B,), dat.NULL_CLASS, device=dev)
            else:
                y = torch.randint(0, 1000, (B,), device=dev)
            one, zero = torch.ones(B, device=dev), torch.zeros(B, device=dev)
            with torch.no_grad():
                t_hidden.clear()
                u_t = teacher(z, zero, one, y)
                h_t = list(t_hidden)
            u_s, h_s = student(z, y, one, zero, return_hidden=True)
            loss_h = sum((s - t).pow(2).mean() / (t.pow(2).mean() + 1e-8) for s, t in zip(h_s, h_t)) / depth
            loss_u = (u_s - u_t).pow(2).mean()
            ((loss_h + a.lam * loss_u) / a.accum).backward()
            run[0] += float(loss_h) / a.accum; run[1] += float(loss_u) / a.accum
        if world > 1:
            for q in params:
                dist.all_reduce(q.grad); q.grad /= world
        gn = torch.nn.utils.clip_grad_norm_(params, a.grad_clip)
        if not torch.isfinite(gn):                              # skip a poisoned update
            continue
        opt.step(); ema.update(student, step + 1)

        if main_rank and (step + 1) % a.log_every == 0:
            ips = a.log_every * B * a.accum * world / (time.time() - t0); t0 = time.time()
            print(f"step {step + 1}/{a.steps}  hidden {run[0] / a.log_every:.4f}  output {run[1] / a.log_every:.5f}"
                  f"  lr {lr_at(step):.2e}  {ips:.0f} img/s", flush=True)
            run = [0.0, 0.0]
        if main_rank and ((step + 1) % a.ckpt_every == 0 or step + 1 == a.steps):
            torch.save({"config": student.config, "ema": ema.shadow.state_dict(), "model": student.state_dict(),
                        "opt": opt.state_dict(), "step": step + 1, "args": vars(a)}, ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)
    if main_rank:
        print(f"done. EMA student in {ck_path} (load with dat.load_student)", flush=True)


if __name__ == "__main__":
    main()
