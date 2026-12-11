<div align="center">

# Depth As Time in One-Step Generative Models

[Arnold Caleb Asiimwe](https://www.cs.princeton.edu/~aa0008/) · [William Yang](https://yang-william.github.io/) · [Sanghyuk Chun](https://sanghyukchun.github.io/home/) · [Esin Tureci](https://sites.google.com/view/esintureci/home) · [Olga Russakovsky](https://www.cs.princeton.edu/~olgarus/)

Princeton University

[![arXiv](https://img.shields.io/badge/arXiv-2610.03626-b31b1b.svg)](https://arxiv.org/abs/2610.03626)

</div>

**TL;DR:** One-step generative models compress the multi-step trajectory of diffusion into a single forward pass. We find that the denoising computation does not disappear. It reappears across network depth, and decoding intermediate layers with the model's own output head recovers a denoising-like trajectory. We call this **depth as time**. Its form depends on the transport task the model is trained to solve, and models that exhibit it can be compressed into a single time-conditioned block (e.g., a MeanFlow SiT-L/2 compressed 16.6× in parameters).

<p align="center">
  <img src="assets/depth_as_time_grid_gif.gif" width="70%">
</p>
<p align="center"><em>FLUX.1-schnell, one forward pass: decoding each layer with the model's own output head, from the input noise to the final image.</em></p>

### Code

**Reproduce with a coding agent.** Clone the repository, open it in Claude Code, Codex, Cursor or a similar agent, and ask:

> Reproduce the results in the README tables.

The agent follows [`AGENTS.md`](AGENTS.md): it downloads the checkpoints, runs the evaluations and reports a table of its numbers next to the paper's. Without an agent, one command does the same: `bash scripts/reproduce.sh students` (other targets: `quick`, `fast`, `strips`, `all`); the table is written to `outputs/reproduce.md`.

Everything here is PyTorch and runs on ImageNet 256×256 MeanFlow SiT models (latent space, `sd-vae-ft-ema` decoder). There are three things you can do:

1. **See depth as time**: decode every block of a MeanFlow teacher with its own output head.
2. **Use a compressed model**: generate with a student that has 1 or 2 shared blocks, in one network call.
3. **Retrain the compression**: distill a teacher into a shared-block student, then FD-loss post-train it.

```
dat/
  sit.py            MeanFlow SiT (the teachers), from zhuyu-cs/MeanFlow
  student.py        the compressed student: shared block(s) + a depth clock
  common.py         loading models and the VAE, one-step / few-step MeanFlow sampling
  fid.py, fd_loss.py
scripts/
  depth_strips.py   1. layer-by-layer readout strips (teacher or student)
  rho_curve.py      1. the depth schedule rho(i)
  sample.py         2. generate images
  speed.py          2. time per image, teacher vs students
  eval_fid.py       2. FID-50k
  distill.py        3. stage 1: distill teacher -> student (no data needed)
  fd_posttrain.py   3. stage 2: FD-loss post-training
  download.sh       fetch the students and statistics into checkpoints/
  reproduce.sh      one command per README result, with a comparison table
AGENTS.md           instructions for coding agents asked to reproduce the results
```

#### Setup

```bash
pip install -r requirements.txt
```

Put the checkpoints in `checkpoints/`:

```
checkpoints/
  teachers/  sit_b_2_meanflow_ema.pt  sit_l_2_meanflow_ema.pt    # MeanFlow SiT-B/2, SiT-L/2 (EMA)
  students/  l2_nub1_fd.pt  l2_nub2_fd.pt  b2_nub2_fd.pt  l2_nub1_distill.pt
  fid_stats/ adm_in256_stats.npz                                 # ADM ImageNet-256 reference (FID)
  fd_stats/  train_siglip.npz  train_inception.npz  train_mae.npz  # real-image statistics (FD-loss)
```

- **Teachers**: the public MeanFlow SiT weights from [zhuyu-cs/MeanFlow](https://github.com/zhuyu-cs/MeanFlow) ([Google Drive](https://drive.google.com/drive/folders/1oWt6tdm5WIeVaZnBuUVheKIG3cNDffl9?usp=drive_link)).
- **Students and statistics**: `bash scripts/download.sh` fetches them from the [v1.0 release](https://github.com/princetonvisualai/depth-as-time/releases/tag/v1.0) (~1.3 GB; `bash scripts/download.sh l2_nub1_fd` for one student plus the statistics).

#### 1. See depth as time

A one-step MeanFlow model is asked to go from noise (t = 1) to an image (r = 0) in a single call. Read each block's hidden state `h_i` with the model's own head, `u_i = head(h_i)`, and form the endpoint `x_r = x_t - (t - r) u_i`. Decoded block by block, the forward pass looks like a denoising trajectory.

```bash
# one step, noise -> image, across the 12 blocks of SiT-B/2 (x0 readout)
python scripts/depth_strips.py --teacher checkpoints/teachers/sit_b_2_meanflow_ema.pt --arch B/2 \
    --steps 1 --cls 388 --conv x0 --out outputs/strip_1step.png

# three steps: each intermediate call first denoises, then renoises toward its endpoint r
python scripts/depth_strips.py --teacher checkpoints/teachers/sit_b_2_meanflow_ema.pt --arch B/2 \
    --steps 3 --cls 17 --conv xr --out outputs/strip_3step_xr.png
```

Rows are sampler steps; columns are the input followed by blocks 1 to L. `--conv x0` shows the clean-image estimate `x_t - t u_i` instead.

The depth schedule rho(i) summarises this over many samples: the latent distance from block i's one-step readout to the model's output, divided by the largest such distance over the blocks. It goes from about 1 at the first block to 0 at the last:

```bash
python scripts/rho_curve.py --teacher checkpoints/teachers/sit_b_2_meanflow_ema.pt --arch B/2 \
    --n 1000 --out outputs/rho_b2.png
```

#### 2. Use a compressed model

The students keep the teacher's input layer and output head but replace its L distinct blocks with 1 or 2 shared blocks, applied L times. A small depth clock tells the shared block how deep it is.

| Checkpoint | Teacher | Shared blocks | Parameters | FID-50k (1 step) | Guidance |
|---|---|---|---|---|---|
| [`l2_nub1_fd.pt`](https://github.com/princetonvisualai/depth-as-time/releases/download/v1.0/l2_nub1_fd.pt) | SiT-L/2 (459.4M, FID 4.01) | 1 | 26.3M | 4.87 | 1.4 |
| [`l2_nub2_fd.pt`](https://github.com/princetonvisualai/depth-as-time/releases/download/v1.0/l2_nub2_fd.pt) | SiT-L/2 | 2 | 45.1M | 4.04 | 1.3 |
| [`b2_nub2_fd.pt`](https://github.com/princetonvisualai/depth-as-time/releases/download/v1.0/b2_nub2_fd.pt) | SiT-B/2 (131.3M, FID 6.17) | 2 | 25.8M | 5.84 | 1.2 |
| [`l2_nub1_distill.pt`](https://github.com/princetonvisualai/depth-as-time/releases/download/v1.0/l2_nub1_distill.pt) | SiT-L/2 | 1 | 26.3M | 11.75 | 1.5 |

The first three are distilled and then FD-loss post-trained; the last is distillation only (stage 1). Guidance above 1 costs a second forward pass.

```bash
python scripts/sample.py --student checkpoints/students/l2_nub1_fd.pt --cfg 1.4 --out outputs/samples.png

python scripts/eval_fid.py --student checkpoints/students/l2_nub1_fd.pt --cfg 1.4 \
    --ref checkpoints/fid_stats/adm_in256_stats.npz --out outputs/fid_l2_nub1_fd.json
```

`depth_strips.py --student ...` draws the same layer-by-layer strip for a student.

FID numbers in the table were computed on an NVIDIA L40; other GPUs can differ slightly in the last digits (e.g. `b2_nub2_fd` gives 5.856 on an RTX 3090). `eval_fid.py` fits in 24 GB.

**Faster students.** Sharing blocks shrinks the parameters but not the compute: a block applied 24 times costs as much as 24 different blocks. These students instead apply their 2 shared blocks fewer times (K′ < 24); each application covers a wider span of depth, and a second clock tells the block how wide. They need no guidance, so one image is one network call, as for the teacher.

| Checkpoint | Block applications | Parameters | FID-50k (no guidance) | Speedup, batch 1 | Speedup, batch 256 |
|---|---|---|---|---|---|
| SiT-L/2 teacher | 24 | 459.4M | 4.01 | 1× (13.8 ms) | 1× (2.47 ms) |
| [`l2_nub2_k12_fd_nocfg.pt`](https://github.com/princetonvisualai/depth-as-time/releases/download/v1.0/l2_nub2_k12_fd_nocfg.pt) | 12 | 46.5M | 5.10 | 1.65× | 1.98× |
| [`l2_nub2_k8_fd_nocfg.pt`](https://github.com/princetonvisualai/depth-as-time/releases/download/v1.0/l2_nub2_k8_fd_nocfg.pt) | 8 | 46.5M | 5.98 | 2.27× | 2.94× |
| [`l2_nub2_k6_fd_nocfg.pt`](https://github.com/princetonvisualai/depth-as-time/releases/download/v1.0/l2_nub2_k6_fd_nocfg.pt) | 6 | 46.5M | 6.83 | 2.82× | 3.87× |
| [`l2_nub2_k4_fd_nocfg.pt`](https://github.com/princetonvisualai/depth-as-time/releases/download/v1.0/l2_nub2_k4_fd_nocfg.pt) | 4 | 46.5M | 9.89 | 3.67× | 5.73× |

Wall-clock network time per image on one NVIDIA L40 (eager PyTorch; batch 1 in fp32, batch 256 in bf16; the VAE decode, identical for every model, is excluded). For comparison, the 24-application student `l2_nub2_fd` runs at 0.94× / 0.98×. Reproduce with:

```bash
python scripts/speed.py --teacher checkpoints/teachers/sit_l_2_meanflow_ema.pt --arch L/2 \
    --students checkpoints/students/l2_nub2_k{12,8,6,4}_fd_nocfg.pt
python scripts/eval_fid.py --student checkpoints/students/l2_nub2_k8_fd_nocfg.pt --cfg 1.0
```

#### 3. Retrain the compression

**Stage 1: distillation.** No dataset is needed. The student sees Gaussian noise and random labels, and each of its K block applications is matched to the corresponding teacher block (normalised hidden-state MSE) plus the final output. Only the shared blocks and the depth clock train. The paper's L/2 runs used an effective batch of 256 for 1.2M steps (learning rate 1e-4, cosine decay over the last 150k steps):

```bash
torchrun --nproc_per_node 4 scripts/distill.py --teacher checkpoints/teachers/sit_l_2_meanflow_ema.pt \
    --arch L/2 --n_unique 1 --batch_size 32 --accum 2 --out runs/distill_l2_nub1
```

**Stage 2: FD-loss post-training** ([Yang et al.](https://arxiv.org/abs/2604.28190)). The student generates with guidance, the images are embedded by SigLIP, Inception and MAE, and the Fréchet distance to real ImageNet statistics is minimised, 20k steps at learning rate 1e-6 on one GPU:

```bash
python scripts/fd_posttrain.py --student runs/distill_l2_nub1/latest.pt --cfg 1.5 \
    --batch_size 4 --accum 8 --out runs/fd_l2_nub1
```

Settings for the released students: L/2 used `--cfg 1.5 --batch_size 4 --accum 8`, B/2 used `--cfg 1.3 --batch_size 8 --accum 8`. Score the result with `eval_fid.py`, sweeping `--cfg` from 1.0 upward.

### Citation

If you find this work useful, please cite:

```bibtex
@misc{asiimwe2026depthtimeonestepgenerative,
      title={Depth as Time in One-Step Generative Models},
      author={Arnold Caleb Asiimwe and William Yang and Sanghyuk Chun and Esin Tureci and Olga Russakovsky},
      year={2026},
      eprint={2610.03626},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2610.03626},
}
```

### License

MIT (see `LICENSE`). `dat/sit.py` and `dat/fd_loss.py` are adapted from MIT-licensed code; see `THIRD_PARTY_LICENSES.md`.
