# Instructions for coding agents

This file is for AI coding agents (Claude Code, Codex, Cursor, and others) asked to reproduce results from
"Depth As Time in One-Step Generative Models". If you are a person, `README.md` has the same information for you.

## What the user most likely wants

| Request | Command | Time on one NVIDIA L40 | Needs |
|---|---|---|---|
| "check that it works" | `bash scripts/reproduce.sh quick` | ~5 min | GPU, internet |
| "reproduce the compressed students" / the first README table | `bash scripts/reproduce.sh students` | ~1.5 h (4 x FID-50k) | GPU |
| "reproduce the faster students" / the speed table | `bash scripts/reproduce.sh fast` | ~1.5 h | GPU, SiT-L/2 teacher |
| "show depth as time" / the layer-by-layer strips | `bash scripts/reproduce.sh strips` | ~10 min | GPU, SiT-B/2 teacher |
| "reproduce everything" | `bash scripts/reproduce.sh all` | ~3.5 h | all of the above |

Each target writes `outputs/reproduce.md`, a table of the numbers obtained next to the paper's. Show that table
(and any images written to `outputs/`) to the user when you finish.

If the user's request is unclear, run `quick` first and ask before starting the longer targets.

## Steps

1. **Environment.** Python 3.10 and a CUDA GPU with at least 24 GB of memory.
   `pip install -r requirements.txt`. Use the user's existing environment if it already has these packages.
2. **Checkpoints.** The students and the FID statistics are downloaded automatically from the GitHub release
   by `scripts/download.sh`, which `reproduce.sh` calls; about 1.3 GB in total.
   The MeanFlow teachers are **not** re-hosted. Only `fast` and `strips` need them. They come from the Google Drive
   folder linked in the README (from zhuyu-cs/MeanFlow). Try `pip install gdown` and
   `gdown --folder <that link> -O checkpoints/teachers_download`, then copy the SiT-B/2 and SiT-L/2 EMA checkpoints to
   `checkpoints/teachers/sit_b_2_meanflow_ema.pt` and `checkpoints/teachers/sit_l_2_meanflow_ema.pt`.
   If the download fails or the file names are ambiguous, stop and ask the user to download them.
3. **Run** the target. FID-50k runs print progress every 5,000 images. A finished run is never repeated: a result
   is cached in `outputs/fid50k_<name>.json`. Delete that file to rerun it.
4. **Report** `outputs/reproduce.md`.

## Rules

- **Do not change the evaluation protocol** to make a run faster or fit in memory: 50,000 samples, seed 0, noise and
  labels drawn in batches of 100 (`--batch 100`), the ADM reference statistics, and the guidance scale listed for each
  checkpoint. A number computed any other way is not comparable with the paper. If memory is short, lower only
  `--decode_batch`, which does not change the result.
- **Expected agreement:** within a few hundredths of the paper's FID. Different GPUs change the last digits
  (`b2_nub2_fd`: 5.839 on an L40, 5.856 on an RTX 3090). A difference larger than about 0.1 means something is wrong:
  check the guidance scale, the checkpoint name and the reference statistics before reporting it.
- **Speed numbers** (`fast`) depend on the GPU. Compare the speedups (teacher time / student time), not the
  milliseconds.
- **Retraining** (`scripts/distill.py`, `scripts/fd_posttrain.py`) takes days on several GPUs (1.2M distillation
  steps for the paper's L/2 students). Do not start it unless the user explicitly asks; if they do, give them the
  compute estimate first. The README section "3. Retrain the compression" has the commands and settings.
- On a shared cluster, submit through the user's scheduler (for example Slurm) instead of running on a login node,
  and ask the user for the account and partition to use.
