#!/usr/bin/env bash
# One command per result in the README. Each target downloads what it needs, runs, and writes
# outputs/reproduce.md: a table of the numbers obtained next to the paper's.
#
#   bash scripts/reproduce.sh quick      # ~5 min: download one student, generate a sample sheet
#   bash scripts/reproduce.sh students   # README table "Use a compressed model": 4 x FID-50k (~20 min each on an L40)
#   bash scripts/reproduce.sh fast       # README table "Faster students": 4 x FID-50k + timing (needs the SiT-L/2 teacher)
#   bash scripts/reproduce.sh strips     # depth-as-time strips and rho curve (needs the SiT-B/2 teacher)
#   bash scripts/reproduce.sh all
#
# FID-50k can differ from the table in the last digits on other GPUs (e.g. 5.856 vs 5.839 on an RTX 3090).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
PY=${PYTHON:-python}

# name, guidance, FID-50k in the paper
STUDENTS="l2_nub1_fd:1.4:4.87 l2_nub2_fd:1.3:4.04 b2_nub2_fd:1.2:5.84 l2_nub1_distill:1.5:11.75"
FAST="l2_nub2_k12_fd_nocfg:1.0:5.10 l2_nub2_k8_fd_nocfg:1.0:5.98 l2_nub2_k6_fd_nocfg:1.0:6.83 l2_nub2_k4_fd_nocfg:1.0:9.89"

need_teacher() {  # need_teacher <file>
    if [ ! -f "checkpoints/teachers/$1" ]; then
        echo "Missing checkpoints/teachers/$1."
        echo "The MeanFlow teachers are not re-hosted here: download them from the Google Drive folder linked in the README"
        echo "(zhuyu-cs/MeanFlow) and save them as checkpoints/teachers/sit_b_2_meanflow_ema.pt and sit_l_2_meanflow_ema.pt."
        exit 1
    fi
}

fid_rows() {  # fid_rows "<name:cfg:paper> ..." -> one FID-50k run per student, results in outputs/fid50k_<name>.json
    for spec in $1; do
        IFS=: read -r name cfg paper <<< "$spec"
        bash scripts/download.sh "$name"
        out="outputs/fid50k_${name}.json"
        if [ -f "$out" ]; then echo "have $out"; continue; fi
        $PY scripts/eval_fid.py --student "checkpoints/students/$name.pt" --cfg "$cfg" \
            --ref checkpoints/fid_stats/adm_in256_stats.npz --out "$out"
    done
}

report() {  # rewrite outputs/reproduce.md from whatever results exist
    $PY - "$STUDENTS" "$FAST" <<'EOF'
import json, os, sys
rows = ["| Checkpoint | Guidance | FID-50k (paper) | FID-50k (here) | Difference |", "|---|---|---|---|---|"]
for spec in (sys.argv[1] + " " + sys.argv[2]).split():
    name, cfg, paper = spec.split(":")
    f = f"outputs/fid50k_{name}.json"
    if os.path.exists(f):
        got = json.load(open(f))["fid"][str(float(cfg))]
        rows.append(f"| {name} | {cfg} | {paper} | {got:.2f} | {got - float(paper):+.2f} |")
    else:
        rows.append(f"| {name} | {cfg} | {paper} | not run | |")
out = ["# Reproduction results", "", *rows, ""]
if os.path.exists("outputs/speed.json"):
    out += ["Timing: outputs/speed.json (speedups relative to the teacher; the README lists 1.65x/2.27x/2.82x/3.67x at batch 1",
            "and 1.98x/2.94x/3.87x/5.73x at batch 256 on an NVIDIA L40; other GPUs give other absolute times).", ""]
for f in ["outputs/samples.png", "outputs/strip_1step.png", "outputs/strip_3step_xr.png", "outputs/rho_b2.png"]:
    if os.path.exists(f): out.append(f"- {f}")
open("outputs/reproduce.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
EOF
}

target=${1:-quick}
case "$target" in
  quick)
    bash scripts/download.sh l2_nub1_fd
    $PY scripts/sample.py --student checkpoints/students/l2_nub1_fd.pt --cfg 1.4 --out outputs/samples.png
    echo "wrote outputs/samples.png" ;;
  students) fid_rows "$STUDENTS" ;;
  fast)
    need_teacher sit_l_2_meanflow_ema.pt
    fid_rows "$FAST"
    $PY scripts/speed.py --teacher checkpoints/teachers/sit_l_2_meanflow_ema.pt --arch L/2 \
        --students $(for s in $FAST; do echo "checkpoints/students/${s%%:*}.pt"; done) --out outputs/speed.json ;;
  strips)
    need_teacher sit_b_2_meanflow_ema.pt
    T=checkpoints/teachers/sit_b_2_meanflow_ema.pt
    $PY scripts/depth_strips.py --teacher $T --arch B/2 --steps 1 --cls 388 --conv x0 --out outputs/strip_1step.png
    $PY scripts/depth_strips.py --teacher $T --arch B/2 --steps 3 --cls 17 --conv xr --out outputs/strip_3step_xr.png
    $PY scripts/rho_curve.py --teacher $T --arch B/2 --n 1000 --out outputs/rho_b2.png ;;
  all)
    bash "$0" quick; bash "$0" students; bash "$0" strips; bash "$0" fast ;;
  *) echo "usage: bash scripts/reproduce.sh quick|students|fast|strips|all"; exit 1 ;;
esac
[ "$target" = all ] || report
