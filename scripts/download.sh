#!/usr/bin/env bash
# Download the compressed students and the statistics from the GitHub release into checkpoints/.
# The MeanFlow teachers are not re-hosted; get them from the link in the README.
#   bash scripts/download.sh            # everything (~1.3 GB)
#   bash scripts/download.sh l2_nub1_fd # one student plus the statistics
set -euo pipefail
URL=https://github.com/princetonvisualai/depth-as-time/releases/download/v1.0
cd "$(dirname "$0")/.."

get() {  # get <subdir> <file>
    mkdir -p "checkpoints/$1"
    [ -f "checkpoints/$1/$2" ] && { echo "have checkpoints/$1/$2"; return; }
    echo "downloading checkpoints/$1/$2"
    curl -fL --retry 3 -o "checkpoints/$1/$2.part" "$URL/$2" && mv "checkpoints/$1/$2.part" "checkpoints/$1/$2"
}

students=("${@:-l2_nub1_fd l2_nub2_fd b2_nub2_fd l2_nub1_distill l2_nub2_k12_fd_nocfg l2_nub2_k8_fd_nocfg l2_nub2_k6_fd_nocfg l2_nub2_k4_fd_nocfg}")
for s in ${students[@]}; do get students "$s.pt"; done
get fid_stats adm_in256_stats.npz
for k in siglip inception mae; do get fd_stats "train_$k.npz"; done
