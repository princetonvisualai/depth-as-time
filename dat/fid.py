"""FID with the pytorch-fid InceptionV3 (2048-d pool features), as used for every number in the paper.
The ImageNet-256 reference statistics are the ADM ones (VIRTUAL_imagenet256_labeled), see the README."""
import numpy as np
from scipy import linalg
from pytorch_fid.inception import InceptionV3


def build_inception(device="cuda"):
    return InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval().requires_grad_(False)


def features(inception, images01):
    """images in [0, 1], any size (resized to 299 inside) -> (N, 2048)."""
    return inception(images01)[0].squeeze(-1).squeeze(-1)


def load_ref(path):
    d = np.load(path)
    if "mu" in d.files:
        return d["mu"], d["sigma"]
    return d["ref_mu"], d["ref_sigma"]


def frechet_distance(mu1, sig1, mu2, sig2, eps=1e-6):
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sig1 @ sig2, disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(sig1.shape[0]) * eps
        covmean = linalg.sqrtm((sig1 + off) @ (sig2 + off))
    covmean = covmean.real
    return float(diff @ diff + np.trace(sig1) + np.trace(sig2) - 2 * np.trace(covmean))


def fid_of_features(feats, ref_path):
    mu, sig = feats.mean(0), np.cov(feats, rowvar=False)
    return frechet_distance(mu, sig, *load_ref(ref_path))
