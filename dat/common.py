"""Loading models, the VAE, one-step generation with CFG, and the weight EMA."""
import copy
import torch

from .sit import SiT
from .student import TiedStudent

# The released MeanFlow SiT teachers were trained and evaluated with this latent scale
# (zhuyu-cs/MeanFlow evaluate.py); every number in the paper uses it.
LATENT_SCALE = 0.18125
NULL_CLASS = 1000          # the extra label row used for classifier-free guidance
VAE_ID = "stabilityai/sd-vae-ft-ema"

TEACHERS = {               # name -> (depth, hidden, heads, patch)
    "B/4": (12, 768, 12, 4),
    "B/2": (12, 768, 12, 2),
    "L/2": (24, 1024, 16, 2),
}


def load_teacher(path, arch, device="cuda"):
    """A frozen MeanFlow SiT teacher from one of the released EMA checkpoints."""
    depth, hidden, heads, patch = TEACHERS[arch]
    model = SiT(input_size=32, patch_size=patch, in_channels=4, hidden_size=hidden,
                decoder_hidden_size=hidden, depth=depth, num_heads=heads, num_classes=1000,
                class_dropout_prob=0.1, use_cfg=True, qk_norm=False)
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("ema", sd.get("model", sd))
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval().requires_grad_(False)


def load_student(path, device="cuda"):
    """A compressed student saved by this repo ({'config': ..., 'ema': state_dict})."""
    ck = torch.load(path, map_location="cpu")
    model = TiedStudent(**ck["config"])
    model.load_state_dict(ck["ema"], strict=True)
    return model.to(device).eval()


def save_student(path, model, extra=None):
    torch.save({"config": model.config, "ema": model.state_dict(), **(extra or {})}, path)


def load_vae(device="cuda"):
    from diffusers.models import AutoencoderKL
    return AutoencoderKL.from_pretrained(VAE_ID).to(device).eval().requires_grad_(False)


def decode(vae, latents, chunk=None):
    """Latents -> images in [0, 1]. `chunk` decodes that many at a time to save GPU memory
    (the VAE decoder needs ~0.2 GB per 256x256 image)."""
    if chunk and latents.shape[0] > chunk:
        return torch.cat([decode(vae, l) for l in latents.split(chunk)])
    return ((vae.decode(latents / LATENT_SCALE).sample + 1) / 2).clamp(0, 1)


def velocity(model, z, y, t, r, cfg=1.0):
    """MeanFlow average velocity with classifier-free guidance. Works for teacher and student
    (the teacher's forward is (x, r, t, y), the student's is (z, y, t, r))."""
    call = (lambda yy: model(z, r, t, yy)) if isinstance(model, SiT) else (lambda yy: model(z, yy, t, r))
    if cfg == 1.0:
        return call(y)
    uc, un = call(y), call(torch.full_like(y, NULL_CLASS))
    return un + cfg * (uc - un)


def generate(model, z, y, cfg=1.0, steps=1):
    """MeanFlow sampling from noise z (t = 1) to a clean latent (t = 0) in `steps` network calls:
    z_r = z_t - (t - r) * u(z_t, r, t). steps=1 is one-step generation."""
    grid = torch.linspace(1.0, 0.0, steps + 1, device=z.device)
    one = torch.ones(z.shape[0], device=z.device)
    for i in range(steps):
        t, r = grid[i], grid[i + 1]
        z = z - (t - r) * velocity(model, z, y, t * one, r * one, cfg)
    return z


class EMA:
    """Exponential moving average of the weights, updated every `period` steps (as in py-meanflow)."""

    def __init__(self, model, decay=0.9999, period=16):
        self.decay, self.period = decay, period
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step):
        if step % self.period:
            return
        d = self.decay ** self.period
        for p, q in zip(model.parameters(), self.shadow.parameters()):
            q.copy_((q.double() + (1 - d) * (p.double() - q.double())).float())
        for b, c in zip(model.buffers(), self.shadow.buffers()):
            c.copy_(b)
