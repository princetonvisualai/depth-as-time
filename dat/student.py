"""The compressed student: depth as time, made explicit.

A MeanFlow SiT teacher applies L different blocks to its hidden state. The student keeps the
teacher's input layer and output head, but has only `n_unique` blocks (1 or 2), applied K = L
times in a cycle (A A A ... or A B A B ...). Because the blocks are shared, the model is told
how deep it is: block application i also receives an internal depth clock tau_i = i / (K - 1),
embedded and added to the conditioning, so the same weights can act differently at each depth.

    c       = e_t(t) + e_r(t - r) + e_y(y)                      (exactly as in the teacher)
    h_0     = patch_embed(z) + pos_embed
    h_{i+1} = block[i % n_unique](h_i, c + e_tau(tau_i))        i = 0 .. K-1
    u       = head(h_K, c + e_tau(tau_{K-1}))                   (MeanFlow average velocity)
    x_0     = z - (t - r) * u                                   (one step: t = 1, r = 0)

The blocks, head and embedders are the teacher's own classes (dat/sit.py), so weights copy over
one to one. e_tau's last layer starts at zero: at initialisation the student is "the teacher's
middle block repeated K times", and training only has to learn the depth-dependent part.

Fewer block applications (K' < L, the fast students): each application i covers the depth
interval [tau_i, tau_{i+1}] instead of one point, and a second clock embeds how much wider that
interval is than in the native K = L model (native_iters = L):

    c_i = c + e_tau(tau_i) + e_w((tau_{i+1} - tau_i) - 1 / (L - 1))      (tau_K := 1)
"""
import math
import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import PatchEmbed

from .sit import SiTBlock, FinalLayer, TimestepEmbedder, LabelEmbedder, get_2d_sincos_pos_embed


class DepthClock(TimestepEmbedder):
    """Embeds the internal depth time tau in [0, 1]. Same layers as the teacher's time embedder;
    tau is multiplied by 1000 before the sinusoid (the teacher's t and r are not)."""

    def forward(self, tau):
        return super().forward(tau * 1000.0)


class TiedStudent(nn.Module):
    def __init__(self, hidden_size=1024, num_heads=16, n_iters=24, n_unique=1, patch_size=2,
                 in_channels=4, input_size=32, num_classes=1000, native_iters=None):
        super().__init__()
        assert n_iters % n_unique == 0, "K must be a multiple of the number of unique blocks"
        self.config = dict(hidden_size=hidden_size, num_heads=num_heads, n_iters=n_iters,
                           n_unique=n_unique, patch_size=patch_size, in_channels=in_channels,
                           input_size=input_size, num_classes=num_classes, native_iters=native_iters)
        self.n_iters, self.n_unique, self.num_classes = n_iters, n_unique, num_classes
        self.in_channels, self.patch_size = in_channels, patch_size

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.x_embedder.num_patches, hidden_size))
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.r_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, dropout_prob=0.1)  # +1 row = null class
        self.tau_embedder = DepthClock(hidden_size)
        self.native_iters = native_iters        # set only for students with K' < L applications
        if native_iters:
            self.width_embedder = TimestepEmbedder(hidden_size)   # interval width, no x1000
        self.blocks = nn.ModuleList([SiTBlock(hidden_size, num_heads, qk_norm=False)
                                     for _ in range(n_unique)])
        self.final_layer = FinalLayer(hidden_size, patch_size, in_channels)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        pe = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pe).float()[None])
        for emb in (self.t_embedder, self.r_embedder, self.tau_embedder):
            nn.init.normal_(emb.mlp[0].weight, std=0.02); nn.init.normal_(emb.mlp[2].weight, std=0.02)
        nn.init.zeros_(self.tau_embedder.mlp[2].weight); nn.init.zeros_(self.tau_embedder.mlp[2].bias)
        if self.native_iters:
            nn.init.normal_(self.width_embedder.mlp[0].weight, std=0.02)
            nn.init.zeros_(self.width_embedder.mlp[2].weight); nn.init.zeros_(self.width_embedder.mlp[2].bias)

    # ------------------------------------------------------------------ teacher -> student
    @torch.no_grad()
    def init_from_teacher(self, teacher_sd):
        """Copy the teacher's input layer, embedders and head; seed unique block j from teacher
        block int((j + 0.5) / n_unique * L) (the middle block when n_unique = 1)."""
        L = 1 + max(int(k.split(".")[1]) for k in teacher_sd if k.startswith("blocks."))
        seeds = [min(L - 1, int((j + 0.5) / self.n_unique * L)) for j in range(self.n_unique)]
        own = self.state_dict()
        for k, v in teacher_sd.items():
            if not k.startswith("blocks.") and k in own:
                own[k].copy_(v)
        for j, b in enumerate(seeds):
            for k, v in teacher_sd.items():
                if k.startswith(f"blocks.{b}."):
                    own[f"blocks.{j}." + k[len(f"blocks.{b}."):]].copy_(v)
        self.load_state_dict(own)
        return seeds

    # ------------------------------------------------------------------ forward
    def taus(self, device):
        return torch.linspace(0.0, 1.0, self.n_iters, device=device) if self.n_iters > 1 \
            else torch.zeros(1, device=device)

    def head(self, h, c):
        """The model's own output head (W_out) applied to any hidden state."""
        x = self.final_layer(h, c)
        p, C = self.patch_size, self.in_channels
        n = int(x.shape[1] ** 0.5)
        x = x.reshape(x.shape[0], n, n, p, p, C).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(x.shape[0], C, n * p, n * p)

    def forward(self, z, y, t=None, r=None, return_hidden=False):
        """Average velocity u(z, r, t | y). One-step generation uses t = 1, r = 0 (the defaults).
        return_hidden=True also returns the K hidden states (used by distillation)."""
        B = z.shape[0]
        t = torch.ones(B, device=z.device) if t is None else t
        r = torch.zeros(B, device=z.device) if r is None else r
        c = self.t_embedder(t) + self.r_embedder(t - r) + self.y_embedder(y, False)
        h = self.x_embedder(z) + self.pos_embed
        hidden, taus = [], self.taus(z.device)
        clock = self.tau_embedder(taus)                       # (K, hidden): one embedding per depth
        if self.native_iters:
            widths = torch.cat([taus[1:], taus.new_ones(1)]) - taus - 1.0 / (self.native_iters - 1)
            clock = clock + self.width_embedder(widths)
        for i in range(len(taus)):
            c_i = c + clock[i]
            h = self.blocks[i % self.n_unique](h, c_i)
            hidden.append(h)
        u = self.head(h, c_i)
        return (u, hidden) if return_hidden else u

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())
