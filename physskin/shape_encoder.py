"""Michelangelo ShapeVAE-256 encoder for the PhysSkin shape tokens.

Only the point-cloud encoder is needed. See THIRD_PARTY_NOTICES.md for
the source of the pretrained parameters.
"""

import torch
import torch.nn as nn

from .checkpoint import CHECKPOINT_DIR, load_checkpoint


WIDTH = 768
N_HEADS = 12
N_TOKENS = 257
FFN_MULT = 4
N_FREQS = 8
DEFAULT_ENCODER = CHECKPOINT_DIR / "shape_encoder.pt"


class Attention(nn.Module):
    def __init__(self, width, n_heads, cross=False):
        super().__init__()
        self.n_heads = n_heads
        self.cross = cross
        if cross:
            self.c_q = nn.Linear(width, width, bias=False)
            self.c_kv = nn.Linear(width, width * 2, bias=False)
        else:
            self.c_qkv = nn.Linear(width, width * 3, bias=False)
        self.c_proj = nn.Linear(width, width)

    def forward(self, x, context=None):
        b, t, c = x.shape
        h = self.n_heads
        d = c // h
        # The checkpoint packs key/value channels within each head.
        if self.cross:
            q = self.c_q(x).view(b, t, h, d)
            kv = self.c_kv(context).view(b, context.shape[1], h, 2 * d)
            k, v = kv.chunk(2, dim=-1)
        else:
            q, k, v = self.c_qkv(x).view(b, t, h, 3 * d).chunk(3, dim=-1)

        scale = d ** -0.25
        scores = torch.einsum("bthd,bshd->bhts", q * scale, k * scale)
        attn = scores.float().softmax(dim=-1).to(q.dtype)
        y = torch.einsum("bhts,bshd->bthd", attn, v).reshape(b, t, c)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.c_fc = nn.Linear(width, width * FFN_MULT)
        self.c_proj = nn.Linear(width * FFN_MULT, width)

    def forward(self, x):
        return self.c_proj(torch.nn.functional.gelu(self.c_fc(x)))


class CrossBlock(nn.Module):
    def __init__(self, width, n_heads):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.ln_2 = nn.LayerNorm(width)
        self.ln_3 = nn.LayerNorm(width)
        self.attn = Attention(width, n_heads, cross=True)
        self.mlp = MLP(width)

    def forward(self, x, context):
        x = x + self.attn(self.ln_1(x), self.ln_2(context))
        x = x + self.mlp(self.ln_3(x))
        return x


class SelfBlock(nn.Module):
    def __init__(self, width, n_heads):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.ln_2 = nn.LayerNorm(width)
        self.attn = Attention(width, n_heads, cross=False)
        self.mlp = MLP(width)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class ShapeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        in_dim = 3 + 3 * N_FREQS * 2 + 3
        self.input_proj = nn.Linear(in_dim, WIDTH)
        self.query = nn.Parameter(torch.randn(N_TOKENS, WIDTH) * 0.02)
        self.cross_attn = CrossBlock(WIDTH, N_HEADS)
        self.self_attn = nn.Module()
        self.self_attn.resblocks = nn.ModuleList([SelfBlock(WIDTH, N_HEADS) for _ in range(8)])
        self.ln_post = nn.LayerNorm(WIDTH)

    def _embed(self, points, normals):
        freqs = 2 ** torch.arange(N_FREQS, device=points.device, dtype=points.dtype)
        phase = (points[..., None] * freqs).flatten(-2)
        return torch.cat([points, phase.sin(), phase.cos(), normals], dim=-1)

    def forward(self, points, normals):
        """Map matching (B, N, 3) positions and normals to (B, 256, 768)."""
        if points.ndim != 3 or points.size(-1) != 3 or normals.shape != points.shape:
            raise ValueError("Expected matching (B, N, 3) positions and normals")
        context = self.input_proj(self._embed(points, normals))
        x = self.query.unsqueeze(0).expand(points.shape[0], -1, -1)
        x = self.cross_attn(x, context)
        for block in self.self_attn.resblocks:
            x = block(x)
        x = self.ln_post(x)
        # The first token is global. PhysSkin uses the remaining tokens
        # before the VAE bottleneck projection.
        return x[:, 1:]


def load_shape_encoder(path=DEFAULT_ENCODER, device="cuda"):
    checkpoint = load_checkpoint(path)
    state = checkpoint.get("state_dict", checkpoint)
    # Older encoder exports may also include the unused pre_kl projection.
    weights = {k.removeprefix("encoder."): v for k, v in state.items()
               if k.startswith("encoder.")}
    model = ShapeEncoder()
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()
