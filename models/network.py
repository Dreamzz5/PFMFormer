"""PFMFormer with adaptive period matching and channel-specific graph attention."""

import torch
import torch.nn.functional as F
from torch import nn

from models.pfmformer import DecompositionPrior
from models.spatial import SpatialBlock

LAGS = (144, 288, 432, 1008)


def aligned(timeline, origins):
    # A full history/future pair must have ended by the query origin.
    start = origins[:, None] - 12 - origins.new_tensor(LAGS)
    valid = (start >= 0) & (start + 24 <= origins[:, None])
    index = start[..., None] + torch.arange(24, device=start.device)
    return timeline[index.clamp_min(0)] * valid[..., None, None, None], valid


@torch.no_grad()
def graph(history, k=20):
    h = history.permute(0, 3, 1, 2).float()
    z = F.normalize(h - h.mean(-1, keepdim=True), dim=-1, eps=1e-6)
    sim = (z @ z.transpose(-2, -1)).abs()
    sim = torch.cat([sim, sim.mean(1, keepdim=True)], 1)
    diag = torch.eye(h.size(2), device=h.device, dtype=torch.bool)
    score, index = sim.masked_fill(diag, -1).topk(min(k, h.size(2) - 1), -1)
    return torch.zeros_like(sim).scatter_(-1, index, 2.5 * score)


class PeriodPFM(nn.Module):
    def __init__(self, node_scale, zero, variant="shift", width=96):
        super().__init__()
        C = node_scale.shape[-1]
        self.channels = C
        self.path = "shift"
        self.alpha = 1.0
        self.record = False
        self.variant = variant
        assert variant in ("ema", "shift", "balanced")
        self.register_buffer("scale", node_scale.clamp_min(0.005))
        self.register_buffer("zero", zero)
        self.node = nn.Parameter(torch.randn(len(node_scale), width) * 0.03)
        self.slot = nn.Embedding(144, width)
        self.day = nn.Embedding(7, width)
        self.lag = nn.Parameter(torch.randn(4, width) * 0.03)

        def mlp(i, o):
            return nn.Sequential(nn.Linear(i, width), nn.GELU(), nn.Linear(width, o))

        self.current = mlp(14 * C, width)
        self.period = mlp(26 * C, width)
        self.score = mlp(width, C)
        self.selfscore = nn.Linear(width, C)
        self.mix = nn.Linear(width, width, bias=False)
        self.spatial = SpatialBlock(width, 4)
        self.neighbors = SpatialBlock(width, 4)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 24 * C))
        self.prior = DecompositionPrior(C, 12, 4, 32, 2)
        self.gate = mlp(width + 28 * C, 24 * C)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -2.5)
        nn.init.normal_(self.output[-1].weight, std=0.005)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x, season, valid, mem, available):
        # x: B,12,N,5. Each lag contains 12 past and 12 continuation slots.
        C = self.channels
        h = x[..., :C].transpose(1, 2)
        level = h[:, :, -4:].mean(2, keepdim=True)
        scale = (
            0.3 * self.scale[None, :, None]
            + 0.5 * ((h - level).square().mean(2, keepdim=True) + 1e-6).sqrt()
        )
        norm = lambda y: ((y - level) / scale).clamp(-12, 12)
        local = norm(h)
        slot = (x[:, -1, :, C] * 144).round().long().clamp(0, 143)
        day = x[:, -1, :, C + 1].long().clamp(0, 6)
        cur = self.current(
            torch.cat(
                [
                    local.flatten(2),
                    level.squeeze(2).clamp(-25, 25),
                    scale.squeeze(2).log(),
                ],
                -1,
            )
        )
        cur = cur + 0.2 * (self.node + self.slot(slot) + self.day(day))
        s = season.permute(0, 3, 1, 2, 4)
        sl = s[:, :, :, 8:12].mean(3, keepdim=True)
        floor = 0.25 * self.scale[None, :, None, None]
        ratio = (
            ((level[:, :, None] - self.zero).clamp_min(0) + floor)
            / ((sl - self.zero).clamp_min(0) + floor)
        ).clamp(0.5, 2.0)
        pattern = ((s - sl) * ratio.sqrt() / scale[:, :, None]).clamp(-12, 12)
        gap = ((sl.squeeze(3) - level) / scale).clamp(-12, 12)
        mismatch = (pattern[:, :, :, :12] - local[:, :, None]).abs().mean(3)
        token = (
            self.period(torch.cat([pattern.flatten(3), gap, mismatch], -1)) + self.lag
        )
        if self.variant == "two_lags":
            valid = valid.clone()
            valid[:, 1:3] = False
        logits = self.score(token + cur[:, :, None]).masked_fill(
            ~valid[:, None, :, None], -torch.inf
        )
        weights = torch.cat([self.selfscore(cur).unsqueeze(2), logits], 2).softmax(2)[
            :, :, 1:
        ]
        context = (token * weights.mean(-1, keepdim=True)).sum(2)
        v = self.spatial(cur + self.mix(context), None)
        bias = None if self.variant in ("ema", "shift", "balanced") else graph(h)
        v = self.neighbors(v, None, bias)
        residual, gain = self.output(v).chunk(2, -1)
        seasonal = (pattern[:, :, :, 12:] * weights.unsqueeze(3)).sum(2)
        pred = (
            residual.unflatten(-1, (12, C))
            + gain.unflatten(-1, (12, C)).sigmoid() * seasonal
        )
        # Keep PFM's short/decomposition prior and gated pattern-future retrieval.
        if self.path == "base":
            return torch.maximum(level + scale * pred, self.zero).transpose(1, 2)
        prior = (
            pred
            if self.path == "mem"
            else norm(self.prior(h, season[:, [0, 3]], valid[:, [0, 3]].float()))
        )
        memory = norm(mem) if mem is not None else torch.zeros_like(pred)
        stats = torch.cat(
            [
                local.mean(2),
                local.std(2, correction=0),
                local[:, :, -1] - local[:, :, 0],
                local.diff(dim=2).abs().mean(2),
            ],
            -1,
        )
        gd, gm = (
            self.gate(torch.cat([v, pred.flatten(2), memory.flatten(2), stats], -1))
            .sigmoid()
            .chunk(2, -1)
        )
        base = pred + gd.unflatten(-1, (12, C)) * (prior - pred)
        if self.record:
            self.base = torch.maximum(level + scale * base, self.zero).transpose(1, 2)
        y = (
            base
            if self.path == "dec"
            else base
            + self.alpha
            * gm.unflatten(-1, (12, C))
            * available.unsqueeze(2)
            * (memory - base)
        )
        return torch.maximum(level + scale * y, self.zero).transpose(1, 2)
