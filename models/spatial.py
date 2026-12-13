"""Fixed-node forecasting with recent and calendar-aligned traffic."""

import torch
from torch import nn
from torch.nn import functional as F


def recent_correlation_bias(history, neighbors):
    # Equal weight for each business. A constant recent series contributes zero.
    with torch.autocast(device_type=history.device.type, enabled=False):
        recent = history.float().permute(0, 3, 1, 2)
        normalized = F.normalize(
            recent - recent.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6
        )
        correlation = (normalized @ normalized.transpose(-2, -1)).abs().mean(dim=1)
        diagonal = torch.eye(history.shape[1], device=history.device, dtype=torch.bool)
        correlation = correlation.masked_fill(diagonal, 0.0)
        scores, indices = correlation.topk(neighbors, dim=-1)
        bias = torch.zeros_like(correlation).scatter_(-1, indices, scores * 2.0)
    return bias[:, None]


class SpatialBlock(nn.Module):
    def __init__(self, width, heads, context_dim=0):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2 * width, width),
        )
        self.dropout = nn.Dropout(0.1)
        self.context_qk = (
            nn.Linear(context_dim, 2 * width, bias=False) if context_dim else None
        )
        if self.context_qk is not None:
            nn.init.normal_(self.context_qk.weight, std=0.02)

    def forward(self, value, context, attention_bias=None):
        batch, nodes, width = value.shape
        query, key, content = (
            self.qkv(self.attention_norm(value))
            .reshape(batch, nodes, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        if self.context_qk is not None:
            query_prior, key_prior = (
                self.context_qk(context)
                .reshape(nodes, 2, self.heads, width // self.heads)
                .permute(1, 2, 0, 3)
            )
            query = query + query_prior.to(query.dtype)
            key = key + key_prior.to(key.dtype)
        if attention_bias is not None:
            attention_bias = attention_bias.to(query.dtype)
        attended = F.scaled_dot_product_attention(
            query, key, content, attn_mask=attention_bias
        )
        value = value + self.dropout(
            self.projection(attended.transpose(1, 2).reshape(batch, nodes, width))
        )
        return value + self.dropout(self.feedforward(value))


class PeriodicForecast(nn.Module):
    def __init__(
        self,
        node_scale,
        history,
        horizon,
        context,
        *,
        seasonal=True,
        adaptive=False,
        semantic_attention=False,
        width=96,
        layers=2,
        seasonal_windows=2,
        correlation_neighbors=0,
    ):
        super().__init__()
        nodes, channels = node_scale.shape
        self.history = history
        self.horizon = horizon
        self.channels = channels
        self.seasonal = seasonal
        self.adaptive = adaptive
        self.seasonal_windows = seasonal_windows
        self.correlation_neighbors = min(correlation_neighbors, nodes - 1)
        self.register_buffer("node_scale", node_scale.clamp_min(0.005))
        self.register_buffer("context", context)
        self.context_projection = None
        if context.shape[-1] and not (adaptive or semantic_attention):
            self.context_projection = nn.Linear(context.shape[-1], width, bias=False)
        self.node = nn.Parameter(torch.randn(nodes, width) * 0.03)
        self.time = nn.Embedding(144, width)
        self.day = nn.Embedding(7, width)
        inputs = (
            history + 2 + seasonal_windows * (1 + history + horizon)
        ) * channels + seasonal_windows
        self.encoder = nn.Sequential(
            nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, width)
        )
        context_dim = context.shape[-1] if semantic_attention else 0
        self.spatial = nn.ModuleList(
            SpatialBlock(width, 4, context_dim) for _ in range(layers)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, horizon * channels * (1 + seasonal_windows)),
        )
        nn.init.normal_(self.head[-1].weight, std=0.005)
        nn.init.zeros_(self.head[-1].bias)
        if adaptive:
            self.season_weight = nn.Sequential(
                nn.Linear(5 + context.shape[-1], 32), nn.GELU(), nn.Linear(32, 1)
            )

    def season_reliability(self, local, lag_deviation, lag_summary):
        lag_history = lag_deviation[..., : self.history, :]
        mismatch = local[:, :, None] - lag_history
        features = torch.stack(
            (
                mismatch.abs().mean(dim=-2),
                mismatch[..., -4:, :].square().mean(dim=-2).add(1e-6).sqrt(),
                (local[:, :, None] * lag_history).mean(dim=-2),
                lag_history.abs().mean(dim=-2),
                lag_summary.abs(),
            ),
            dim=-1,
        )
        context = self.context[None, :, None, None].expand(*features.shape[:-1], -1)
        return self.season_weight(torch.cat([features, context], dim=-1)).sigmoid()

    def forward(self, x, seasonal, seasonal_mask):
        history = x[..., : self.channels].transpose(1, 2)
        level = history[:, :, -4:].mean(dim=2, keepdim=True)
        centered = history - level
        scale = (
            0.3 * self.node_scale[None]
            + 0.5 * centered.square().mean(dim=2).add(1e-6).sqrt()
        )
        local = (centered / scale[:, :, None]).clamp(-12, 12)
        seasonal = seasonal.permute(0, 3, 1, 2, 4)
        lag_history = seasonal[:, :, :, : self.history]
        lag_level = lag_history[:, :, :, -4:].mean(dim=3, keepdim=True)
        lag_deviation = ((seasonal - lag_level) / scale[:, :, None, None]).clamp(
            -12, 12
        )
        lag_summary = ((lag_level.squeeze(3) - level) / scale[:, :, None]).clamp(
            -12, 12
        )
        if not self.seasonal:
            seasonal_mask = torch.zeros_like(seasonal_mask)
        mask = seasonal_mask[:, None, :, None, None]
        if self.adaptive:
            reliability = self.season_reliability(local, lag_deviation, lag_summary)
            if self.training:
                retain = torch.rand_like(seasonal_mask, dtype=local.dtype) > 0.15
                mask = mask & retain[:, None, :, None, None]
            mask = mask * reliability.transpose(-1, -2)
        lag_deviation = lag_deviation * mask
        lag_summary = lag_summary * mask.squeeze(3)
        inputs = torch.cat(
            (
                local.flatten(2),
                level.squeeze(2).clamp(-25, 25),
                scale.log(),
                lag_summary.flatten(2),
                lag_deviation.flatten(2),
                seasonal_mask[:, None].expand(-1, x.shape[2], -1),
            ),
            dim=-1,
        )
        time = (144 * x[:, -1, :, self.channels]).long().clamp(0, 143)
        day = x[:, -1, :, self.channels + 1].long().clamp(0, 6)
        value = self.encoder(inputs) + 0.2 * (
            self.node + self.time(time) + self.day(day)
        )
        if self.context_projection is not None:
            value = value + self.context_projection(self.context)
        attention_bias = (
            recent_correlation_bias(history, self.correlation_neighbors)
            if self.correlation_neighbors
            else None
        )
        for block in self.spatial:
            value = block(value, self.context, attention_bias)
        head = self.head(value).reshape(
            *value.shape[:2], self.horizon, self.channels, self.seasonal_windows + 1
        )
        continuation = lag_deviation[:, :, :, self.history :].permute(0, 1, 3, 4, 2)
        residual = head[..., 0] + (0.5 * head[..., 1:].tanh() * continuation).sum(
            dim=-1
        )
        return (level + scale[:, :, None] * residual).transpose(1, 2)
