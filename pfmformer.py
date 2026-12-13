"""Decomposition prior and the PFMFormer memory implementation. The full forecasting network is in network.py."""

import torch
from torch import nn
from torch.nn import functional as F


def _gate(input_dim, hidden_dim, output_dim, bias):
    gate = nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim)
    )
    nn.init.zeros_(gate[-1].weight)
    nn.init.constant_(gate[-1].bias, bias)
    return gate


class DecompositionPrior(nn.Module):
    def __init__(self, channels, horizon, local_window=4, width=8, layers=4):
        super().__init__()
        self.channels, self.horizon, self.local_window = channels, horizon, local_window
        self.season_gate = nn.Sequential(
            nn.Linear(4 * channels + 2, width), nn.GELU(), nn.Linear(width, 2)
        )
        self.short = nn.Sequential(
            nn.Linear((2 * local_window - 1) * channels, width),
            nn.GELU(),
            nn.Linear(width, horizon * channels),
        )
        self.project = nn.Linear(3, width)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, 2 * width),
                    nn.GELU(),
                    nn.Linear(2 * width, width),
                )
                for _ in range(layers)
            ]
        )
        self.output = nn.Linear(width, 1)

    def forward(self, history, seasonal, mask):
        # Node-major layouts keep horizon and channel ordering consistent in gates.
        b, n, w, m = history.shape
        level = history.mean(dim=2)
        lag_history, lag_future = seasonal[:, :, :w], seasonal[:, :, w:]
        lag_level = lag_history.mean(dim=2)  # B, 2, N, M
        gate_input = torch.cat(
            [
                level,
                lag_level[:, 0],
                lag_level[:, 1],
                history[:, :, -1],
                mask[:, None].expand(-1, n, -1),
            ],
            dim=-1,
        )
        logits = self.season_gate(gate_input).masked_fill(~mask[:, None].bool(), -1e9)
        weights = logits.softmax(-1) * mask[:, None]
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        deviations = (lag_future - lag_level[:, :, None]).permute(0, 3, 1, 2, 4)
        sea = (deviations * weights[..., None, None]).sum(dim=2)
        centered = history[:, :, -self.local_window :] - level[:, :, None]
        differences = history[:, :, -self.local_window :].diff(dim=2)
        short = self.short(torch.cat([centered.flatten(2), differences.flatten(2)], -1))
        short = short.reshape(b, n, self.horizon, m)
        lev = level[:, :, None].expand_as(short)
        u = self.project(torch.stack([lev, sea, short], dim=-1))
        for layer in self.layers:
            u = u + layer(u)
        return lev + self.output(u).squeeze(-1)


class PFMFormer(nn.Module):
    def __init__(
        self,
        num_nodes,
        in_steps=12,
        out_steps=12,
        input_dim=3,
        output_dim=3,
        hidden_dim=256,
        num_layers=3,
        num_heads=4,
        dropout=0.1,
        steps_per_day=144,
        embedding_dim=32,
        decomposition_width=8,
        decomposition_layers=4,
        local_window=4,
        decomposition_scale=1.0,
        memory_capacity=16384,
        memory_add_limit=4096,
        top_k=8,
        temperature=0.2,
        value_clip=3.0,
        query_chunk_size=256,
        train_residual_scale=0.5,
        eval_residual_scale=1.0,
        warmup_epochs=1,
        auxiliary_weight=0.0,
        causal_memory=False,
        track_memory_time=False,
        use_retrieval=True,
    ):
        super().__init__()
        if input_dim != output_dim or in_steps < local_window:
            raise ValueError(
                "PFMFormer requires equal input/output traffic channels and enough history"
            )
        if (
            hidden_dim % num_heads
            or min(memory_capacity, memory_add_limit, top_k, query_chunk_size) < 1
        ):
            raise ValueError("Invalid hidden width or memory dimensions")
        if temperature <= 0 or value_clip <= 0:
            raise ValueError("temperature and value_clip must be positive")
        self.num_nodes, self.in_steps, self.out_steps = num_nodes, in_steps, out_steps
        self.input_dim, self.output_dim, self.steps_per_day = (
            input_dim,
            output_dim,
            steps_per_day,
        )
        self.decomposition_scale = decomposition_scale
        self.memory_capacity, self.memory_add_limit = memory_capacity, memory_add_limit
        self.top_k, self.temperature, self.value_clip = top_k, temperature, value_clip
        self.query_chunk_size = query_chunk_size
        self.train_residual_scale, self.eval_residual_scale = (
            train_residual_scale,
            eval_residual_scale,
        )
        self.warmup_epochs, self.auxiliary_weight = warmup_epochs, auxiliary_weight
        self.causal_memory = causal_memory
        self.track_memory_time = track_memory_time or causal_memory
        self.use_retrieval = use_retrieval
        self.retrieval_audit = dict(
            queries=0,
            candidates=0,
            ineligible=0,
            selected=0,
            violations=0,
            no_neighbor=0,
        )
        self.last_retrieval_available = None
        self.series = nn.Conv1d(in_steps * input_dim, hidden_dim, kernel_size=1)
        self.tod = nn.Embedding(steps_per_day, embedding_dim)
        self.dow = nn.Embedding(7, embedding_dim)
        self.node = nn.Embedding(num_nodes, embedding_dim)
        self.fuse = nn.Linear(hidden_dim + 3 * embedding_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            hidden_dim,
            num_heads,
            dim_feedforward=4 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers, enable_nested_tensor=False
        )
        self.local_output = nn.Linear(hidden_dim, out_steps * output_dim)
        self.decomposition = DecompositionPrior(
            output_dim,
            out_steps,
            local_window,
            decomposition_width,
            decomposition_layers,
        )
        # Local/base, candidates, history statistics and availability evidence.
        dec_inputs = (2 * (in_steps + out_steps) + 2 * out_steps + 4) * output_dim + 2
        self.decomposition_gate = _gate(
            dec_inputs, hidden_dim, out_steps * output_dim, -1.0
        )
        ret_inputs = (in_steps + 2 * out_steps + 4) * output_dim
        self.retrieval_gate = _gate(
            ret_inputs, hidden_dim, out_steps * output_dim, -2.0
        )
        self.register_buffer("memory_keys", torch.zeros(memory_capacity, in_steps))
        self.register_buffer("memory_values", torch.zeros(memory_capacity, out_steps))
        self.register_buffer("memory_size", torch.zeros((), dtype=torch.long))
        self.register_buffer("memory_pointer", torch.zeros((), dtype=torch.long))
        self.register_buffer("epoch", torch.ones((), dtype=torch.long))
        if self.track_memory_time:
            self.register_buffer(
                "memory_end", torch.full((memory_capacity,), -1, dtype=torch.long)
            )
            self.register_buffer(
                "memory_case_id", torch.full((memory_capacity,), -1, dtype=torch.long)
            )
        self.base_prediction = None

    @staticmethod
    def history_statistics(history):
        mean = history.mean(dim=-1, keepdim=True)
        std = history.std(dim=-1, correction=0, keepdim=True).clamp_min(1e-3)
        slope = (history[..., -1:] - history[..., :1]) / max(history.shape[-1] - 1, 1)
        volatility = history.diff(dim=-1).abs().mean(dim=-1, keepdim=True)
        return mean, std, torch.cat([mean, std, slope, volatility], dim=-1)

    @torch.no_grad()
    def retrieve(self, history, forecast_origin=None):
        mean, std, _ = self.history_statistics(history)
        queries = F.normalize((history - mean) / std, dim=-1)
        size = int(self.memory_size.item())
        if self.causal_memory and forecast_origin is None:
            raise ValueError("Causal retrieval requires forecast_origin timestamps")
        self.last_retrieval_available = torch.zeros(
            len(history), dtype=torch.bool, device=history.device
        )
        if not size:
            return mean.expand(*history.shape[:-1], self.out_steps)
        candidates = []
        for start in range(0, len(queries), self.query_chunk_size):
            query = queries[start : start + self.query_chunk_size]
            similarities = query @ self.memory_keys[:size].T
            eligible = None
            if self.track_memory_time and forecast_origin is not None:
                origins = forecast_origin[start : start + len(query)]
                eligible = self.memory_end[:size][None] <= origins[:, None]
                if self.causal_memory:
                    similarities = similarities.masked_fill(~eligible, -torch.inf)
            scores, indices = similarities.topk(min(self.top_k, size))
            available = torch.isfinite(scores).any(-1)
            self.last_retrieval_available[start : start + len(query)] = available
            # All-masked rows must neither produce NaNs nor alter the base forecast.
            weights = (
                scores.masked_fill(~available[:, None], 0) / self.temperature
            ).softmax(dim=-1)
            weights = weights * torch.isfinite(scores)
            candidates.append(
                (self.memory_values[indices] * weights[..., None]).sum(dim=1)
            )
            if eligible is not None:
                audit = self.retrieval_audit
                selected = torch.isfinite(scores)
                audit["queries"] += len(query)
                audit["candidates"] += eligible.numel()
                audit["ineligible"] += int((~eligible).sum())
                audit["selected"] += int(selected.sum())
                audit["violations"] += int(
                    (~eligible.gather(1, indices) & selected).sum()
                )
                audit["no_neighbor"] += int((~available).sum())
        return torch.cat(candidates) * std + mean

    @torch.no_grad()
    def update_memory(self, x, targets, forecast_origin=None):
        if not self.training or not self.use_retrieval:
            return
        if self.track_memory_time and forecast_origin is None:
            raise ValueError("Timestamped memory writes require forecast_origin")
        histories = (
            x[..., : self.input_dim].permute(0, 2, 3, 1).reshape(-1, self.in_steps)
        )
        futures = targets.permute(0, 2, 3, 1).reshape(-1, self.out_steps)
        valid = torch.isfinite(histories).all(-1) & torch.isfinite(futures).all(-1)
        if self.track_memory_time:
            cases_per_sample = x.shape[2] * self.input_dim
            origins = forecast_origin.repeat_interleave(cases_per_sample)
            identifiers = origins * cases_per_sample + torch.arange(
                cases_per_sample, device=x.device
            ).repeat(x.shape[0])
            ends = (origins + self.out_steps)[valid]
            identifiers = identifiers[valid]
        histories, futures = histories[valid], futures[valid]
        count = min(len(histories), self.memory_add_limit, self.memory_capacity)
        if not count:
            return
        indices = torch.randperm(len(histories), device=x.device)[:count]
        histories, futures = histories[indices], futures[indices]
        mean, std, _ = self.history_statistics(histories)
        keys = F.normalize((histories - mean) / std, dim=-1)
        values = ((futures - mean) / std).clamp(-self.value_clip, self.value_clip)
        slots = (
            torch.arange(count, device=x.device) + self.memory_pointer
        ) % self.memory_capacity
        self.memory_keys[slots], self.memory_values[slots] = keys, values
        if self.track_memory_time:
            self.memory_end[slots] = ends[indices]
            self.memory_case_id[slots] = identifiers[indices]
        self.memory_pointer.copy_((self.memory_pointer + count) % self.memory_capacity)
        self.memory_size.copy_(
            (self.memory_size + count).clamp_max(self.memory_capacity)
        )

    def forward(self, x, seasonal=None, seasonal_mask=None, forecast_origin=None):
        b, w, n, _ = x.shape
        history = x[..., : self.input_dim].permute(0, 2, 1, 3)
        token = self.series(history.flatten(2).transpose(1, 2)).transpose(1, 2)
        tod = (
            (x[:, -1, :, self.input_dim] * self.steps_per_day)
            .long()
            .clamp(0, self.steps_per_day - 1)
        )
        dow = x[:, -1, :, self.input_dim + 1].long().clamp(0, 6)
        identity = self.node.weight[None].expand(b, -1, -1)
        token = self.fuse(
            torch.cat([token, self.tod(tod), self.dow(dow), identity], dim=-1)
        )
        local = self.local_output(self.encoder(token)).reshape(
            b, n, self.out_steps, self.output_dim
        )
        if seasonal is None:
            seasonal = x.new_zeros(b, 2, w + self.out_steps, n, self.output_dim)
            seasonal_mask = x.new_zeros(b, 2)
        mean, std, stats = self.history_statistics(history.transpose(2, 3))
        stats = stats.flatten(2)
        base = local
        if self.decomposition_scale:
            prior = self.decomposition(history, seasonal, seasonal_mask)
            evidence = torch.cat(
                [
                    seasonal[:, 0].permute(0, 2, 1, 3).flatten(2),
                    seasonal[:, 1].permute(0, 2, 1, 3).flatten(2),
                ],
                -1,
            )
            dec_input = torch.cat(
                [
                    evidence,
                    local.flatten(2),
                    prior.flatten(2),
                    stats,
                    seasonal_mask[:, None].expand(-1, n, -1),
                ],
                -1,
            )
            dec_gate = self.decomposition_gate(dec_input).sigmoid().reshape_as(local)
            base = local + self.decomposition_scale * dec_gate * (prior - local)
        self.base_prediction = base.permute(0, 2, 1, 3)
        if (
            not self.use_retrieval
            or int(self.memory_size.item()) == 0
            or int(self.epoch.item()) <= self.warmup_epochs
        ):
            return self.base_prediction
        histories = history.transpose(2, 3).reshape(-1, w)
        origins = (
            forecast_origin.repeat_interleave(n * self.output_dim)
            if forecast_origin is not None
            else None
        )
        retrieved = (
            self.retrieve(histories, origins)
            .reshape(b, n, self.output_dim, self.out_steps)
            .transpose(2, 3)
        )
        ret_input = torch.cat(
            [history.flatten(2), base.flatten(2), retrieved.flatten(2), stats], -1
        )
        ret_gate = self.retrieval_gate(ret_input).sigmoid().reshape_as(base)
        available = self.last_retrieval_available.reshape(b, n, self.output_dim)[
            :, :, None
        ]
        ret_gate = ret_gate * available
        scale = self.train_residual_scale if self.training else self.eval_residual_scale
        return (base + scale * ret_gate * (retrieved - base)).permute(0, 2, 1, 3)
