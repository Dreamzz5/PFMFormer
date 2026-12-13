import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.network import PeriodPFM, aligned
from models.pfmformer import PFMFormer

D = Path(__file__).resolve().parents[1]
ROOT = Path(os.getenv("MOBILEPLUS_ROOT", str(D)))
city, seed, branch, mode = sys.argv[1:5]
seed = int(seed)
if mode not in ("fit", "evaluate") or branch not in (
    "shift",
    "noshift",
    "base",
    "dec",
    "mem",
    "aux01",
    "aux1",
    "unfiltered",
    "shift_0.1",
    "shift_0.25",
    "shift_0.5",
    "dec_0.1",
    "dec_0.25",
    "dec_0.5",
):
    raise ValueError("Invalid mode or branch. See README.md")
C = 2 if city == "shanghai" else 3
N = {"milan": 182, "trento": 95, "shanghai": 320}[city]
variant = "shift"
arch = branch.split("_")[0]
offset = 6222 - round(6222 * float(branch.split("_")[1])) if "_" in branch else 0
aux = {"aux01": 0.1, "aux1": 1.0}.get(arch, 0.0)
active = arch not in ["base", "dec"]
out = D / "outputs" / f"{city}-{branch}-{seed}"
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(seed)
torch.set_float32_matmul_precision("highest")
data = []
for i, name in enumerate(
    ["train", "val", "test"] if mode == "evaluate" else ["train", "val"]
):
    z = np.load(ROOT / "datasets/core" / city / f"{name}.npz")
    data.append(
        [torch.tensor(z[k], device="cuda", dtype=torch.float32) for k in ("x", "y")]
    )
timeline = torch.cat([x[:, 0, :, :C] for x, y in data] + [data[-1][0][-1, 1:, :, :C]])
raw = data[0][0][offset:6222, :, :, :C]
mean = raw.double().mean((0, 1, 2)).float()
sd = raw.double().std((0, 1, 2), correction=0).float()
timeline = (timeline - mean) / sd
for i, (x, y) in enumerate(data):
    n = [6222, 1324, 1337][i]
    origin = torch.arange(n, device="cuda") + [12, 6245, 7580][i]
    x = x[:n]
    x[..., :C] = (x[..., :C] - mean) / sd
    assert torch.allclose(
        x[..., :C], timeline[origin[:, None] + torch.arange(-12, 0, device="cuda")]
    )
    data[i] = [x, y[:n], origin]
assert (data[0][2][-1] + 12 <= 6245) and (data[1][2][-1] + 12 <= 7580)
if offset:
    data[0] = [z[offset:] for z in data[0]]
assert (sd > 0).all()
# Store a seed-specific uniform sample of training pairs. Retrieval masks all future entries.
memory = PFMFormer(
    num_nodes=N,
    causal_memory=arch != "unfiltered",
    track_memory_time=True,
    query_chunk_size=4096,
).cuda()
with torch.no_grad():
    x, y, t = data[0]
    ix = torch.randperm(len(x) * (N * C), device="cuda")[:16384]
    row, node, ch = ix // (N * C), (ix % (N * C)) // C, ix % C
    history = x[row, :, node, ch]
    future = (y[row, :, node, ch] - mean[ch, None]) / sd[ch, None]
    m, s, _ = memory.history_statistics(history)
    memory.memory_keys.copy_(nn.functional.normalize((history - m) / s, dim=-1))
    memory.memory_values.copy_(((future - m) / s).clamp(-3, 3))
    memory.memory_end.copy_(t[row] + 12)
    memory.memory_size.fill_(len(ix))
    if mode == "fit":
        torch.save(ix.cpu(), out / "memory_indices.pt")
    else:
        assert torch.equal(
            ix.cpu(), torch.load(out / "memory_indices.pt", weights_only=True)
        )
    for i, (x, y, t) in enumerate(data):
        if (i == 2) != (mode == "evaluate"):
            continue
        if not active:
            data[i].extend([None, None])
            continue
        ret = []
        avail = []
        for j in range(0, len(x), 64):
            h = x[j : j + 64, :, :, :C].permute(0, 2, 3, 1).reshape(-1, 12)
            r = memory.retrieve(h, t[j : j + 64].repeat_interleave((N * C)))
            ret.append(r.reshape(-1, N, C, 12).transpose(2, 3))
            avail.append(memory.last_retrieval_available.reshape(-1, N, C))
        data[i].extend([torch.cat(ret), torch.cat(avail)])
    if arch != "unfiltered" or mode == "evaluate":
        assert memory.retrieval_audit["violations"] == 0
    (out / f"audit-{mode}.json").write_text(json.dumps(memory.retrieval_audit))
del memory
torch.manual_seed(seed)
torch.set_float32_matmul_precision("high")
net = PeriodPFM(
    data[0][0][..., :C].std((0, 1), correction=0), -mean / sd, variant
).cuda()
net.path = arch if arch in ["base", "dec", "mem"] else "shift"
net.record = aux > 0
import copy

avg = copy.deepcopy(net).eval().requires_grad_(False)
src = list(net.parameters())
dest = list(avg.parameters())


def forward(i, ix):
    x, y, t, r, a = data[i]
    lag, mask = aligned(timeline[offset:], t[ix] - offset)
    xx, rr, yy = x[ix], r[ix] if active else None, y[ix]
    if branch != "noshift" and i == 0 and variant != "ema":
        # Simulate a level shift after the calendar reference windows.
        f = torch.exp((torch.rand(len(xx), 1, 1, C, device="cuda") - 0.5) * 0.7)
        g = torch.exp((torch.rand(len(xx), 1, N, 1, device="cuda") - 0.5) * 0.45)
        mult = f * g
        xx = xx.clone()
        xx[..., :C] = (xx[..., :C] + mean / sd) * mult - mean / sd
        if active:
            rr = (rr + mean / sd) * mult.transpose(1, 2) - mean / sd
        yy = yy * mult
    return (net if i == 0 else avg)(
        xx, lag, mask, rr, a[ix] if active else None
    ) * sd + mean, yy


def loss(p, y):
    valid = y != 0
    return (
        ((p - y).abs() * valid).sum((0, 1, 2)) / valid.sum((0, 1, 2)).clamp_min(1) / sd
    ).mean()


@torch.no_grad()
def evalset(i):
    net.eval()
    pred = torch.cat(
        [forward(i, slice(j, j + 64))[0] for j in range(0, len(data[i][0]), 64)]
    )
    assert torch.isfinite(pred).all()
    return pred


if mode == "fit":
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.0015, weight_decay=0.001, fused=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 45, eta_min=0.00015
    )
    start = time.time()
    best = 1e9
    step = 0
    for epoch in range(1, 46):
        net.train()
        for ix in torch.randperm(6222 - offset, device="cuda").split(64):
            p, y = forward(0, ix)
            l = loss(p, y)
            if aux:
                l = l + aux * loss(net.base * sd + mean, y)
            if variant == "balanced":
                e = ((p - y) / sd).masked_fill(y == 0, 0.0)
                l = (
                    l
                    + 0.10 * (e.square().mean((0, 1, 2)) + 1e-8).sqrt().mean()
                    + 0.12 * e.mean(1).abs().mean()
                )
            optimizer.zero_grad(set_to_none=True)
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            optimizer.step()
            step += 1
            with torch.no_grad():
                torch._foreach_lerp_(dest, src, max(0.012, 2 / (step + 1)))
        scheduler.step()
        v = evalset(1)
        score = loss(v, data[1][1]).item()
        print(epoch, score, round(time.time() - start, 2), flush=True)
        if score < best:
            best = score
            chosen = epoch
            torch.save(avg.state_dict(), out / "model.pt")
        if epoch - chosen >= 12:
            break
    info = dict(
        city=city,
        branch=branch,
        offset=offset,
        seed=seed,
        variant=variant,
        val=best,
        best_epoch=chosen,
        epochs=epoch,
    )
    avg.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    v = evalset(1)
    valid = data[1][1] != 0
    info["val_mae"] = (
        ((v - data[1][1]).abs() * valid).sum((0, 1, 2)) / valid.sum((0, 1, 2))
    ).tolist()
    (out / "selected.json").write_text(json.dumps(info))
else:
    assert mode == "evaluate" and (out / "selected.json").exists()
    avg.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    pred = evalset(2)
    np.savez(
        out / "predictions.npz",
        prediction=pred.cpu().numpy(),
        forecast_origin=data[2][2].cpu().numpy(),
    )
