import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from models.client import PeriodPFM, aligned
from models.pfmformer import PFMFormer
from training.federated_utils import fedavg, loss, prepare, seed_everything, set_cpu_num

D = Path(__file__).resolve().parents[1]


def shared(m):
    return {k: v.detach().clone() for k, v in m.named_parameters() if k != "node"}


@torch.no_grad()
def update(m, state):
    for k, p in m.named_parameters():
        if k != "node":
            p.copy_(state[k])


@torch.no_grad()
def localdata(ds, nodes, mu, sd, folder, j):
    n = len(nodes)
    mem = PFMFormer(
        num_nodes=n, causal_memory=True, track_memory_time=True, query_chunk_size=4096
    ).cuda()

    def xy(d):
        return (
            d.x[:, :, nodes].cuda(),
            d.y[:, :, nodes].cuda(),
            torch.as_tensor(d.starts, device="cuda") + 12,
        )

    x, y, t = xy(ds[0])
    ids = torch.randperm(len(x) * n, device="cuda")[:16384]
    row, node = ids // n, ids % n
    h = x[row, :, node, 0]
    f = (y[row, :, node, 0] - mu) / sd
    m, s, _ = mem.history_statistics(h)
    mem.memory_keys.copy_(torch.nn.functional.normalize((h - m) / s, dim=-1))
    mem.memory_values.copy_(((f - m) / s).clamp(-3, 3))
    mem.memory_end.copy_(t[row] + 12)
    mem.memory_size.fill_(len(ids))
    torch.save(ids.cpu(), folder / f"idx{j}.pt")
    chunks = []
    timeline = ds[0].timeline[:, nodes].cuda()
    for d in ds:
        x, y, t = xy(d)
        lag, valid = aligned(timeline, t)
        ret = []
        avail = []
        for ix in torch.arange(len(t), device="cuda").split(128):
            h = x[ix, :, :, 0].transpose(1, 2).reshape(-1, 12)
            r = mem.retrieve(h, t[ix].repeat_interleave(n))
            ret.append(r.reshape(-1, n, 12, 1))
            avail.append(mem.last_retrieval_available.reshape(-1, n, 1))
        chunks.append((x, y, lag, valid, torch.cat(ret), torch.cat(avail)))
    assert mem.retrieval_audit["violations"] == 0
    (folder / f"audit{j}.json").write_text(json.dumps(mem.retrieval_audit))
    return chunks


if __name__ == "__main__":
    seed = int(sys.argv[1])
    set_cpu_num(1)
    seed_everything(seed)
    torch.set_float32_matmul_precision("highest")
    out = D / "outputs" / f"fed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "result.json").exists()
    ds, meta, groups = prepare()
    assert [len(d) for d in ds] == [6222, 1324, 1337]
    mu, sd = meta["mean"][0], meta["std"][0]
    begin = time.perf_counter()
    data = [localdata(ds, nodes, mu, sd, out, j) for j, nodes in enumerate(groups)]
    prep = time.perf_counter() - begin
    models = [
        PeriodPFM(
            d[0][0][..., :1].std((0, 1), correction=0),
            torch.tensor([-mu / sd], device="cuda"),
            "shift",
        ).cuda()
        for d in data
    ]
    server = shared(models[0])
    for model in models:
        update(model, server)
    avg = [copy.deepcopy(m).eval().requires_grad_(False) for m in models]
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def evaluate(i):
        pred = torch.empty_like(ds[i].y, device="cuda")
        for net, nodes, d in zip(avg, groups, data):
            x, y, lag, v, m, a = d[i]
            pred[:, :, nodes] = (
                torch.cat(
                    [
                        net(x[b], lag[b], v[b], m[b], a[b])
                        for b in torch.arange(len(x), device="cuda").split(64)
                    ]
                )
                * sd
                + mu
            )
        assert torch.isfinite(pred).all()
        return pred

    val = ds[1].y.cuda()
    best = float("inf")
    for r in range(1, 301):
        states = []
        for net, nodes, d in zip(models, groups, data):
            update(net, server)
            opt = torch.optim.Adam(net.parameters(), lr=0.001, fused=True)
            order = rng.permutation(6222)[:1024]
            for ix in torch.tensor(order, device="cuda").split(32):
                x, y, lag, v, m, a = [z[ix] for z in d[0]]
                fac = torch.exp(
                    (torch.rand(32, 1, 1, 1, device="cuda") - 0.5) * 0.7
                    + (torch.rand(32, 1, len(nodes), 1, device="cuda") - 0.5) * 0.45
                )
                x[..., :1] = (x[..., :1] + mu / sd) * fac - mu / sd
                m = (m + mu / sd) * fac.transpose(1, 2) - mu / sd
                p = net(x, lag, v, m, a)
                obj = loss(p, (y * fac - mu) / sd, "mse", y != 0)
                opt.zero_grad(set_to_none=True)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            states.append(shared(net))
        server = fedavg(states, [len(n) * 1024 for n in groups])
        for net, ema in zip(models, avg):
            update(net, server)
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()),
                    list(net.parameters()),
                    max(0.012, 2 / (r + 1)),
                )
        score = loss(evaluate(1), val, "mae").item()
        if score < best:
            best, chosen = score, r
            torch.save([m.state_dict() for m in avg], out / "best.pt")
        print(
            seed,
            r,
            score,
            best,
            chosen,
            round(time.perf_counter() - begin, 2),
            flush=True,
        )
        if r - chosen >= 30:
            break
    torch.cuda.synchronize()
    duration = time.perf_counter() - begin
    for net, state in zip(avg, torch.load(out / "best.pt", weights_only=True)):
        net.load_state_dict(state)
    np.savez(
        out / "test.npz",
        prediction=evaluate(2).cpu().numpy(),
        forecast_origin=ds[2].starts + 12,
    )
    (out / "result.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                best=best,
                chosen=chosen,
                rounds=r,
                seconds=duration,
                prep=prep,
                comm=10
                * r
                * sum(x.numel() * x.element_size() for x in server.values()),
                groups=[g.tolist() for g in groups],
                gpu=torch.cuda.get_device_name(),
            )
        )
    )
