# Minimal recursive self-training test: masked diffusion LM (MDLM) vs AR on a
# synthetic sticky-topic autoregressive HMM with exact log-likelihood.
# One "arm" = (family, sampler order, k).  Generation 0 is trained on true data;
# generation n+1 is trained from scratch on N samples of generation n's sampler.
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

L, V, Z = 64, 48, 4
MASK = V          # MDLM mask id
BOS = V           # AR start id (separate model, same id is fine)

# ---------------- true distribution ----------------
def make_true(seed=1234):
    g = np.random.default_rng(seed)
    subsets = [np.array([(12 * z + j) % V for j in range(24)]) for z in range(Z)]
    T = np.zeros((Z, V, V))
    for z in range(Z):
        for a in range(V):
            row = np.zeros(V)
            succ = g.choice(subsets[z], size=4, replace=False)
            row[succ] = g.dirichlet(np.full(4, 0.8))
            row = 0.97 * row
            row[subsets[z]] += 0.03 / 24
            row = (1 - 1e-3) * row + 1e-3 / V
            T[z, a] = row / row.sum()
    init = np.zeros((Z, V))
    for z in range(Z):
        init[z, subsets[z]] = 1.0 / 24
        init[z] = (1 - 1e-3) * init[z] + 1e-3 / V
    stay = 0.97
    A = np.full((Z, Z), (1 - stay) / (Z - 1)); np.fill_diagonal(A, stay)
    return dict(T=torch.tensor(T), init=torch.tensor(init), A=torch.tensor(A))

def sample_true(td, n, gen):
    T, init, A = td["T"], td["init"], td["A"]
    z = torch.randint(Z, (n,), generator=gen)
    x = torch.empty(n, L, dtype=torch.long)
    x[:, 0] = torch.multinomial(init[z], 1, generator=gen).squeeze(1)
    for t in range(1, L):
        sw = torch.rand(n, generator=gen, dtype=torch.float64) > A[0, 0]
        znew = (z + torch.randint(1, Z, (n,), generator=gen)) % Z
        z = torch.where(sw, znew, z)
        x[:, t] = torch.multinomial(T[z, x[:, t - 1]], 1, generator=gen).squeeze(1)
    return x

def true_logp(td, x, dev):
    # exact log p(x) by the forward algorithm over topics; x: (n, L) long
    T, init, A = td["T"].to(dev), td["init"].to(dev), td["A"].to(dev)
    x = x.to(dev)
    out = []
    for xb in x.split(20000):
        la = torch.log(torch.full((Z,), 1.0 / Z, device=dev, dtype=torch.float64)) + torch.log(init[:, xb[:, 0]].T)
        lA = torch.log(A)
        for t in range(1, L):
            le = torch.log(T[:, xb[:, t - 1], xb[:, t]].T)          # (n, Z)
            la = torch.logsumexp(la[:, :, None] + lA[None], dim=1) + le
        out.append(torch.logsumexp(la, dim=1))
    return torch.cat(out).cpu()

# ---------------- model ----------------
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        s.h = h
    def forward(s, x, causal):
        B, N, D = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, N, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        x = x + s.o(a.transpose(1, 2).reshape(B, N, D))
        return x + s.ff(s.ln2(x))

class Net(nn.Module):
    def __init__(s, causal, d=256, nl=4, h=4):
        super().__init__()
        s.causal = causal
        s.emb = nn.Embedding(V + 1, d); s.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(nl)])
        s.lnf = nn.LayerNorm(d); s.head = nn.Linear(d, V)
    def forward(s, x):
        hdn = s.emb(x) + s.pos
        for b in s.blocks:
            hdn = b(hdn, s.causal)
        return s.head(s.lnf(hdn)).float()

def ar_inputs(x):
    return torch.cat([torch.full_like(x[:, :1], BOS), x[:, :-1]], 1)

def mdlm_loss(net, x, t=None):
    B = x.shape[0]
    if t is None:
        t = ((torch.arange(B, device=x.device) + torch.rand(1, device=x.device)) / B).clamp(min=1e-3)
        t = t[torch.randperm(B, device=x.device)]
    m = torch.rand(B, L, device=x.device) < t[:, None]
    logits = net(torch.where(m, torch.full_like(x, MASK), x))
    ce = F.cross_entropy(logits.transpose(1, 2), x, reduction="none")
    return ((ce * m).sum(1) / t).mean() / L           # NELBO per token

def ar_loss(net, x):
    logits = net(ar_inputs(x))
    return F.cross_entropy(logits.transpose(1, 2), x)

def train(family, data, steps, bs, lr, dev, seed, d=256, nl=4):
    torch.manual_seed(seed)
    net = Net(causal=(family == "ar"), d=d, nl=nl, h=d // 64).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    data = data.to(dev); n = data.shape[0]
    net.train()
    for it in range(steps):
        cur = lr * min(1.0, (it + 1) / 200) * 0.5 * (1 + math.cos(math.pi * it / steps))
        for gq in opt.param_groups: gq["lr"] = cur
        xb = data[torch.randint(n, (bs,), device=dev)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = ar_loss(net, xb) if family == "ar" else mdlm_loss(net, xb)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    net.eval()
    return net

@torch.no_grad()
def eval_nll(net, family, x, dev, nt=16):
    x = x.to(dev); tot = 0.0
    for xb in x.split(2000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if family == "ar":
                tot += ar_loss(net, xb).item() * xb.shape[0]
            else:
                s = 0.0
                for j in range(nt):
                    t = torch.full((xb.shape[0],), (j + 0.5) / nt, device=dev)
                    s += mdlm_loss(net, xb, t).item()
                tot += s / nt * xb.shape[0]
    return tot / x.shape[0]

@torch.no_grad()
def sample(net, family, n, k, order, dev, gen, B=L):
    blen = B   # block length (B is reused below as the batch size)
    outs = []
    for b0 in range(0, n, 4000):
        B = min(4000, n - b0)
        if family == "ar":
            x = torch.full((B, L), BOS, device=dev, dtype=torch.long)
            cur = torch.full((B, L), BOS, device=dev, dtype=torch.long)
            for t in range(L):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = net(cur)[:, t]
                tok = torch.multinomial(F.softmax(lg, -1), 1, generator=gen).squeeze(1)
                x[:, t] = tok
                if t + 1 < L: cur[:, t + 1] = tok
            outs.append(x.cpu()); continue
        x = torch.full((B, L), MASK, device=dev, dtype=torch.long)
        pos = torch.arange(L, device=dev)
        for step in range(L // k):
            blk = (step * k) // blen
            masked = (x == MASK) & ((pos // blen) == blk)[None, :]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr = F.softmax(net(x), -1)
            cand = torch.multinomial(pr.view(-1, V), 1, generator=gen).view(B, L)
            if order == "rand":
                score = torch.rand(B, L, device=dev, generator=gen)
            elif order == "maxp":   # value-independent: top predicted probability at the position
                score = pr.max(-1).values
            else:   # LLaDA low-confidence remasking: confidence of the sampled token
                score = pr.gather(-1, cand[..., None]).squeeze(-1)
            score = torch.where(masked, score, torch.full_like(score, -1.0))
            idx = score.topk(k, dim=1).indices
            x.scatter_(1, idx, cand.gather(1, idx))
        assert (x != MASK).all()
        outs.append(x.cpu())
    return torch.cat(outs)

# ---------------- metrics ----------------
def mi_at(x, d):
    a = x[:, :L - d].reshape(-1); b = x[:, d:].reshape(-1)
    c = torch.bincount(a * V + b, minlength=V * V).double().view(V, V)
    p = c / c.sum(); pa = p.sum(1, keepdim=True); pb = p.sum(0, keepdim=True)
    m = p > 0
    return float((p[m] * (p[m] / (pa @ pb)[m]).log()).sum())

def uni_H(x):
    c = torch.bincount(x.reshape(-1), minlength=V).double(); p = c / c.sum()
    p = p[p > 0]; return float(-(p * p.log()).sum())

def metrics(td, x, dev, Htok):
    lp = true_logp(td, x, dev)
    ce = float(-lp.mean() / L)
    return dict(CE=ce, D=ce - Htok, uniH=uni_H(x), **{f"MI{d}": mi_at(x, d) for d in (1, 2, 8, 32)})

# ---------------- driver ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="mdlm")
    ap.add_argument("--order", default="rand")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--N", type=int, default=100000)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--neval", type=int, default=20000)
    ap.add_argument("--out", default="results")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--nl", type=int, default=4)
    ap.add_argument("--block", type=int, default=L)
    ap.add_argument("--mix", type=float, default=0.0)
    a = ap.parse_args()
    dev = a.dev
    os.makedirs(a.out, exist_ok=True)
    td = make_true()
    gref = torch.Generator().manual_seed(999)
    ref = sample_true(td, 200000 if not a.pilot else 30000, gref)                       # fixed reference set (all arms)
    Htok = float(-true_logp(td, ref, dev).mean() / L)          # MC entropy rate, nats/token
    test = ref[:10000]
    refm = metrics(td, ref[-20000:], dev, Htok)
    tag = "ar" if a.family == "ar" else f"mdlm_{a.order}_k{a.k}"
    big = (a.d, a.nl, a.steps) != (256, 4, 10000)
    if a.block < L: tag += f"_b{a.block}"
    if a.mix > 0: tag += f"_mix{int(round(a.mix * 100))}"
    if big: tag += f"_d{a.d}x{a.nl}_st{a.steps}"
    fn = os.path.join(a.out, f"{tag}_s{a.seed}.jsonl")
    g = torch.Generator().manual_seed(10_000 + a.seed)
    import zlib
    gdev = torch.Generator(device=dev).manual_seed(30_000 + a.seed * 1000 + zlib.crc32(tag.encode()) % 997)
    data = sample_true(td, a.N, g)                             # gen-0 training data (seed-specific)
    with open(fn, "w") as f:
        f.write(json.dumps(dict(kind="ref", Htok=Htok, **refm, args=vars(a))) + "\n")
    ckpt0 = os.path.join(a.out, f"mdlm_gen0_s{a.seed}.pt" if not big else f"mdlm_gen0_s{a.seed}_d{a.d}x{a.nl}_st{a.steps}.pt")
    for n in range(a.gens + 1):
        t0 = time.time()
        if n == 0 and a.family == "mdlm" and os.path.exists(ckpt0) and not a.pilot:
            net = Net(causal=False, d=a.d, nl=a.nl, h=a.d // 64).to(dev); net.load_state_dict(torch.load(ckpt0)); net.eval()
        else:
            net = train(a.family, data, a.steps, a.bs, a.lr, dev, seed=a.seed * 1000 + n, d=a.d, nl=a.nl)
            if n == 0 and a.family == "mdlm" and not a.pilot:
                torch.save(net.state_dict(), ckpt0)
        ttrain = time.time() - t0
        nll = eval_nll(net, a.family, test, dev)
        tr_nll = eval_nll(net, a.family, data[:10000], dev)
        t1 = time.time()
        smp = sample(net, a.family, a.N if n < a.gens else a.neval, a.k, a.order, dev, gdev, B=a.block)
        m = metrics(td, smp[:a.neval], dev, Htok)
        rec = dict(kind="gen", gen=n, test_nll=nll, train_nll=tr_nll, nll_gap=nll - Htok, **m,
                   t_train=ttrain, t_sample=time.time() - t1)
        with open(fn, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(tag, a.seed, json.dumps(rec), flush=True)
        data = smp
        if a.mix > 0 and n < a.gens:
            nf = int(round(a.mix * a.N))
            data = torch.cat([smp[:a.N - nf], sample_true(td, nf, g)])
        del net; torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
