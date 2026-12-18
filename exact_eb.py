"""S0a (方案_冲A_真实设置与缓解.md): exact check, on a tiny state space, of
  (1) KL(p || q_sched) = E_p sum_t TC(X_{S_t} | x_{U_t})   for any schedule whose sets depend only on committed values,
  (2) entropy-bounded (EB) selection: sum H - max H <= gamma per step  =>  KL <= gamma * E[#steps],
  (3) random order: KL(p || mean_sigma q_sigma) <= mean_sigma KL(p || q_sigma),
  (4) preview: EB vs fixed k at matched mean steps (rand and conf orders).
Runs on CPU in a few minutes (L=7, V=3)."""
import itertools, json, math
import numpy as np

L, V = 7, 3
rng = np.random.default_rng(0)
Z, stay = 2, 0.9
T = []
for z in range(Z):
    m = np.full((V, V), 0.02)
    for a in range(V):
        m[a, rng.integers(V)] += 1.0
        m[a, (a + z + 1) % V] += 0.6
    T.append(m / m.sum(1, keepdims=True))
A = np.array([[stay if i == j else (1 - stay) / (Z - 1) for j in range(Z)] for i in range(Z)])
states = list(itertools.product(range(V), repeat=L))


def hmm(x):
    al = np.full(Z, 1.0 / (Z * V))
    for t in range(1, L):
        al = (al @ A) * np.array([T[z][x[t - 1], x[t]] for z in range(Z)])
    return al.sum()


P = np.array([hmm(x) for x in states]).reshape((V,) * L); P /= P.sum()
MARG = {}


def marg(S):
    """marginal table over sorted tuple S"""
    S = tuple(sorted(S))
    if S not in MARG:
        MARG[S] = P.sum(axis=tuple(j for j in range(L) if j not in S)) if len(S) < L else P
    return MARG[S]


def cond_joint(S, U, x):
    """p(x_S | x_U) as an array over the values of S (axes in sorted(S) order)"""
    W = tuple(sorted(set(S) | set(U)))
    t = marg(W)
    idx = tuple(x[j] if j in U else slice(None) for j in W)
    t = t[idx]
    s = t.sum()
    return t / s if s > 0 else np.full(t.shape, 1.0 / t.size)


def H(a):
    a = a[a > 0]
    return float(-(a * np.log(a)).sum())


def run(schedule, x):
    """schedule(U, x) -> set S of positions to commit next (may depend on x_U only).
    returns log q(x), sum of TC along the path, #steps"""
    U, lq, tc, n = [], 0.0, 0.0, 0
    while len(U) < L:
        S = sorted(schedule(tuple(U), x))
        mars = [cond_joint((i,), U, x) for i in S]
        for i, mi in zip(S, mars):
            lq += math.log(max(mi[x[i]], 1e-300))
        tc += sum(H(mi) for mi in mars) - H(cond_joint(S, U, x).ravel())
        U = U + S; n += 1
    return lq, tc, n


def evaluate(schedule):
    kl = etc = steps = 0.0
    for x in states:
        px = P[x]
        if px <= 0:
            continue
        lq, tc, n = run(schedule, x)
        kl += px * (math.log(px) - lq); etc += px * tc; steps += px * n
    return kl, etc, steps


def fixed_k(order, k):
    def s(U, x):
        rem = [i for i in order if i not in U]
        return rem[:k]
    return s


def eb(order_kind, gamma, perm):
    def s(U, x):
        rem = [i for i in perm if i not in U]
        hs = {i: H(cond_joint((i,), U, x)) for i in rem}
        if order_kind == "conf":
            rem = sorted(rem, key=lambda i: hs[i])
        S, tot, mx = [], 0.0, 0.0
        for i in rem:
            t2, m2 = tot + hs[i], max(mx, hs[i])
            if S and t2 - m2 > gamma:
                break
            S.append(i); tot, mx = t2, m2
        return S
    return s


out = {}
# (1) identity for fixed schedules and EB
perms = [list(rng.permutation(L)) for _ in range(6)]
worst = 0.0
for p_ in perms[:3]:
    for k in (2, 3):
        kl, etc, _ = evaluate(fixed_k(p_, k)); worst = max(worst, abs(kl - etc))
    for g in (0.3, 0.8):
        kl, etc, _ = evaluate(eb("rand", g, p_)); worst = max(worst, abs(kl - etc))
out["identity_max_abs_err"] = worst
# (2) EB bound
bound_ok = True; rows = []
for g in (0.1, 0.3, 0.6, 1.0, 1.5):
    for kind in ("rand", "conf"):
        kl, etc, st = evaluate(eb(kind, g, perms[0]))
        rows.append(dict(kind=kind, gamma=g, KL=kl, steps=st, bound=g * st))
        bound_ok &= kl <= g * st + 1e-9
out["eb_bound_holds"] = bound_ok; out["eb_rows"] = rows
# (3) random-order mixture: compute q for mixture over perms exactly
for k in (2,):
    qs = []
    for p_ in perms:
        q = np.zeros(len(states))
        for j, x in enumerate(states):
            q[j] = math.exp(run(fixed_k(p_, k), x)[0])
        qs.append(q)
    pv = P.ravel()
    klm = float(sum(pv[j] * (math.log(pv[j]) - math.log(np.mean([q[j] for q in qs]))) for j in range(len(pv)) if pv[j] > 0))
    kls = [float(sum(pv[j] * (math.log(pv[j]) - math.log(q[j])) for j in range(len(pv)) if pv[j] > 0)) for q in qs]
    out["mixture"] = dict(k=k, KL_mixture=klm, mean_KL_fixed=float(np.mean(kls)), holds=klm <= np.mean(kls) + 1e-9)
# (4) preview: fixed k vs EB at matched mean steps (rand order, averaged over perms)
prev = []
for k in (2, 3):
    klk = np.mean([evaluate(fixed_k(p_, k))[0] for p_ in perms]); target = math.ceil(L / k)
    best = None
    for g in np.linspace(0.05, 2.0, 40):
        r = [evaluate(eb("rand", g, p_)) for p_ in perms]
        st = np.mean([x[2] for x in r]); kl = np.mean([x[0] for x in r])
        if st <= target + 1e-9:
            best = dict(gamma=float(g), KL=float(kl), steps=float(st)); break
    prev.append(dict(k=k, KL_fixed=float(klk), steps_fixed=target, EB_matched=best))
out["preview_rand"] = prev
cv = lambda o: o.item() if hasattr(o, "item") else str(o)
print(json.dumps(out, indent=1, default=cv))
json.dump(out, open("exact_eb.json", "w"), indent=1, default=cv)
