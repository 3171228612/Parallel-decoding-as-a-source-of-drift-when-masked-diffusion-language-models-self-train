# Exact ideal-learning iteration p_{n+1} = S_k(p_n) on a tiny state space.
# S_k = masked-diffusion sampler: random order, blocks of k positions committed
# in parallel, each from its exact conditional given the revealed positions.
# Checks: S_1 = identity; pairwise MI decay vs the first-order law (1-a_k)^(2n),
# a_k = (k-1)/(L-1); entropy rises toward sum of marginal entropies.
import argparse, itertools, json, os, sys
import numpy as np

L, V = 8, 3
rng = np.random.default_rng(0)

# true p: sticky 2-topic HMM, each topic a sparse Markov chain on V tokens
Z = 2
T = []
for z in range(Z):
    m = np.full((V, V), 0.02)
    for a in range(V):
        m[a, rng.integers(V)] += 1.0
        m[a, (a + z + 1) % V] += 0.6
    T.append(m / m.sum(1, keepdims=True))
stay = 0.9
states = np.array(list(itertools.product(range(V), repeat=L)))  # V^L x L
def hmm_prob(x):
    al = np.full(Z, 1.0 / Z) * (1.0 / V)
    for t in range(1, L):
        A = np.array([[stay if i == j else (1 - stay) / (Z - 1) for j in range(Z)] for i in range(Z)])
        e = np.array([T[z][x[t - 1], x[t]] for z in range(Z)])
        al = (al @ A) * e
    return al.sum()
p0 = np.array([hmm_prob(x) for x in states]).reshape((V,) * L)
p0 /= p0.sum()

def sampler(p, k):
    # Q[M] = table over x of prob that masked set M (bitmask) gets values x_M given x_{~M}
    full = (1 << L) - 1
    memo = {}
    def cond(M, i):
        # p(x_i | x_{~M}) broadcast to full table
        keep = [j for j in range(L) if not (M >> j) & 1]
        ax_out = tuple(j for j in range(L) if j not in keep and j != i)
        num = p.sum(axis=ax_out, keepdims=True) if ax_out else p
        den = num.sum(axis=i, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.where(den > 0, num / den, 0.0)
        return np.broadcast_to(c, p.shape)
    def Q(M):
        if M == 0:
            return np.ones(p.shape)
        if M in memo:
            return memo[M]
        pos = [j for j in range(L) if (M >> j) & 1]
        b = min(k, len(pos))
        acc = np.zeros(p.shape)
        cs = {i: cond(M, i) for i in pos}
        subs = list(itertools.combinations(pos, b))
        for S in subs:
            prod = np.ones(p.shape)
            for i in S:
                prod = prod * cs[i]
            rest = M
            for i in S:
                rest &= ~(1 << i)
            acc += prod * Q(rest)
        acc /= len(subs)
        memo[M] = acc
        return acc
    q = Q(full)
    return q / q.sum()

def H(p):
    q = p[p > 0]
    return float(-(q * np.log(q)).sum())
def marg(p, keep):
    ax = tuple(j for j in range(L) if j not in keep)
    return p.sum(axis=ax)
def mi(p, i, j):
    pij = marg(p, (i, j)); pi = pij.sum(1); pj = pij.sum(0)
    m = pij > 0
    return float((pij[m] * np.log(pij[m] / np.outer(pi, pj)[m])).sum())
def kl(p, q):
    m = p > 0
    return float((p[m] * np.log(p[m] / q[m])).sum())
def mean_mi(p, d):
    return float(np.mean([mi(p, i, i + d) for i in range(L - d)]))

def mix_check(verify_path=None):
    """Exact L=8, V=3 mixture KL vs E_sigma[KL(p0 || Phi_sigma p0)] across all ordered
    block partitions for k in (2, 4, 8), computed directly from p0 and memoized marginals."""
    full = (1 << L) - 1
    H_memo = {0: 0.0}
    for mask in range(1, 1 << L):
        keep = tuple(j for j in range(L) if (mask >> j) & 1)
        H_memo[mask] = H(marg(p0, keep))

    def etc_step(U_mask, S_tup):
        S_mask = 0
        for i in S_tup:
            S_mask |= (1 << i)
        return sum(H_memo[U_mask | (1 << i)] for i in S_tup) - H_memo[U_mask | S_mask] - (len(S_tup) - 1) * H_memo[U_mask]

    def ordered_partitions(rem_mask, k):
        if rem_mask == 0:
            yield ()
            return
        pos = [j for j in range(L) if (rem_mask >> j) & 1]
        b = min(k, len(pos))
        for S in itertools.combinations(pos, b):
            next_mask = rem_mask
            for i in S:
                next_mask &= ~(1 << i)
            for tail in ordered_partitions(next_mask, k):
                yield (S,) + tail

    ref_data = json.load(open(verify_path)) if (verify_path and os.path.exists(verify_path)) else None
    results = {}
    for k in (2, 4, 8):
        kl_mix = kl(p0, sampler(p0, k))
        parts = list(ordered_partitions(full, k))
        kl_fixed_list = []
        for part in parts:
            U_mask = 0
            tot_tc = 0.0
            for S in part:
                tot_tc += etc_step(U_mask, S)
                for i in S:
                    U_mask |= (1 << i)
            kl_fixed_list.append(tot_tc)
        mean_kl_fixed = float(np.mean(kl_fixed_list))
        ratio = kl_mix / mean_kl_fixed if mean_kl_fixed > 0 else 1.0
        row = {
            "k": k,
            "n_partitions": len(parts),
            "KL_mixture": kl_mix,
            "mean_KL_fixed": mean_kl_fixed,
            "ratio": ratio,
            "holds": bool(kl_mix <= mean_kl_fixed + 1e-12),
        }
        if ref_data is not None:
            ref_kl1 = [g["KL_p0_pn"] for g in ref_data[f"k{k}"] if g["gen"] == 1][0]
            row["ref_diff"] = abs(kl_mix - ref_kl1)
        results[f"k{k}"] = row
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix-check", action="store_true",
                        help="Compute exact L=8 mixture KL vs E_sigma[KL(p0||Phi_sigma p0)] for k in {2,4,8}.")
    parser.add_argument("--verify-json", default="results_server/exact_tiny.json",
                        help="Optional reference JSON path for 1-round KL_mixture cross-check.")
    args = parser.parse_args()

    if args.mix_check:
        res = mix_check(args.verify_json)
        print("L=%d V=%d H_true=%.6f H_prod_marg=%.6f" % (
            L, V, H(p0), sum(H(marg(p0, (i,))) for i in range(L))))
        for k in (2, 4, 8):
            r = res[f"k{k}"]
            ref_msg = f" ref_diff={r['ref_diff']:.2e}" if "ref_diff" in r else ""
            print(f"k={k} partitions={r['n_partitions']:4d}  KL_mix={r['KL_mixture']:.6f}  "
                  f"E_sigma[KL_fixed]={r['mean_KL_fixed']:.6f}  ratio={r['ratio']:.4f}  "
                  f"holds={r['holds']}{ref_msg}")
        return

    G = 6
    out = {"L": L, "V": V, "H_true": H(p0), "H_prod_marg": sum(H(marg(p0, (i,))) for i in range(L))}
    for k in [1, 2, 4, 8]:
        p = p0.copy(); rows = []
        a = (k - 1) / (L - 1)
        mi0 = {d: mean_mi(p0, d) for d in (1, 3, 7)}
        for n in range(G + 1):
            rows.append({"gen": n, "KL_p0_pn": kl(p0, p), "H": H(p),
                         "unigram_maxdev": float(max(np.abs(marg(p, (i,)) - marg(p0, (i,))).max() for i in range(L))),
                         **{f"MIratio_d{d}": mean_mi(p, d) / mi0[d] for d in (1, 3, 7)},
                         "law_MIratio": (1 - a) ** (2 * n)})
            p = sampler(p, k)
        out[f"k{k}"] = rows
        print(f"k={k} a={a:.3f}", flush=True)
        for r in rows:
            print("  gen %d KL %.4f H %.3f uni %.1e MI1 %.3f MI3 %.3f MI7 %.3f law %.3f" % (
                r["gen"], r["KL_p0_pn"], r["H"], r["unigram_maxdev"], r["MIratio_d1"], r["MIratio_d3"], r["MIratio_d7"], r["law_MIratio"]), flush=True)
    print("H_true %.4f  H_prod_marg %.4f" % (out["H_true"], out["H_prod_marg"]))
    json.dump(out, open("exact_tiny.json", "w"), indent=1)


if __name__ == "__main__":
    main()
