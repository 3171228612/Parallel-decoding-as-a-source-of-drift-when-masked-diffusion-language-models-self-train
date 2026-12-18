# Step-2 verdicts (约定_第2步.md)
import json, os, sys
R = sys.argv[1] if len(sys.argv) > 1 else "results"
def rows(tag, s):
    fn = os.path.join(R, f"{tag}_s{s}.jsonl")
    if not os.path.exists(fn): return []
    return [json.loads(l) for l in open(fn) if '"kind": "gen"' in l]
def line(tag, s):
    rr = rows(tag, s)
    return " ".join(f"g{r['gen']}:D={r['D']:.3f}/MI1={r['MI1']:.3f}/MI32={r['MI32']:.4f}/uniH={r['uniH']:.2f}/nll={r['nll_gap']:.3f}" for r in rr)
BIG = "_d384x6_st20000"
okA, dangerA, okB = [], [], []
for s in (0, 1):
    print(f"===== seed {s}")
    sm1, sm4 = rows("mdlm_rand_k1", s), rows("mdlm_rand_k4", s)
    b1, b4 = rows("mdlm_rand_k1" + BIG, s), rows("mdlm_rand_k4" + BIG, s)
    for t in ("mdlm_rand_k1" + BIG, "mdlm_rand_k4" + BIG): print(f"{t:32s}", line(t, s))
    if len(b1) >= 4 and len(b4) >= 4:
        g = lambda r: r[3]["D"] - r[0]["D"]
        ds, db = g(sm4) - g(sm1), g(b4) - g(b1)
        print(f"A: g3 k1 small {g(sm1):.3f} big {g(b1):.3f} | Delta small {ds:.3f} big {db:.3f} ratio {db/ds:.2f} | gen0 nll small {sm1[0]['nll_gap']:.3f} big {b1[0]['nll_gap']:.3f}")
        okA.append(g(b1) < g(sm1) and db >= 0.7 * ds); dangerA.append(db < 0.5 * ds)
    for t in ("mdlm_maxp_k1", "mdlm_maxp_k4", "mdlm_conf_k1", "mdlm_conf_k4", "mdlm_rand_k4_mix20", "mdlm_rand_k4_b16", "mdlm_rand_k4"):
        if rows(t, s): print(f"{t:32s}", line(t, s))
    m1, c1, r1 = rows("mdlm_maxp_k1", s), rows("mdlm_conf_k1", s), rows("mdlm_rand_k1", s)
    if len(m1) == 6 and len(c1) >= 2:
        gm, gr = m1[5]["D"] - m1[0]["D"], r1[5]["D"] - r1[0]["D"]
        print(f"B: g maxp k1 {gm:.3f} vs rand k1 {gr:.3f}; conf k1 D1 {c1[1]['D']:.3f}")
        okB.append(abs(gm) <= 1.5 * gr and c1[1]["D"] < 0)
if len(okA) == 2: print("VERDICT A:", "ROBUST" if all(okA) else ("DANGER" if any(dangerA) else "OTHER"))
if len(okB) == 2: print("VERDICT B (selection bias):", "HOLDS" if all(okB) else "OTHER")
