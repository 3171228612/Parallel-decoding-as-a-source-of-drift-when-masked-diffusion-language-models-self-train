# Apply the pre-registered verdict (约定_最小验证.md section 7) to results/*.jsonl
import json, glob, os, sys
R = sys.argv[1] if len(sys.argv) > 1 else "results"
arms = ["ar", "mdlm_rand_k1", "mdlm_rand_k2", "mdlm_rand_k4", "mdlm_rand_k8", "mdlm_conf_k1", "mdlm_conf_k4"]
def load(arm, s):
    fn = os.path.join(R, f"{arm}_s{s}.jsonl")
    if not os.path.exists(fn): return None, []
    rows = [json.loads(l) for l in open(fn)]
    return rows[0], [r for r in rows if r["kind"] == "gen"]
verd = {}
for s in (0, 1):
    print(f"=== seed {s}")
    g, D0, mi = {}, {}, {}
    for arm in arms:
        ref, rows = load(arm, s)
        if not rows: continue
        print(f"{arm:14s} " + " ".join(f"g{r['gen']}:D={r['D']:.4f}/MI1={r['MI1']:.3f}/MI32={r['MI32']:.4f}/nllgap={r['nll_gap']:.3f}" for r in rows))
        if ref and arm == "ar":
            print(f"  ref (true data): MI1={ref['MI1']:.3f} MI8={ref['MI8']:.4f} MI32={ref['MI32']:.4f} uniH={ref['uniH']:.3f} H={ref['Htok']:.4f}")
        if len(rows) == 6:
            g[arm] = rows[-1]["D"] - rows[0]["D"]; D0[arm] = rows[0]["D"]
            mi[arm] = ([r["MI1"] for r in rows], rows[-1]["uniH"] - rows[0]["uniH"])
    print("growth g=D5-D0:", {a: round(v, 4) for a, v in g.items()})
    need = ["ar", "mdlm_rand_k1", "mdlm_rand_k2", "mdlm_rand_k4", "mdlm_rand_k8"]
    if not all(a in g for a in need):
        print("incomplete"); verd[s] = "incomplete"; continue
    base = max(g["ar"], g["mdlm_rand_k1"])
    c1 = g["mdlm_rand_k4"] >= 2 * max(base, 0.005)
    c2 = g["mdlm_rand_k4"] >= 0.5 * D0["mdlm_rand_k4"]
    c3 = g["mdlm_rand_k1"] < g["mdlm_rand_k2"] < g["mdlm_rand_k4"] < g["mdlm_rand_k8"]
    m1, du = mi["mdlm_rand_k4"]
    c4 = all(m1[i + 1] < m1[i] for i in range(5)) and abs(du) < 0.05
    f1 = g["mdlm_rand_k4"] < 1.5 * base
    f2 = g["mdlm_rand_k4"] < 0.2 * D0["mdlm_rand_k4"]
    print(f"c1 {c1}  c2 {c2} (g/D0={g['mdlm_rand_k4']/D0['mdlm_rand_k4']:.2f})  c3 {c3}  c4 {c4} (dUniH={du:.4f})  fail1 {f1}  lowcomp {f2}")
    verd[s] = dict(passed=c1 and c2 and c3 and c4, fail1=f1, lowcomp=f2)
if all(isinstance(v, dict) for v in verd.values()):
    if all(v["passed"] for v in verd.values()): V = "PASS"
    elif any(v["fail1"] for v in verd.values()) or all(v["lowcomp"] for v in verd.values()): V = "ABANDON"
    else: V = "WEAK"
    print("VERDICT:", V)
