# Per-generation MI1 retention vs the first-order law (1-a_k)^2, a_k=(k-1)/(L-1),
# after dividing out the k=1 drift (learning error) of the same seed.
import json, os, sys
R = sys.argv[1] if len(sys.argv) > 1 else "results"
L = 64
def rows(arm, s):
    fn = os.path.join(R, f"{arm}_s{s}.jsonl")
    if not os.path.exists(fn): return []
    return [json.loads(l) for l in open(fn) if '"gen"' in l and '"kind": "gen"' in l]
for s in (0, 1):
    base = rows("mdlm_rand_k1", s)
    if len(base) < 6: continue
    r1 = (base[5]["MI1"] / base[0]["MI1"]) ** 0.2
    print(f"seed {s}: k=1 MI1 retention/gen {r1:.3f};  AR:", end=" ")
    ar = rows("ar", s)
    if len(ar) == 6: print(f"{(ar[5]['MI1']/ar[0]['MI1'])**0.2:.4f}")
    else: print("n/a")
    for k in (2, 4, 8):
        rr = rows(f"mdlm_rand_k{k}", s)
        if len(rr) < 6: continue
        r = (rr[5]["MI1"] / rr[0]["MI1"]) ** 0.2
        a = (k - 1) / (L - 1)
        print(f"  k={k}: raw {r:.3f}  /k1 {r/r1:.3f}  law (1-a)^2 {(1-a)**2:.3f}   g={rr[5]['D']-rr[0]['D']:.3f} D0={rr[0]['D']:.3f}")
    for arm in ("mdlm_conf_k1", "mdlm_conf_k4"):
        rr = rows(arm, s)
        if rr: print(f"  {arm}: " + " ".join(f"D={x['D']:.3f}/MI1={x['MI1']:.3f}/uniH={x['uniH']:.3f}" for x in rr))
