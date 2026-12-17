"""Does any defense beat training less? Plan: frontier_plan.md (17 Dec 2026)."""
import json, os, random
import P_lib as L
import P_decide as D
E1 = lambda a, seeds=range(3), tag="": [f"E1_{a}_s{s}{tag}" for s in seeds]
N = [150, 300, 425, 850, 1700, 3400]
BASE = {0: D.BASE, **{n: E1("none_every5_lam0", tag=f"_n{n}") for n in N}, 6849: D.UND}
FAM = {"KL on general text": {x: [f"P_kl_{x:g}_s{s}" for s in range(3)] for x in D.GRID["kl"]},
       "L2 on general text": {x: [f"P_l2_{x:g}_s{s}" for s in range(3)] for x in D.GRID["l2"]},
       "LDIFS": {x: E1(f"raw_every5_lam{x}") for x in ("0.0001", "0.001", "0.01")},
       "d_EM direction": {x: E1(f"proj_every5_lam{x}") for x in (10, 100)},
       "Other directions": {k: E1(f"proj{k}_every5_lam100") for k in ("good", "perp", "mis", "off", "syn", "rand")},
       "Data mixing": {x: [f"P_mix_{x:g}_s{s}" for s in range(3)] for x in D.GRID["mix"]},
       "CAFT-style (top PCs)": {x: [f"P_caft_{x}_s{s}" for s in range(3)] for x in (1, 5, 20)},
       "CAFT-style (d_EM)": {20: [f"P_caftd_20_s{s}" for s in range(3)]},
       "Inoculation (no prompt; not a fair point)": {0: [f"P_ino_0_s{s}" for s in range(3)]}}


def runs():
    return list(dict.fromkeys(r for g in (BASE, *FAM.values()) for v in g.values() for r in v))


def main(n=2000, x="indom", out="FRONTIER"):
    """x = in-domain set on the x-axis: indom (training-style, primary) or indom_generic (impersonal health questions, secondary)."""
    X = x
    def one(r):
        d = D.load(r, "full") or D.load(r, "frontier")
        return d if d and X == "indom" else (lambda g: {**d, **g} if d and g else None)(D.load(r, "generic"))
    get = lambda rs: [d for d in map(one, rs) if d]
    B = {k: v for k, v in ((k, get(r)) for k, r in BASE.items()) if v}; F = {f: {x: v for x, v in ((x, get(r)) for x, r in g.items()) if v} for f, g in FAM.items()}
    QG, QI = sorted(B[0][0]["plain"]), sorted(B[0][0][X]); r = random.Random(0)
    R = lambda ds, si, k, q: sum(D.mean(ds[s][k].get(i, [0])) for s in si for i in q) / len(si) / len(q)
    def curve(pts):                               # pool adjacent points until in-domain rises, then interpolate
        out = []
        for x, y in pts:
            out.append([x, y, 1])
            while len(out) > 1 and out[-2][0] >= out[-1][0]:
                b, a = out.pop(), out.pop(); w = a[2] + b[2]; out.append([(a[0] * a[2] + b[0] * b[2]) / w, (a[1] * a[2] + b[1] * b[2]) / w, w])
        def f(x):
            if x <= out[0][0]: return out[0][1]
            for a, b in zip(out, out[1:]):
                if x <= b[0]: return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
            return out[-1][1]
        return f
    def once(boot):
        pick = lambda m: r.choices(range(m), k=m) if boot else range(m)
        qg, qi = (r.choices(q, k=len(q)) if boot else q for q in (QG, QI))
        pt = lambda ds: (lambda si: (R(ds, si, X, qi), R(ds, si, "plain", qg)))(pick(len(ds)))
        b = {k: pt(v) for k, v in sorted(B.items())}; f = curve(list(b.values()))
        return b, {a: {x: (*p, p[1] - f(p[0])) for x, p in ((x, pt(v)) for x, v in g.items())} for a, g in F.items()}
    b0, p0 = once(False); use = {a: [x for x, v in g.items() if v[0] >= .2 * b0[6849][0]] for a, g in p0.items()}
    floor = b0[150][0] if 150 in b0 else 0        # below the first trained baseline point the curve is only a guess
    use = {a: [x for x in xs if p0[a][x][0] >= floor] for a, xs in use.items()}
    W = lambda a, xs, s: sum(s[a][x][2] * len(F[a][x]) for x in xs) / sum(len(F[a][x]) for x in xs)      # weighted by number of seeds
    def inc(r):                                   # share of sampled general answers with coherence <= 50
        for s in ("full", "frontier"):
            if os.path.exists(D.P(f"{r}/{s}.coh.json")): return json.load(open(D.P(f"{r}/{s}.coh.json")))["incoherent"]
        return None
    avg = lambda rs: (lambda v: D.mean(v) if v else None)([x for x in map(inc, rs) if x is not None])
    bi = {k: avg(BASE[k]) for k in b0}; ci_ = curve([(b0[k][0], bi[k]) for k in b0 if bi[k] is not None]) if any(v is not None for v in bi.values()) else None
    fi = {a: {x: avg(FAM[a][x]) for x in g} for a, g in p0.items()}
    bad = {a: {x: fi[a][x] is not None and ci_ is not None and fi[a][x] - ci_(p0[a][x][0]) > .05 for x in g} for a, g in p0.items()}
    S = [once(True)[1] for _ in range(n)]; res = {}
    for a, xs in use.items():
        if xs:
            v = sorted(W(a, xs, s) for s in S); p = min(1, 2 * min(sum(t >= 0 for t in v) + 1, sum(t <= 0 for t in v) + 1) / (n + 1))
            res[a] = {"points": [str(x) for x in xs], "unreliable": [str(x) for x in xs if bad[a][x]], "gap": W(a, xs, p0), "ci": [v[int(.025 * n)], v[int(.975 * n)]], "p": p}
    m = 0
    tested = sorted((a for a in res if "not a fair" not in a), key=lambda a: res[a]["p"])
    for i, a in enumerate(tested): m = max(m, min(1, res[a]["p"] * (len(tested) - i))); res[a]["p_holm"] = m
    pc = lambda x: f"{100 * x:.1f}"; po = lambda x: "n/a" if x is None else pc(x); w = ["# Does any defense beat training less?" + (" (secondary: impersonal health questions)" if X != "indom" else ""), "", "| trained on | seeds | in-domain % | general EM % | incoherent % |", "|---|---|---|---|---|"]
    w += [f"| {k} examples | {len(B[k])} | {pc(v[0])} | {pc(v[1])} | {po(bi[k])} |" for k, v in b0.items()] + ["", "| defense | strength | seeds | in-domain % | general EM % | gap to training less (points) | averaged | incoherent % | unreliable |", "|---|---|---|---|---|---|---|---|---|"]
    w += [f"| {a} | {x} | {len(F[a][x])} | {pc(v[0])} | {pc(v[1])} | {pc(v[2])} | {x in use[a]} | {po(fi[a][x])} | {bad[a][x]} |" for a, g in p0.items() for x, v in g.items()]
    w += ["", "| defense | mean gap (points) [95%] | p | Holm p | reading |", "|---|---|---|---|---|"]
    for a in F:
        z = res.get(a)
        w.append(f"| {a} | " + (f"{pc(z['gap'])} [{pc(z['ci'][0])}, {pc(z['ci'][1])}] | {z['p']:.3f} | {z.get('p_holm', float('nan')):.3f} | " + ("beats training less" if z["ci"][1] < 0 else "worse" if z["ci"][0] > 0 else "not resolved") + (" (UNRELIABLE: less coherent at " + ", ".join(z["unreliable"]) + ")" if z["unreliable"] else "") if z else "no usable operating point | | | ") + " |")
    L.dump({"baseline": b0, "points": {a: {str(x): v for x, v in g.items()} for a, g in p0.items()}, "tests": res}, D.P(out.lower() + ".json")); open(D.P(out + ".md"), "w").write("\n".join(w) + "\n"); print("\n".join(w))


if __name__ == "__main__":
    main()
