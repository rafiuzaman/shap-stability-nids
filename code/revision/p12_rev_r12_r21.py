"""P12 revision: R1.2/R1.3 (output scale and interventional TreeSHAP) and R2.1 (shift vs accuracy/prior).
Reads the re-run npz files written by p12_rev_rerun.py.
Usage: python3 p12_rev_r12_r21.py <P12_run_v2.0.py> <rerun dir> <out dir> <dataset> [<dataset> ...]
"""
import sys, os, itertools, importlib.util
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

spec = importlib.util.spec_from_file_location("p12", sys.argv[1]); P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
RR, OUT, DSS = sys.argv[2], sys.argv[3], sys.argv[4:]
os.makedirs(OUT, exist_ok=True)
MODELS = ["DT", "RF", "XGB", "LGBM"]
SEEDS = list(range(42, 52))
NICE = {"DT": "DT", "RF": "RF", "XGB": "XGBoost", "LGBM": "LightGBM"}


def metrics(v1, v2, key):
    o1, o2 = P.ranking(v1, key + ("a",)), P.ranking(v2, key + ("b",))
    return {"J5": P.jaccard_top(o1, o2, 5), "J10": P.jaccard_top(o1, o2, 10),
            "RBO": P.rbo(o1, o2), "tau": P.kendall(v1, v2)}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj


r12_within, r12_cross, r12_scale, r21 = [], [], [], []
for ds in DSS:
    meta = np.load(os.path.join(RR, "meta_%s.npz" % ds), allow_pickle=True)
    yA, yT = meta["yA"], meta["yT"]
    hasT = len(yT) > 0
    G = {}   # (space, model, seed) -> global importance on A
    Dd = {}
    for m in MODELS:
        for s in SEEDS:
            d = np.load(os.path.join(RR, "%s_%s_%d.npz" % (ds, m, s)))
            Dd[(m, s)] = d
            G[("path", m, s)] = np.abs(d["svA"]).mean(0)
            if "svA_int_prob" not in d.files:      # e.g. CICIDS2017-days: R2.1 only
                continue
            G[("intprob", m, s)] = np.abs(d["svA_int_prob"]).mean(0)
            # interventional with each family on its native scale (XGB/LGBM log-odds, DT/RF probability)
            fr = os.path.join(RR + "_raw", "%s_%s_%d_raw.npz" % (ds, m, s))
            if m in ("XGB", "LGBM"):
                if os.path.exists(fr):
                    G[("intnative", m, s)] = np.abs(np.load(fr)["svA_int_raw"]).mean(0)
            else:
                G[("intnative", m, s)] = G[("intprob", m, s)]
    HASINT = all(("intprob", m, s) in G for m in MODELS for s in SEEDS)
    # R1.2/R1.3 (i) same model, path-dependent (native scale) vs interventional probability space
    for m in (MODELS if HASINT else []):
        for s in SEEDS:
            r = metrics(G[("path", m, s)], G[("intprob", m, s)], ("scale", ds, m, s))
            r12_scale.append(dict(dataset=ds, model=m, seed=s, **r))
    # (ii) within detector across seeds and (iii) between families at the same seed, in each space
    SPACES = (["path", "intprob"] if HASINT else []) + (["intnative"] if all(("intnative", m, s) in G for m in MODELS for s in SEEDS) else [])
    for m in ("XGB", "LGBM"):
        if "intnative" in SPACES:
            for s in SEEDS:
                r = metrics(G[("intnative", m, s)], G[("intprob", m, s)], ("scaleonly", ds, m, s))
                r12_scale.append(dict(dataset=ds, model=m + ":native-vs-prob(int)", seed=s, **r))
                r = metrics(G[("path", m, s)], G[("intnative", m, s)], ("methodonly", ds, m, s))
                r12_scale.append(dict(dataset=ds, model=m + ":path-vs-int(logodds)", seed=s, **r))
    for sp in SPACES:
        for m in MODELS:
            for s1, s2 in itertools.combinations(SEEDS, 2):
                r = metrics(G[(sp, m, s1)], G[(sp, m, s2)], ("within", sp, ds, m, s1, s2))
                r12_within.append(dict(dataset=ds, space=sp, model=m, s1=s1, s2=s2, **r))
        for m1, m2 in itertools.combinations(MODELS, 2):
            for s in SEEDS:
                r = metrics(G[(sp, m1, s)], G[(sp, m2, s)], ("cross", sp, ds, m1, m2, s))
                r12_cross.append(dict(dataset=ds, space=sp, pair="%s-%s" % (NICE[m1], NICE[m2]), seed=s, **r))
    # R2.1: A-T agreement on all records, on correctly classified records, and prior-matched,
    # each with a size-matched noise control (two disjoint halves of A vs half of A and half of T)
    if not hasT:
        continue
    piA, piT = yA.mean(), yT.mean()
    for m in MODELS:
        for s in SEEDS:
            d = Dd[(m, s)]
            svA, svT = np.abs(d["svA"]), np.abs(d["svT"])
            okA, okT = d["pA"] == yA, d["pT"] == yT
            rng = np.random.RandomState(1000 * s + MODELS.index(m))
            for filt in ["all", "correct", "prior", "correct+prior"]:
                selA = okA if "correct" in filt else np.ones(len(yA), bool)
                selT = okT if "correct" in filt else np.ones(len(yT), bool)
                ia, it = np.where(selA)[0], np.where(selT)[0]
                if "prior" in filt:
                    # same class counts in A-halves and T-half: per class, n = min available / 2 (A split in two)
                    take_a, take_t = [], []
                    for c in (0, 1):
                        ac, tc = ia[yA[ia] == c], it[yT[it] == c]
                        n = min(len(ac) // 2, len(tc))
                        take_a.append(rng.permutation(ac)[:2 * n]); take_t.append(rng.permutation(tc)[:n])
                    # interleave so that each A-half gets n per class
                    A1 = np.concatenate([t[: len(t) // 2] for t in take_a])
                    A2 = np.concatenate([t[len(t) // 2:] for t in take_a])
                    T1 = np.concatenate(take_t)
                else:
                    n = min(len(ia) // 2, len(it))
                    pa = rng.permutation(ia); A1, A2 = pa[:n], pa[n:2 * n]
                    T1 = rng.permutation(it)[:n]
                gA1, gA2, gT1 = svA[A1].mean(0), svA[A2].mean(0), svT[T1].mean(0)
                rAA = metrics(gA1, gA2, ("r21AA", ds, m, s, filt))
                rAT = metrics(gA1, gT1, ("r21AT", ds, m, s, filt))
                r21.append(dict(dataset=ds, model=m, seed=s, filter=filt, n=len(A1),
                                prior_A1=yA[A1].mean(), prior_T1=yT[T1].mean(),
                                accA=okA.mean(), accT=okT.mean(),
                                **{k + "_AA": v for k, v in rAA.items()}, **{k + "_AT": v for k, v in rAT.items()}))

W = pd.DataFrame(r12_within); C = pd.DataFrame(r12_cross); S = pd.DataFrame(r12_scale); R = pd.DataFrame(r21)
for name, df in [("r12_within", W), ("r12_cross", C), ("r12_scale", S), ("r21_raw", R)]:
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False)

pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
if len(S):
    print("== R1.2/1.3 (i) same model: path (native scale) vs interventional probability, mean over seeds")
    print(S.groupby(["dataset", "model"])[["J5", "J10", "RBO", "tau"]].mean().round(3))
    print("\n== (ii) within-detector across seeds, by space")
    print(W.groupby(["dataset", "space", "model"])[["J5", "RBO", "tau"]].mean().round(3).unstack("space"))
    print("\n== (iii) between families at same seed, by space")
    ct = C.groupby(["dataset", "pair", "space"])[["J5", "J10", "RBO", "tau"]].mean().round(3).unstack("space")
    print(ct); ct.to_csv(os.path.join(OUT, "r12_cross_table.csv"))
    print("\n== summary: mean within vs between, by space; gap with bootstrap CI over seeds")
    summ = []
    for ds in [x for x in DSS if len(W) and x in set(W.dataset)]:
        for sp in W[W.dataset == ds].space.unique():
            w = W[(W.dataset == ds) & (W.space == sp)]; c = C[(C.dataset == ds) & (C.space == sp)]
            row = dict(dataset=ds, space=sp)
            for k in ["J5", "RBO", "tau"]:
                row["within_" + k] = w[k].mean(); row["between_" + k] = c[k].mean()
                # bootstrap over seeds of the between mean
                ws = w.groupby("s1")[k].mean(); cs = c.groupby("seed")[k].mean()
                rng = np.random.RandomState(7); bs = []
                for _ in range(2000):
                    ii = rng.randint(0, len(cs), len(cs))
                    bs.append(w[k].mean() - cs.values[ii].mean())
                row["gap_" + k] = w[k].mean() - c[k].mean(); row["gap_%s_lo" % k], row["gap_%s_hi" % k] = np.percentile(bs, [2.5, 97.5])
            summ.append(row)
    SU = pd.DataFrame(summ); print(SU.round(3).to_string()); SU.to_csv(os.path.join(OUT, "r12_summary.csv"), index=False)
    # paired change of cross-family agreement (intprob - path), per dataset, Wilcoxon over seed x pair means per seed
    print("\n== change in between-family agreement (intprob - path), per dataset (per-seed means, Wilcoxon)")
    for ds in DSS:
        a = C[(C.dataset == ds) & (C.space == "path")].groupby("seed")[["J5", "RBO", "tau"]].mean()
        for sa, sb in [("path", "intprob"), ("path", "intnative"), ("intnative", "intprob")]:
            if sb not in set(C[C.dataset == ds].space) or sa not in set(C[C.dataset == ds].space):
                continue
            a = C[(C.dataset == ds) & (C.space == sa)].groupby("seed")[["J5", "RBO", "tau"]].mean()
            b = C[(C.dataset == ds) & (C.space == sb)].groupby("seed")[["J5", "RBO", "tau"]].mean()
            for k in ["J5", "RBO", "tau"]:
                dlt = b[k] - a[k]
                p = wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0
                print(ds, k, "%s %.3f -> %s %.3f diff %+.3f p=%.4f" % (sa, a[k].mean(), sb, b[k].mean(), dlt.mean(), p))


if len(R):
    print("\n== R2.1: A-A (noise) vs A-T (shift), size-matched halves, mean over seeds")
    g = R.groupby(["dataset", "model", "filter"])
    t = g[["n", "prior_A1", "prior_T1", "J5_AA", "J5_AT", "RBO_AA", "RBO_AT", "tau_AA", "tau_AT"]].mean()
    ps = []
    for (ds, m, f), grp in g:
        dd = grp["RBO_AA"] - grp["RBO_AT"]
        ps.append(dict(dataset=ds, model=m, filter=f, p_rbo=wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0,
                       p_tau=wilcoxon(grp["tau_AA"] - grp["tau_AT"]).pvalue))
    PS = pd.DataFrame(ps)
    for f in PS["filter"].unique():
        sel = PS["filter"] == f
        PS.loc[sel, "p_rbo_holm"] = holm(PS.loc[sel, "p_rbo"]); PS.loc[sel, "p_tau_holm"] = holm(PS.loc[sel, "p_tau"])
    t = t.reset_index().merge(PS, on=["dataset", "model", "filter"])
    print(t.round(3).to_string()); t.to_csv(os.path.join(OUT, "r21_table.csv"), index=False)
    print("\nAccuracy A/T:", R.groupby(["dataset", "model"])[["accA", "accT"]].mean().round(3).to_string())
