"""P12 revision: analysis of the extra robustness runs (18 Dec 2026).
  PI  : permutation importance -- within-detector (across seeds) vs between-family (same seed) agreement, and SHAP vs PI
  HP  : hyperparameter settings -- across settings of one family (same seed) vs across seeds (same setting) vs between families
  SEED: new seeds 52-71 -- z5 from seeds 42-51 against top-5 Jaccard within the independent blocks 52-61 and 62-71
Usage: python3 p12_rev_extra_analysis.py <P12_run_v2.0.py> <results_v2.0 dir> <out dir> --extra DIR [DIR ...] --seeds DIR [DIR ...]
"""
import sys, os, itertools, importlib.util, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr

spec = importlib.util.spec_from_file_location("p12", sys.argv[1]); P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
RV, OUT = sys.argv[2], sys.argv[3]
args = sys.argv[4:]
EXTRA = args[args.index("--extra") + 1: args.index("--seeds")] if "--extra" in args else []
SEEDDIRS = args[args.index("--seeds") + 1:] if "--seeds" in args else []
os.makedirs(OUT, exist_ok=True)
MODELS = ["DT", "RF", "XGB", "LGBM"]; DS = ["NSL-KDD", "UNSW-NB15", "CICIDS2017"]
NICE = {"DT": "DT", "RF": "RF", "XGB": "XGBoost", "LGBM": "LightGBM"}
SEEDS = list(range(42, 52))
VARS = {"DT": ["d8", "dNone"], "RF": ["d8", "dNone"], "XGB": ["d3", "d10"], "LGBM": ["l15", "l127"]}


def metrics(v1, v2, key):
    o1, o2 = P.ranking(np.asarray(v1, float), key + ("a",)), P.ranking(np.asarray(v2, float), key + ("b",))
    return {"J5": P.jaccard_top(o1, o2, 5), "RBO": P.rbo(o1, o2), "tau": P.kendall(np.asarray(v1, float), np.asarray(v2, float))}


def find(name):
    for d in EXTRA:
        f = os.path.join(d, name)
        if os.path.exists(f):
            return f
    return None


G = pd.concat([pd.read_csv(f"{RV}/seed_{s}/global_importance.csv") for s in SEEDS])
G = G[G["sample"] == "A"]
pi_w, pi_b, pi_s, hp_rows, hp_perf = [], [], [], [], []
for ds in DS:
    fm = find(f"meta_{ds}.npz")
    if fm is None:
        continue
    feats = list(np.load(fm, allow_pickle=True)["features"])
    base = {(m, s): G[(G.dataset == ds) & (G.model == m) & (G.seed == s)].set_index("feature").loc[feats, "mean_abs_shap"].values
            for m in MODELS for s in SEEDS}
    # ---------- PI
    PI = {}
    for m in MODELS:
        for s in SEEDS:
            f = find(f"perm_{ds}_{m}_{s}.npz")
            if f:
                z = np.load(f); PI[(m, s)] = z["pi_mean"]
                pi_s.append(dict(dataset=ds, model=m, seed=s, **metrics(z["pi_mean"], base[(m, s)], ("pishap", ds, m, s))))
    if len(PI) == 40:
        for m in MODELS:
            for a, b in itertools.combinations(SEEDS, 2):
                pi_w.append(dict(dataset=ds, model=m, s1=a, s2=b, **metrics(PI[(m, a)], PI[(m, b)], ("piw", ds, m, a, b))))
        for m1, m2 in itertools.combinations(MODELS, 2):
            for s in SEEDS:
                pi_b.append(dict(dataset=ds, pair=f"{NICE[m1]}-{NICE[m2]}", seed=s, **metrics(PI[(m1, s)], PI[(m2, s)], ("pib", ds, m1, m2, s))))
    # ---------- HP
    H = {}
    for m in MODELS:
        for v in VARS[m]:
            for s in SEEDS:
                f = find(f"hp_{ds}_{m}_{v}_{s}.npz")
                if f:
                    z = np.load(f); H[(m, v, s)] = z["shapA"]
                    hp_perf.append(dict(dataset=ds, model=m, setting=v, seed=s, acc_ho=float(z["acc_ho"]), f1_ho=float(z["f1_ho"])))
        for s in SEEDS:
            H[(m, "base", s)] = base[(m, s)]
    if all((m, v, s) in H for m in MODELS for v in VARS[m] for s in SEEDS):
        for m in MODELS:
            sets = ["base"] + VARS[m]
            for s in SEEDS:   # across settings, same seed
                for a, b in itertools.combinations(sets, 2):
                    hp_rows.append(dict(dataset=ds, kind="across settings (same family, same seed)", model=m, a=a, b=b, seed=s,
                                        **metrics(H[(m, a, s)], H[(m, b, s)], ("hps", ds, m, a, b, s))))
            for v in sets:    # across seeds, same setting
                for a, b in itertools.combinations(SEEDS, 2):
                    hp_rows.append(dict(dataset=ds, kind="across seeds (same family, same setting)", model=m, a=v, b=v, seed=f"{a}-{b}",
                                        **metrics(H[(m, v, a)], H[(m, v, b)], ("hpw", ds, m, v, a, b))))
        for m1, m2 in itertools.combinations(MODELS, 2):   # between families: every setting of m1 vs every setting of m2
            for v1 in ["base"] + VARS[m1]:
                for v2 in ["base"] + VARS[m2]:
                    for s in SEEDS:
                        hp_rows.append(dict(dataset=ds, kind="between families (any settings, same seed)", model=f"{m1}-{m2}", a=v1, b=v2, seed=s,
                                            **metrics(H[(m1, v1, s)], H[(m2, v2, s)], ("hpb", ds, m1, m2, v1, v2, s))))

pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
rep = open(os.path.join(OUT, "extra_report.txt"), "w")
def out(x):
    print(x); rep.write(str(x) + "\n")

if pi_w:
    W, B, S = pd.DataFrame(pi_w), pd.DataFrame(pi_b), pd.DataFrame(pi_s)
    W.to_csv(f"{OUT}/pi_within.csv", index=False); B.to_csv(f"{OUT}/pi_between.csv", index=False); S.to_csv(f"{OUT}/pi_vs_shap.csv", index=False)
    out("== PI: within-detector (across seeds) vs between families (same seed), mean; gap CI from bootstrap over seeds")
    for ds in W.dataset.unique():
        w, b = W[W.dataset == ds], B[B.dataset == ds]
        line = [ds]
        for k in ["J5", "RBO", "tau"]:
            bs = b.groupby("seed")[k].mean().values; rng = np.random.RandomState(7)
            boot = [w[k].mean() - bs[rng.randint(0, len(bs), len(bs))].mean() for _ in range(2000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            line.append(f"{k}: within {w[k].mean():.3f} between {b[k].mean():.3f} gap {w[k].mean() - b[k].mean():+.3f} [{lo:+.3f},{hi:+.3f}]")
        out(" | ".join(line))
    out("\nPI within by model:\n" + str(W.groupby(["dataset", "model"])[["J5", "RBO", "tau"]].mean().round(3)))
    out("\nPI between by pair:\n" + str(B.groupby(["dataset", "pair"])[["J5", "RBO", "tau"]].mean().round(3)))
    out("\nSame model, PI vs path SHAP:\n" + str(S.groupby(["dataset", "model"])[["J5", "RBO", "tau"]].mean().round(3)))
if hp_rows:
    HPd = pd.DataFrame(hp_rows); HPd.to_csv(f"{OUT}/hp_pairs.csv", index=False); pd.DataFrame(hp_perf).to_csv(f"{OUT}/hp_perf.csv", index=False)
    out("\n== HP: agreement by kind of comparison (mean)")
    out(str(HPd.groupby(["dataset", "kind"])[["J5", "RBO", "tau"]].mean().round(3)))
    out("\nHP across settings by family:\n" + str(HPd[HPd.kind.str.startswith("across settings")].groupby(["dataset", "model"])[["J5", "RBO", "tau"]].mean().round(3)))
    out("\nHP held-out performance of the extra settings:\n" + str(pd.DataFrame(hp_perf).groupby(["dataset", "model", "setting"])[["acc_ho", "f1_ho"]].mean().round(4)))

# ---------- SEED: out-of-sample test of z5 on new, independent seed blocks
rows = []
for d in SEEDDIRS:
    for f in glob.glob(os.path.join(d, "seed_*", "global_importance.csv")):
        rows.append(pd.read_csv(f))
if rows:
    N = pd.concat(rows + [G.assign()]).drop_duplicates(subset=["dataset", "model", "seed", "sample", "feature"])
    N = N[N["sample"] == "A"]
    share = lambda X: X.div(X.sum(axis=1), axis=0)
    def topk(v, k, rng):
        key = np.lexsort((rng.rand(len(v)), -np.asarray(v))); return set(key[:k])
    def j5(S, seeds):
        rng = np.random.RandomState(7)
        return float(np.mean([len(topk(S.loc[a].values, 5, rng) & topk(S.loc[b].values, 5, rng)) /
                              len(topk(S.loc[a].values, 5, rng) | topk(S.loc[b].values, 5, rng)) for a, b in itertools.combinations(seeds, 2)]))
    def z5(S, seeds):
        X = S.loc[seeds]; mu, sd = X.mean(), X.std(ddof=1); o = mu.sort_values(ascending=False).index
        return float((mu[o[4]] - mu[o[5]]) / np.sqrt(sd[o[4]] ** 2 + sd[o[5]] ** 2))
    B1, B2, B3 = SEEDS, list(range(52, 62)), list(range(62, 72))
    zr = []
    for ds in DS:
        fam = {}
        for m in MODELS:
            g = N[(N.dataset == ds) & (N.model == m)].pivot(index="seed", columns="feature", values="mean_abs_shap")
            fam[m] = share(g)
        for m in MODELS + ["Consensus"]:
            S = fam[m] if m != "Consensus" else sum(fam[x] for x in MODELS) / 4
            have = set(S.dropna().index)
            r = dict(dataset=ds, model=m, n_seeds=len(have))
            for name, blk in [("42-51", B1), ("52-61", B2), ("62-71", B3)]:
                if set(blk) <= have:
                    r["z5_" + name] = z5(S, blk); r["J5_" + name] = j5(S, blk)
            zr.append(r)
    Z = pd.DataFrame(zr); Z.to_csv(f"{OUT}/seed_blocks.csv", index=False)
    out("\n== SEED blocks (z5 and mean pairwise top-5 Jaccard within each block of 10 seeds)\n" + Z.round(3).to_string(index=False))
    D = Z[Z.model != "Consensus"].dropna()
    for zb, jb in [("z5_42-51", "J5_52-61"), ("z5_42-51", "J5_62-71"), ("z5_52-61", "J5_62-71"), ("z5_42-51", "J5_42-51")]:
        if zb in D and jb in D:
            r = spearmanr(D[zb], D[jb]); out(f"{zb} -> {jb}: Spearman rho = {r.statistic:.3f}, p = {r.pvalue:.4f} (n = {len(D)})")
    if {"z5_42-51", "z5_52-61", "z5_62-71"} <= set(D.columns):
        same = ((D["z5_42-51"] < 1) == (D["z5_52-61"] < 1)) & ((D["z5_42-51"] < 1) == (D["z5_62-71"] < 1))
        out(f"cases classified the same way (z5 < 1) in all three blocks: {same.mean():.2f}")
        for c in (0.75, 1.0, 1.25):
            lo, hi = D[D["z5_42-51"] < c], D[D["z5_42-51"] >= c]
            out(f"threshold {c}: z5(42-51) < c -> mean J5 in new blocks {lo[['J5_52-61','J5_62-71']].values.mean():.3f} (n={len(lo)}); "
                f">= c -> {hi[['J5_52-61','J5_62-71']].values.mean():.3f} (n={len(hi)})")
rep.close()
