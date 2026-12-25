"""P12 revision 4: check of the numbers printed in the paper against the deposited result files.
Every numeric cell of Tables 4 to 11, A1 and A2 and the numbers quoted in the running text of Sections 3 to 5 are
recomputed from the files of this repository and compared with the printed value, which must equal the recomputed
value after a single rounding. The agreement measures (top-k Jaccard, RBO, Kendall tau), the boundary gap, the
consensus and the Holm correction are written again here, so the check does not depend on the scripts that made the tables.
The printed table cells are in results/revision/check_v1/printed_tables.csv, copied by program from the manuscript.
Usage: python3 code/revision/p12_rev_check_numbers.py [out dir]     (about half a minute; no dataset is needed)
Output: check_tables.csv and check_text.csv; the last line prints the number of mismatches.
"""
import os, sys, glob, itertools, zlib
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, "results", ""); V1 = R + "revision/check_v1/"
OUT = sys.argv[1] if len(sys.argv) > 1 else V1
os.makedirs(OUT, exist_ok=True)
DS = ["NSL-KDD", "UNSW-NB15", "CICIDS2017"]; MS = ["DT", "RF", "XGB", "LGBM"]; SEEDS = list(range(42, 52))
CODE = {"DT": "DT", "RF": "RF", "XGBoost": "XGB", "LightGBM": "LGBM", "Consensus": "Consensus", "Random": "Random"}
pairs = itertools.combinations


# ------------------------------------------------------------------ measures
def order(v, key):
    """features from most to least important; exact ties in the random order that the experiment fixed for this key"""
    r = np.random.RandomState(zlib.crc32("|".join(map(str, key)).encode()) % 2 ** 31)
    return np.lexsort((r.rand(len(v)), -np.asarray(v)))


def jac(a, b, k):
    a, b = set(a[:k]), set(b[:k])
    return len(a & b) / len(a | b)


def rbo(a, b, p=0.9):
    n = len(a); pa, pb = np.empty(n, int), np.empty(n, int); pa[a] = np.arange(n); pb[b] = np.arange(n)
    d = np.arange(1, n + 1); x = np.searchsorted(np.sort(np.maximum(pa, pb)), d - 1, side="right")
    return x[-1] / n * p ** n + (1 - p) / p * np.sum(x / d * p ** d)


def agree(u, v, ku, kv):
    a, b = order(u, ku), order(v, kv); t = kendalltau(u, v)[0]
    return {"J5": jac(a, b, 5), "J10": jac(a, b, 10), "J20": jac(a, b, 20), "RBO": rbo(a, b), "tau": 0.0 if np.isnan(t) else t}


def share(p):
    return p.div(p.sum(axis=1), axis=0)


def gap(s, k=5):
    mu, sd = s.mean(), s.std(ddof=1); o = mu.sort_values(ascending=False).index
    return (mu[o[k - 1]] - mu[o[k]]) / np.hypot(sd[o[k - 1]], sd[o[k]])


def holm(p):
    p = np.asarray(p, float); i = np.argsort(p); q = np.empty(len(p))
    q[i] = np.minimum(1, np.maximum.accumulate(p[i] * (len(p) - np.arange(len(p)))))
    return q


# ------------------------------------------------------------------ data


G = pd.concat([pd.read_csv(f"{R}main_seeds_42-51/seed_{s}/global_importance.csv") for s in SEEDS])
V = {(d, m, s): g.pivot(index="seed", columns="feature", values="mean_abs_shap")[list(g[g.seed == SEEDS[0]].feature)]      # features in file order
     for (d, m, s), g in G.groupby(["dataset", "model", "sample"])}
PF = pd.concat([pd.read_csv(f"{R}main_seeds_42-51/seed_{s}/performance.csv") for s in SEEDS])
F1 = PF.groupby(["dataset", "model", "eval_set"]).f1_attack.agg(["mean", "std"])
RB = pd.read_csv(R + "main_seeds_42-51/summary/random_baseline.csv").set_index("dataset")
BT = pd.read_csv(R + "tables/bootstrap.csv"); T8 = pd.read_csv(R + "tables/robust_table.csv")
CS = pd.read_csv(R + "revision/clean_test_v1/clean_shift_table.csv")
CP = pd.read_csv(R + "revision/clean_test_v1/clean_performance.csv").set_index(["dataset", "model"])
OV = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R + "revision/audit_v1/overlap_*.csv"))]).set_index(["dataset", "partition"])
at = lambda d, m, s="A": V[(d, m, s)]
W = {(d, m): pd.DataFrame([agree(at(d, m).loc[a].values, at(d, m).loc[b].values, (d, m, a, "A"), (d, m, b, "A")) for a, b in pairs(SEEDS, 2)]) for d in DS for m in MS}
C = {(d, a, b): pd.DataFrame([agree(at(d, a).loc[s].values, at(d, b).loc[s].values, (d, a, s, "A"), (d, b, s, "A")) for s in SEEDS]) for d in DS for a, b in pairs(MS, 2)}
SH = {(d, m): [pd.DataFrame([agree(at(d, m).loc[s].values, at(d, m, x).loc[s].values, (d, m, s, "A"), (d, m, s, x)) for s in SEEDS]) for x in "BT"]
      for d in DS[:2] for m in MS}
cons = lambda d, s: sum(share(at(d, m)).loc[s].mean() for m in MS) / 4
topk = lambda d, m, s, k: set(at(d, m).columns[order(at(d, m).loc[s].values, (d, m, s, "A"))[:k]])


def averaged(f, m, key):
    """agreement between importances averaged over disjoint sets of m seeds (the pairs of code/analysis/agg.py)"""
    c = list(pairs(SEEDS, m)); p = [(a, b) for a in c for b in c if a < b and not set(a) & set(b)]; r = np.random.RandomState(7)
    if len(p) > 300:
        p = [p[i] for i in r.choice(len(p), 300, replace=False)]
    v = {x: f(list(x)) for x in c}
    return pd.DataFrame([agree(v[a], v[b], (*key, m, a, b, "a"), (*key, m, a, b, "b")) for a, b in p]).mean()


LOC = {}
for d in DS:
    for m in MS:
        o = []
        for s in SEEDS:
            a = np.abs(np.load(f"{R}main_seeds_42-51/seed_{s}/local_{d}_{m}.npz")["shap"]).astype(float)
            tie = np.random.RandomState(zlib.crc32(f"local|{d}|{m}|{s}".encode()) % 2 ** 31).rand(*a.shape); t = np.lexsort((tie, -a), axis=1)[:, :5]
            z = np.zeros(a.shape, bool); np.put_along_axis(z, t, True, 1); o.append(z)
        LOC[d, m] = np.array(o)
lj = lambda p, q: (p & q).sum(1) / (p | q).sum(1)

# ------------------------------------------------------------------ tables: {(table, dataset, row, column): value}
T = {}
for d in DS:
    ev = [("held-out", "held-out")] + ([("test", "official test")] if d != "CICIDS2017" else [])
    for m in MS:
        for n, e in ev:
            T["4", d, m, n + " mean"], T["4", d, m, n + " sd"] = F1.loc[(d, m, e), "mean"], F1.loc[(d, m, e), "std"]
        for k in ("J5", "J10", "J20", "RBO", "tau"):
            T["5", d, m, k] = W[d, m][k].mean()
        for k in (5, 10, 20):
            for n in (3, 10):
                T["6", d, m, f"INT{k}, {n} runs"] = len(set.intersection(*[topk(d, m, s, k) for s in SEEDS[:n]])) / k
        f = lambda s, d=d, m=m: at(d, m).loc[s].mean().sort_index().values
        q = {n: averaged(f, n, (d, m)) for n in (1, 3, 5)}
        per = np.mean([lj(LOC[d, m][i], LOC[d, m][j]) for i, j in pairs(range(10), 2)], axis=0)
        T["10", d, m, "across seeds"], T["10", d, m, "records below 0.5 (%)"] = per.mean(), 100 * (per < 0.5).mean()
        T["10", d, m, "across detectors"] = np.mean([lj(LOC[d, m][i], LOC[d, n][i]).mean() for i in range(10) for n in MS if n != m])
        T["10", d, m, "random"] = RB.loc[d, "local_jaccard@5"]
        z = gap(share(at(d, m)))
        for n, k in ((1, "J5"), (3, "J5"), (5, "J5"), (1, "RBO"), (5, "RBO")):
            T["11", d, m, f"{k}, m = {n}"] = q[n][k]
        T["11", d, m, "z5"] = z
    f = lambda s, d=d: cons(d, s).sort_index().values
    q = {n: averaged(f, n, (d, "cons")) for n in (1, 3, 5)}
    for n, k in ((1, "J5"), (3, "J5"), (5, "J5"), (1, "RBO"), (5, "RBO")):
        T["11", d, "Consensus", f"{k}, m = {n}"] = q[n][k]
    T["11", d, "Consensus", "z5"] = gap(pd.DataFrame({s: cons(d, [s]) for s in SEEDS}).T)
    for k, c in (("J5", "jaccard@5"), ("J10", "jaccard@10"), ("J20", "jaccard@20"), ("RBO", "rbo"), ("tau", "kendall_tau")):
        T["5", d, "Random", k] = RB.loc[d, c]
    for k in (5, 10, 20):
        for n in (3, 10):
            T["6", d, "Random", f"INT{k}, {n} runs"] = RB.loc[d, f"exai@{k}_N{n}"]
    for a, b in pairs(MS, 2):
        for k in ("J5", "J10", "J20", "RBO", "tau"):
            T["7", d, a + "-" + b, k] = C[d, a, b][k].mean()
for r in T8.itertuples():
    for k, v in (("J5 within", r.within_J5), ("J5 between", r.between_J5), ("RBO within", r.within_RBO), ("RBO between", r.between_RBO),
                 ("RBO gap", r.gap_RBO), ("CI low", r.lo), ("CI high", r.hi)):
        T["8", r.dataset, r.method, k] = v
for d in DS[:2]:
    for m in MS:
        ab, a_t = SH[d, m]
        for k in ("J5", "RBO", "tau"):
            T["9", d, m, k + " A-B"], T["9", d, m, k + " A-T"] = ab[k].mean(), a_t[k].mean()
        g = lambda c, t: CS[(CS.dataset == d) & (CS.model == m) & (CS.metric == c) & (CS.test_sample == t)].A_T.iloc[0]
        for k, v in (("F1 all", CP.f1_full_mean[d, m]), ("F1 clean", CP.f1_clean_mean[d, m]), ("RBO all", g("rbo", "full")), ("RBO clean", g("rbo", "overlap-free")),
                     ("tau all", g("kendall_tau", "full")), ("tau clean", g("kendall_tau", "overlap-free"))):
            T["A2", d, m, k] = v
for d, p in OV.index:
    o = OV.loc[(d, p)]
    if p == "held-out":
        T["A1", d, p, "rows"], T["A1", d, p, "in training"] = o["rows"], o.in_training_features
    else:
        for k, v in (("rows", o["rows"]), ("in training", o.in_training_features), ("in training (%)", 100 * o.in_training_features / o["rows"]),
                     ("in training, same label", o.in_training_features_and_label), ("in training, same label (%)", 100 * o.in_training_features_and_label / o["rows"]),
                     ("in held-out", o.in_held_out_features)):
            T["A1", d, p, k] = v


def dec(s):
    return len(s.split(".")[1]) if "." in s else 0


def same(printed, value):
    """equal after one rounding; a value exactly on a rounding boundary may go either way"""
    return abs(float(printed) - float(value)) <= 0.5 * 10.0 ** -dec(printed) + 1e-9


PT = pd.read_csv(V1 + "printed_tables.csv", dtype=str)
PT["recomputed"] = [T[tuple(r)] for r in PT[["table", "dataset", "row", "column"]].values]
PT["match"] = [same(a, b) for a, b in zip(PT.printed, PT.recomputed)]
left = set(T) - set(map(tuple, PT[["table", "dataset", "row", "column"]].values))
assert not left, left
PT.to_csv(os.path.join(OUT, "check_tables.csv"), index=False)

# ------------------------------------------------------------------ running text: section, statement, printed, recomputed
X = []
add = lambda sec, what, printed, value: X.append((sec, what, printed, float(value)))


def rng(sec, what, lo, hi, values):
    v = [float(x) for x in values]; add(sec, what + ", lowest", lo, min(v)); add(sec, what + ", highest", hi, max(v))


w5 = [W[d, m].J5.mean() for d in DS for m in MS]; f1 = lambda d, e: [F1.loc[(d, m, e), "mean"] for m in MS]
rng("Abstract, 4.2", "RBO within a detector", "0.84", "0.94", [W[d, m].RBO.mean() for d in DS for m in MS])
rng("Abstract, 4.2", "top-5 Jaccard of the least stable detector per dataset", "0.59", "0.65", [min(W[d, m].J5.mean() for m in MS) for d in DS])
wc = BT[BT.kind == "within-cross"].set_index(["dataset", "metric"])
rng("Abstract", "top-5 Jaccard between families", "0.42", "0.48", wc.xs("jaccard@5", level=1).c); rng("Abstract", "top-5 Jaccard within detectors", "0.73", "0.86", wc.xs("jaccard@5", level=1).w)
rng("1", "three-run top-5 intersection", "0.6", "1.0", [T["6", d, m, "INT5, 3 runs"] for d in DS for m in MS]); add("1", "lowest ten-run top-5 intersection", "0.4", min(T["6", d, m, "INT5, 10 runs"] for d in DS for m in MS))
rng("4.1", "held-out F1, NSL-KDD", "0.998", "0.999", f1("NSL-KDD", "held-out")); rng("4.1", "held-out F1, CICIDS2017", "0.994", "0.998", f1("CICIDS2017", "held-out"))
u = [F1.loc[("UNSW-NB15", m, "held-out"), "mean"] for m in MS[1:]]
rng("4.1", "held-out F1 of the ensembles, UNSW-NB15", "0.925", "0.930", u); add("4.1", "largest difference between the ensembles, UNSW-NB15", "0.006", max(u) - min(u))
add("4.1", "DT below the closest ensemble, UNSW-NB15", "0.02", min(u) - F1.loc[("UNSW-NB15", "DT", "held-out"), "mean"])
rng("4.1", "test F1, NSL-KDD", "0.754", "0.789", f1("NSL-KDD", "official test")); rng("4.1", "test F1, UNSW-NB15", "0.794", "0.807", f1("UNSW-NB15", "official test")); add("4.1", "largest SD of F1", "0.011", F1["std"].max())
for d, m, lo, hi, p in (("NSL-KDD", "RF", "0.742", "0.754", "0.012"), ("UNSW-NB15", "DT", "0.791", "0.794", "0.003")):
    q = CP.loc[d]; r3 = (q.f1_full_mean.round(3) - q.f1_clean_mean.round(3)).round(3); assert r3.idxmax() == m
    add("4.1", f"F1 of {m} on {d} without the removed rows", lo, q.f1_clean_mean[m]); add("4.1", f"F1 of {m} on {d}, all rows", hi, q.f1_full_mean[m])
    add("4.1", f"largest F1 drop on {d}, difference of the values printed in Table A2", p, r3.max())
wl = BT[BT.kind == "within"].groupby("metric").lo.min(); add("4.2", "smallest lower bound, top-5 Jaccard", "0.49", wl["jaccard@5"]); add("4.2", "smallest lower bound, RBO", "0.75", wl["rbo"])
rng("4.2", "random top-5 Jaccard", "0.05", "0.07", RB["jaccard@5"]); rng("4.2", "random RBO", "0.19", "0.24", RB["rbo"])
diff = lambda d, a, b, k: BT[(BT.kind == "diff") & (BT.dataset == d) & (BT.a == a) & (BT.b == b) & (BT.metric == k)].est.iloc[0]
add("4.2", "RF below XGBoost, top-5 Jaccard, NSL-KDD", "0.20", -diff("NSL-KDD", "RF", "XGB", "jaccard@5")); add("4.2", "RF below XGBoost, top-5 Jaccard, CICIDS2017", "0.26", -diff("CICIDS2017", "RF", "XGB", "jaccard@5"))
rng("4.2", "DT below the ensembles, tau, NSL-KDD and CICIDS2017", "0.09", "0.11", [-diff(d, "DT", m, "kendall_tau") for d in ("NSL-KDD", "CICIDS2017") for m in MS[1:]])
add("4.2", "LightGBM below XGBoost, RBO, UNSW-NB15", "0.09", diff("UNSW-NB15", "XGB", "LGBM", "rbo")); add("4.2", "LightGBM below XGBoost, tau, UNSW-NB15", "0.11", diff("UNSW-NB15", "XGB", "LGBM", "kendall_tau"))
i5 = [T["6", d, m, "INT5, 3 runs"] for d in DS for m in MS]; add("4.3", "cases with a three-run intersection of 0.8 or 1.0", "11", sum(v >= 0.8 for v in i5))
rng("4.3", "top-10 intersection, three runs", "0.6", "1.0", [T["6", d, m, "INT10, 3 runs"] for d in DS for m in MS]); rng("4.3", "top-10 intersection, ten runs", "0.4", "0.9", [T["6", d, m, "INT10, 10 runs"] for d in DS for m in MS])
rng("4.3", "random top-20 intersection, three runs", "0.14", "0.25", RB["exai@20_N3"])
for d, a, b, e, lo, hi in (("NSL-KDD", "0.912", "0.733", "0.18", "0.16", "0.19"), ("UNSW-NB15", "0.895", "0.719", "0.18", "0.17", "0.19"), ("CICIDS2017", "0.904", "0.544", "0.36", "0.35", "0.37")):
    q = wc.loc[(d, "rbo")]
    for n, p, v in (("within RBO", a, q.w), ("between RBO", b, q.c), ("RBO gap", e, q.est), ("RBO gap, CI low", lo, q.lo), ("RBO gap, CI high", hi, q.hi)):
        add("4.4", f"{n}, {d}", p, v)
rng("4.4", "RBO of XGBoost-LightGBM", "0.83", "0.88", [C[d, "XGB", "LGBM"].RBO.mean() for d in DS]); rng("4.4", "RBO of DT-RF", "0.46", "0.68", [C[d, "DT", "RF"].RBO.mean() for d in DS])
rng("4.4", "RBO of the other pairs, CICIDS2017", "0.46", "0.52", [C["CICIDS2017", a, b].RBO.mean() for a, b in pairs(MS, 2) if (a, b) != ("XGB", "LGBM")]); add("4.4", "top-5 Jaccard of XGBoost-LightGBM, UNSW-NB15", "0.77", C["UNSW-NB15", "XGB", "LGBM"].J5.mean())
cr = pd.read_csv(R + "revision/out4/r12_cross.csv").groupby(["dataset", "space", "seed"]).RBO.mean().unstack("space")
rng("4.4", "rise of between-family RBO with interventional TreeSHAP", "0.02", "0.05", [(cr.loc[d].intprob - cr.loc[d].path).mean() for d in DS]); add("4.4", "largest p of this rise", "0.02", max(wilcoxon(cr.loc[d].intprob - cr.loc[d].path).pvalue for d in DS))
rng("4.4", "effect of the output scale", "0.006", "0.023", [abs((cr.loc[d].intprob - cr.loc[d].intnative).mean()) for d in DS])
t8 = T8.set_index(["dataset", "method"]); mt = lambda s, c: [v for (d, m), v in t8[c].items() if s in m]
rng("4.4", "RBO gap, interventional, probability", "0.11", "0.28", mt("probability", "gap_RBO")); rng("4.4", "RBO gap, permutation importance", "0.16", "0.32", mt("Permutation", "gap_RBO"))
pb = pd.read_csv(R + "revision/extra_v1/pi_between.csv"); rng("4.4", "RBO of XGBoost-LightGBM, permutation importance", "0.79", "0.86", pb[pb.pair == "XGBoost-LightGBM"].groupby("dataset").RBO.mean())
rng("4.4", "RBO across settings", "0.85", "0.93", mt("Other settings", "within_RBO")); rng("4.4", "RBO between families, other settings", "0.53", "0.73", mt("Other settings", "between_RBO"))
rng("4.5", "RBO A-B", "0.975", "0.995", [SH[k][0].RBO.mean() for k in SH])
ph = lambda k, d: holm([wilcoxon(SH[d, m][0][k] - SH[d, m][1][k]).pvalue for m in MS]); add("4.5", "largest Holm-adjusted p, RBO and tau", "0.010", max(ph(k, d).max() for k in ("RBO", "tau") for d in DS[:2]))
r21 = pd.read_csv(R + "revision/out4/r21_table.csv"); c2 = r21[r21["filter"] == "correct+prior"]; mc = c2.groupby("dataset")[["RBO_AT", "RBO_AA"]].mean()
for d, a, b in (("NSL-KDD", "0.93", "0.98"), ("UNSW-NB15", "0.95", "0.98")):
    add("4.5", f"both controls, A-T RBO, {d}", a, mc.RBO_AT[d]); add("4.5", f"both controls, A-A RBO, {d}", b, mc.RBO_AA[d])
add("4.5", "both controls, significant pairs on RBO", "7", (c2.p_rbo_holm < 0.05).sum()); add("4.5", "both controls, significant pairs on tau", "8", (c2.p_tau_holm < 0.05).sum())
add("4.5", "both controls, DT on NSL-KDD, p for RBO", "0.064", c2[(c2.dataset == "NSL-KDD") & (c2.model == "DT")].p_rbo_holm.iloc[0])
c3 = pd.read_csv(R + "revision/clean_test_v1/controls_official_test/r21_table.csv"); c3 = c3[c3["filter"] == "correct+prior"]
add("4.5", "both controls, after the removal, significant pairs on RBO", "8", (c3.p_rbo_holm < 0.05).sum()); add("4.5", "both controls, after the removal, significant pairs on tau", "8", (c3.p_tau_holm < 0.05).sum())
dr = pd.read_csv(R + "revision/days_v1/r21_raw.csv"); acc = dr.groupby("model").accT.mean(); rng("4.5", "time split, mean accuracy", "0.81", "0.85", acc); rng("4.5", "time split, accuracy of single seeds", "0.79", "0.85", dr.accT)
da = pd.read_csv(R + "revision/days_v1/r21_table.csv"); aa = da[da["filter"] == "all"]; rng("4.5", "time split, A-T RBO", "0.85", "0.96", aa.RBO_AT); rng("4.5", "time split, A-A RBO", "0.95", "0.99", aa.RBO_AA)
dc = pd.read_csv(R + "revision/clean_test_v1/controls_time_split/r21_table.csv")
for n, q in (("as distributed", da), ("after the removal", dc)):
    q = q[q["filter"].isin(["all", "correct+prior"])]; add("4.5", f"time split, {n}: significant tests, RBO and tau, with and without the controls", "16", (q[["p_rbo_holm", "p_tau_holm"]] < 0.05).values.sum())
rt = CS[CS.metric.isin(["rbo", "kendall_tau"])]; cl = rt[rt.test_sample == "overlap-free"]
for d, lo, hi in (("NSL-KDD", "0.918", "0.938"), ("UNSW-NB15", "0.920", "0.963")):
    rng("4.5", f"A-T RBO after the removal, {d}", lo, hi, cl[(cl.dataset == d) & (cl.metric == "rbo")].A_T)
pv = rt.pivot_table(index=["dataset", "model", "metric"], columns="test_sample", values="A_T"); add("4.5", "largest move of a mean of Table 9", "0.016", (pv["full"] - pv["overlap-free"]).abs().max()); add("4.5", "largest Holm-adjusted p after the removal", "0.012", cl.p_holm.max())
for d, lo, hi in (("NSL-KDD", "0.69", "0.81"), ("UNSW-NB15", "0.55", "0.81"), ("CICIDS2017", "0.61", "0.86")):
    rng("4.6", f"per-record top-5 Jaccard, {d}", lo, hi, [T["10", d, m, "across seeds"] for m in MS])
rng("4.6", "random, per record", "0.05", "0.07", RB["local_jaccard@5"]); rng("4.6", "between families, per record", "0.31", "0.48", [T["10", d, m, "across detectors"] for d in DS for m in MS]); add("4.6", "records below 0.5, DT on UNSW-NB15 (%)", "40", T["10", "UNSW-NB15", "DT", "records below 0.5 (%)"])
b5 = {(d, m): T["11", d, m, "RBO, m = 5"] for d in DS for m in MS}; rng("4.7", "RBO for m = 5", "0.81", "0.98", b5.values()); add("4.7", "pairs whose RBO rose with averaging", "11", sum(b5[k] > T["11", k[0], k[1], "RBO, m = 1"] for k in b5))
rng("4.7", "top-5 Jaccard for m = 5, cases that were not repaired", "0.58", "0.82", [v for v in (T["11", d, m, "J5, m = 5"] for d in DS for m in MS) if v < 0.97])


def block(d, i):
    s = range(42 + 10 * i, 52 + 10 * i); f = R + "main_seeds_42-51" if i == 0 else R + "new_seeds_52-71/" + ("vmlp_all_datasets" if d == "CICIDS2017" else "cloud_NSL-KDD_UNSW-NB15")
    g = pd.concat([pd.read_csv(f"{f}/seed_{x}/global_importance.csv") for x in s]); g = g[(g.dataset == d) & (g["sample"] == "A")]
    return {m: share(g[g.model == m].pivot(index="seed", columns="feature", values="mean_abs_shap")) for m in MS}


Z, J = {}, {}
for d in DS:
    for i in range(3):
        b = block(d, i); b["Consensus"] = sum(b.values()) / 4
        for m, s in b.items():
            Z[d, m, i] = gap(s); o = [order(s.iloc[t].values, (d, m, i, t)) for t in range(10)]; J[d, m, i] = np.mean([jac(p, q, 5) for p, q in pairs(o, 2)])
D12 = [(d, m) for d in DS for m in MS]; D15 = D12 + [(d, "Consensus") for d in DS]; z0 = {k: Z[(*k, 0)] for k in D15}
hi = [k for k in D12 if z0[k] >= 1]; lo = [k for k in D12 if z0[k] < 1]; rng("4.7", "z5 of the three separated cases", "2.0", "5.4", [z0[k] for k in hi]); add("4.7", "cases with z5 below 0.8", "9", sum(z0[k] < 0.8 for k in D12))
tie = [k for k in lo if z0[k] < 0.5]; rng("4.7", "moderate gaps", "0.71", "0.77", [z0[k] for k in lo if k not in tie]); add("4.7", "largest near-tie", "0.19", max(z0[k] for k in tie))
for i, r, p, n in ((0, "0.80", "0.002", "seeds 42-51"), (1, "0.83", "0.001", "seeds 52-61"), (2, "0.77", "0.003", "seeds 62-71")):
    q = spearmanr([z0[k] for k in D12], [J[(*k, i)] for k in D12]); add("4.7" if i == 0 else "Abstract, 4.7", f"rho, top-5 Jaccard within {n}", r, q[0]); add("4.7", f"p, {n}", p, q[1])
rk = pd.concat([pd.read_csv(R + "revision/out1/r13_corr.csv"), pd.read_csv(R + "revision/out1/r13_corr_cic.csv")]).set_index(["dataset", "model"]).loc[tie]
rng("4.7", "Spearman correlation of the fifth and sixth features, near-ties", "0.37", "0.94", rk.spearman); rng("4.7", "share of feature pairs with a lower correlation (%)", "68", "97", 100 * rk.pct_rank_among_pairs)
nw = lambda ks: np.mean([J[(*k, i)] for k in ks for i in (1, 2)]); add("4.7", "mean top-5 Jaccard on the new seeds, z5 of 1 or more", "0.97", nw(hi)); add("4.7", "the same, z5 below 1", "0.75", nw(lo))
side = lambda k: len({Z[(*k, i)] >= 1 for i in range(3)}) == 1
add("4.7", "detector cases on one side in all blocks", "11", sum(map(side, D12))); add("4.7", "rankings of Table 11 on one side in all blocks", "13", sum(map(side, D15)))
for k, v in ((("NSL-KDD", "XGB"), ("0.71", "1.18", "1.12")), (("UNSW-NB15", "Consensus"), ("2.65", "0.88", "2.08")), (("CICIDS2017", "Consensus"), ("2.06", "1.48", "1.76")), (("NSL-KDD", "Consensus"), ("1.18", "1.48", "2.03"))):
    for i in range(3):
        add("4.7", f"z5 of {k[1]} on {k[0]}, seeds {42 + 10 * i}-{51 + 10 * i}", v[i], Z[(*k, i)])
ac = pd.read_csv(R + "tables/agg_cross.csv").groupby("dataset")[["J5_single", "J5_avg5"]].mean()
for d, a, b in (("NSL-KDD", "0.42", "0.49"), ("UNSW-NB15", "0.45", "0.39"), ("CICIDS2017", "0.48", "0.52")):
    add("4.7", f"cross-family top-5 Jaccard, single seeds, {d}", a, ac.J5_single[d]); add("4.7", f"cross-family top-5 Jaccard, five-seed averages, {d}", b, ac.J5_avg5[d])
for d, a, z in (("NSL-KDD", "0.82", "1.2"), ("UNSW-NB15", "0.87", "2.7"), ("CICIDS2017", "1.00", "2.1")):
    add("4.7", f"consensus, single seeds, {d}", a, T["11", d, "Consensus", "J5, m = 1"]); add("4.7", f"consensus z5, {d}", z, z0[d, "Consensus"])
rng("4.7", "consensus RBO, five seeds", "0.97", "0.99", [T["11", d, "Consensus", "RBO, m = 5"] for d in DS])
rc = pd.read_csv(R + "revision/out1/r23_random_control.csv"); rng("4.7", "consensus of permuted labels", "0.06", "0.08", rc.random_a_mean); rng("4.7", "consensus, one permutation per family, three or five seeds", "0.90", "0.96", rc[rc.m > 1].famperm_b_mean)
cnt = lambda d, f, ms=MS: sum(f in topk(d, m, s, 5) for m in ms for s in SEEDS)
for d, f, ms, n in (("NSL-KDD", "src_bytes", MS, "40"), ("NSL-KDD", "dst_bytes", MS, "40"), ("NSL-KDD", "dst_host_srv_count", ["DT", "XGB", "LGBM"], "30"), ("UNSW-NB15", "sttl", MS, "40"), ("UNSW-NB15", "ct_srv_dst", MS, "39"),
                    ("UNSW-NB15", "ct_state_ttl", MS[1:], "30"), ("UNSW-NB15", "ct_state_ttl", ["DT"], "0"), ("CICIDS2017", "Destination Port", MS, "40"), ("CICIDS2017", "Bwd Packet Length Std", MS, "40")):
    add("4.8", f"{f} in the top five, {d}, {'all detectors' if ms == MS else ', '.join(ms)}", n, cnt(d, f, ms))
rng("5.2", "top-5 Jaccard, NSL-KDD", "0.62", "1.00", [W["NSL-KDD", m].J5.mean() for m in MS]); add("5.2", "features that survive every retraining, LightGBM on UNSW-NB15", "2", 5 * T["6", "UNSW-NB15", "LGBM", "INT5, 10 runs"])
tm = pd.concat([pd.read_csv(f"{R}main_seeds_42-51/seed_{s}/timing.csv") for s in SEEDS]).groupby(["dataset", "model"])[["fit_seconds", "shap_seconds"]].mean()
rng("5.3", "TreeSHAP time of RF (s)", "84", "393", tm.xs("RF", level=1).shap_seconds); add("5.3", "training time of RF on CICIDS2017 (s)", "59", tm.fit_seconds["CICIDS2017", "RF"])
add("5.3", "TreeSHAP time of the other detectors is at most 12 s (cases)", "9", (tm.shap_seconds.drop("RF", level=1) <= 12).sum()); add("5.3", "training time below 12 s (cases)", "11", (tm.fit_seconds < 12).sum())
wi = pd.read_csv(R + "revision/out4/r12_within.csv"); wi = wi[(wi.dataset == "NSL-KDD") & (wi.model == "DT")].groupby("space").J5.mean(); add("5.4", "DT on NSL-KDD, top-5 Jaccard, path", "1.00", wi.path); add("5.4", "the same, interventional", "0.60", wi.intprob)
rng("5.4", "permutation importance against SHAP, same model, top-5 Jaccard", "0.24", "0.69", pd.read_csv(R + "revision/extra_v1/pi_vs_shap.csv").groupby(["dataset", "model"]).J5.mean())
rel = 0.0
for f in glob.glob(R + "revision/rerun/*_*.npz"):
    n = os.path.basename(f)[:-4]
    if n.startswith("meta"):
        continue
    d, m, s = n.rsplit("_", 2); q = np.load(f)
    fo = G[(G.dataset == d) & (G.model == m) & (G.seed == int(s))]
    for k, x in (("svA", "A"), ("svT", "T")):
        v = fo[fo["sample"] == x].mean_abs_shap.values
        if k in q.files and len(v):
            a = np.abs(q[k].astype(float)).mean(0); rel = max(rel, np.max(np.abs(a - v)[v > 0] / v[v > 0]))
add("3.6", "largest relative difference of the rebuilt models (x 10^-5)", "2.3", rel * 1e5)
for d, p, a, l, n in (("NSL-KDD", "test", "520", "485", "664"), ("UNSW-NB15", "test", "1065", "905", "1304"), ("CICIDS2017-days", "test", "4832", "4822", "6034"), ("NSL-KDD", "sample T", "61", "58", ""), ("UNSW-NB15", "sample T", "39", "37", ""), ("CICIDS2017-days", "sample T", "11", "11", "")):
    o = OV.loc[(d, p)]; add("3.1", f"rows in the training partition, {d}, {p}", a, o.in_training_features); add("3.1", f"the same with the label, {d}, {p}", l, o.in_training_features_and_label)
    if n:
        add("3.6, 4.1", f"test rows removed, {d}", n, (~np.load(R + f"revision/clean_test_v1/raw/meta_{d}.npz", allow_pickle=True)["kept"]).sum())
XT = pd.DataFrame(X, columns=["section", "statement", "printed", "recomputed"]); XT["match"] = [same(a, b) for a, b in zip(XT.printed, XT.recomputed)]
XT.to_csv(os.path.join(OUT, "check_text.csv"), index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)
for n, t in (("tables", PT), ("text", XT)):
    if not t.match.all():
        print(t[~t.match].to_string(index=False))
    print(f"{n}: {len(t)} printed numbers checked, {int((~t.match).sum())} mismatches")
