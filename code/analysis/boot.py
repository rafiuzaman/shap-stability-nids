"""Seed-level bootstrap (5,000 resamples) for within-detector agreement (a) and within vs cross-family (b)."""
import numpy as np, pandas as pd, itertools
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
S = os.path.join(ROOT, "results", "main_seeds_42-51", "summary", "")
W = pd.read_csv(S + "within_model_pairs.csv"); C = pd.read_csv(S + "cross_model_pairs.csv")
MET = ["jaccard@5", "jaccard@10", "jaccard@20", "rbo", "kendall_tau"]
SEEDS = np.arange(42, 52); B = 5000; rng = np.random.RandomState(2026)
DS = ["NSL-KDD", "UNSW-NB15", "CICIDS2017"]; MOD = ["DT", "RF", "XGB", "LGBM"]
W["model"] = W.model.replace({"XGBoost": "XGB", "LightGBM": "LGBM"})
for c in ("model_1", "model_2"): C[c] = C[c].replace({"XGBoost": "XGB", "LightGBM": "LGBM"})
draws = [rng.choice(SEEDS, 10, replace=True) for _ in range(B)]
def within_stat(ds, mo, met):
    g = W[(W.dataset == ds) & (W.model == mo)]
    M = {}
    for _, r in g.iterrows(): M[(r.seed_1, r.seed_2)] = M[(r.seed_2, r.seed_1)] = r[met]
    point = g[met].mean()
    bs = []
    for s in draws:
        v = [M[(a, b)] for a, b in itertools.combinations(s, 2) if a != b]
        bs.append(np.mean(v))
    return point, np.array(bs)
def cross_stat(ds, met):  # mean over pairs of families, per seed
    g = C[C.dataset == ds].groupby("seed")[met].mean()
    return g.mean(), np.array([g.loc[s].mean() for s in draws])
rows = []; boot = {}
for ds in DS:
    for met in MET:
        ws = {}
        for mo in MOD:
            p, b = within_stat(ds, mo, met); ws[mo] = (p, b); boot[(ds, mo, met)] = b
            rows.append(dict(kind="within", dataset=ds, a=mo, b="", metric=met, est=p, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
        for m1, m2 in itertools.combinations(MOD, 2):
            d = ws[m1][1] - ws[m2][1]; lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append(dict(kind="diff", dataset=ds, a=m1, b=m2, metric=met, est=ws[m1][0] - ws[m2][0], lo=lo, hi=hi))
        wmean = np.mean([ws[m][0] for m in MOD]); wb = np.mean([ws[m][1] for m in MOD], axis=0)
        cp, cb = cross_stat(ds, met)
        d = wb - cb
        rows.append(dict(kind="within-cross", dataset=ds, a="within", b="cross", metric=met, est=wmean - cp,
                         lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), w=wmean, c=cp))
R = pd.DataFrame(rows); R["clear"] = (R.lo > 0) | (R.hi < 0)
R.to_csv(os.path.join(ROOT, "results", "tables", "bootstrap.csv"), index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
print(R[R.kind == "within-cross"].round(3).to_string(index=False))
print(R[(R.kind == "diff") & R.clear].round(3).to_string(index=False))
print("smallest lower bounds:", R[R.kind == "within"].groupby("metric").lo.min().round(3).to_dict())
