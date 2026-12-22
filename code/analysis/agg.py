"""P12 v2: does averaging SHAP importance over several retrained models stabilise the explanation?
For each dataset, detector and ensemble size m, compare the mean-|SHAP| ranking averaged over m seeds with
that of a DISJOINT set of m seeds (all such pairs for m <= 5). Sample A. Also cross-family agreement of the
m=5 averaged rankings, and of a cross-family consensus (mean of per-model normalised importances)."""
import itertools, zlib, numpy as np, pandas as pd
from scipy.stats import kendalltau
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
R = os.path.join(ROOT, "results", "main_seeds_42-51", ""); TAB = os.path.join(ROOT, "results", "tables", "")
G = pd.concat([pd.read_csv(R + "seed_%d/global_importance.csv" % s) for s in range(42, 52)])
G = G[G['sample'] == 'A']
def rng(*p): return np.random.RandomState(zlib.crc32("|".join(map(str, p)).encode()) % 2**31)
def ranking(v, key): return np.lexsort((rng(*key).rand(len(v)), -np.asarray(v)))
def jac(a, b, k): A, B = set(a[:k]), set(b[:k]); return len(A & B) / len(A | B)
def rbo(o1, o2, p=0.9):
    D = len(o1); s1, s2, ov, tot = set(), set(), 0, 0.0
    for d in range(1, D + 1):
        x, y = o1[d-1], o2[d-1]
        ov += 1 if x == y else (x in s2) + (y in s1)
        s1.add(x); s2.add(y); tot += ov / d * p**d
    return ov / D * p**D + (1 - p) / p * tot
def metr(v1, v2, key):
    o1, o2 = ranking(v1, key + ('a',)), ranking(v2, key + ('b',))
    t = kendalltau(v1, v2)[0]
    return dict(J5=jac(o1, o2, 5), J10=jac(o1, o2, 10), RBO=rbo(o1, o2), tau=0.0 if np.isnan(t) else t)
SEEDS = list(range(42, 52)); MODELS = ['DT', 'RF', 'XGB', 'LGBM']
rows = []
vec = {}
for (ds, mo), g in G.groupby(['dataset', 'model']):
    P = g.pivot(index='seed', columns='feature', values='mean_abs_shap')
    feats = list(P.columns); vec[(ds, mo)] = P
    for m in (1, 2, 3, 5):
        vals = []
        combos = list(itertools.combinations(SEEDS, m))
        pairs = [(a, b) for a in combos for b in combos if a < b and not set(a) & set(b)]
        r = np.random.RandomState(7)
        if len(pairs) > 300: pairs = [pairs[i] for i in r.choice(len(pairs), 300, replace=False)]
        for a, b in pairs:
            va = P.loc[list(a)].mean().values; vb = P.loc[list(b)].mean().values
            vals.append(metr(va, vb, (ds, mo, m, a, b)))
        df = pd.DataFrame(vals)
        rows.append(dict(dataset=ds, model=mo, m=m, pairs=len(pairs), **{k: df[k].mean() for k in df},
                         **{k + '_p10': df[k].quantile(0.1) for k in ('J5',)}))
T = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(T.round(3).to_string(index=False))
T.to_csv(TAB + 'agg_within.csv', index=False)
# cross-family: single seed vs 5-seed averages (two halves)
cr = []
for ds in ['NSL-KDD', 'UNSW-NB15', 'CICIDS2017']:
    for a, b in itertools.combinations(MODELS, 2):
        Pa, Pb = vec[(ds, a)], vec[(ds, b)]
        single = pd.DataFrame([metr(Pa.loc[s].values, Pb.loc[s].values, (ds, a, b, s)) for s in SEEDS]).mean()
        halves = [list(range(42, 47)), list(range(47, 52))]
        avg = pd.DataFrame([metr(Pa.loc[h].mean().values, Pb.loc[h].mean().values, (ds, a, b, i)) for i, h in enumerate(halves)]).mean()
        cr.append(dict(dataset=ds, pair=a + '-' + b, J5_single=single.J5, J5_avg5=avg.J5, RBO_single=single.RBO, RBO_avg5=avg.RBO))
C = pd.DataFrame(cr); print(C.round(3).to_string(index=False)); C.to_csv(TAB + 'agg_cross.csv', index=False)
print(C.groupby('dataset')[['J5_single', 'J5_avg5', 'RBO_single', 'RBO_avg5']].mean().round(3))
# consensus across families: normalise each model's importance to sum 1, average over the 4 models and m seeds;
# compare consensus from seeds 42-46 vs 47-51, and single-seed consensus between seed pairs
cons = []
for ds in ['NSL-KDD', 'UNSW-NB15', 'CICIDS2017']:
    def consensus(seeds):
        v = 0
        for mo in MODELS:
            P = vec[(ds, mo)].loc[seeds].mean(); v = v + (P / P.sum()).values
        return v / len(MODELS)
    single = pd.DataFrame([metr(consensus([a]), consensus([b]), (ds, 'c', a, b)) for a, b in itertools.combinations(SEEDS, 2)]).mean()
    halves = metr(consensus(list(range(42, 47))), consensus(list(range(47, 52))), (ds, 'c5'))
    cons.append(dict(dataset=ds, J5_single=single.J5, J5_5seeds=halves['J5'], RBO_single=single.RBO, RBO_5seeds=halves['RBO']))
print(pd.DataFrame(cons).round(3).to_string(index=False))
