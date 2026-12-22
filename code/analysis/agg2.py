"""Extra analysis for P12 v3.0: consensus stability for m=1,2,3,5 (same disjoint-pair scheme as agg.py),
and the top-k boundary gap (k=5) for every detector and for the consensus."""
import itertools, numpy as np, pandas as pd
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'agg.py')).read().split("SEEDS = ")[0])          # reuse loader + metric functions
SEEDS = list(range(42, 52)); MODELS = ['DT', 'RF', 'XGB', 'LGBM']; DS = ['NSL-KDD', 'UNSW-NB15', 'CICIDS2017']
vec = {(ds, mo): g.pivot(index='seed', columns='feature', values='mean_abs_shap') for (ds, mo), g in G.groupby(['dataset', 'model'])}
def share(P): return P.div(P.sum(axis=1), axis=0)          # per-seed importance share
def cons(ds, seeds): return sum(share(vec[(ds, mo)]).loc[seeds].mean() for mo in MODELS) / len(MODELS)
rows = []
for ds in DS:
    for m in (1, 2, 3, 5):
        combos = list(itertools.combinations(SEEDS, m))
        pairs = [(a, b) for a in combos for b in combos if a < b and not set(a) & set(b)]
        r = np.random.RandomState(7)
        if len(pairs) > 300: pairs = [pairs[i] for i in r.choice(len(pairs), 300, replace=False)]
        df = pd.DataFrame([metr(cons(ds, list(a)).values, cons(ds, list(b)).values, (ds, 'cons', m, a, b)) for a, b in pairs])
        rows.append(dict(dataset=ds, model='Consensus', m=m, pairs=len(pairs), **df.mean().to_dict(), J5_p10=df.J5.quantile(.1)))
C = pd.DataFrame(rows); print(C.round(3).to_string(index=False)); C.to_csv(TAB + 'agg_consensus.csv', index=False)
# boundary gap at k=5 (and k=10): mean share over 10 seeds; z = gap / sqrt(sd_k^2 + sd_k+1^2)
g = []
for ds in DS:
    for mo in MODELS + ['Consensus']:
        S = share(vec[(ds, mo)]) if mo != 'Consensus' else pd.DataFrame({s: cons(ds, [s]) for s in SEEDS}).T
        mu, sd = S.mean(), S.std(ddof=1)
        order = mu.sort_values(ascending=False).index
        for k in (5, 10):
            a, b = order[k-1], order[k]
            gap = mu[a] - mu[b]; z = gap / np.sqrt(sd[a]**2 + sd[b]**2)
            g.append(dict(dataset=ds, model=mo, k=k, feat_k=a, feat_k1=b, share_k=mu[a], share_k1=mu[b], gap=gap, z=z))
B = pd.DataFrame(g); print(B.round(4).to_string(index=False)); B.to_csv(TAB + 'boundary_gap.csv', index=False)
# consensus top-5 features (all 10 seeds)
for ds in DS:
    c = cons(ds, SEEDS).sort_values(ascending=False); print(ds, [(f, round(v, 3)) for f, v in c.head(7).items()])
