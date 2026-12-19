"""p12_rev_analysis.py -- P12 revision (JJCIT-2026-11-989), analyses from the saved v2.0 per-seed global importances.
R1.1  out-of-sample test of the boundary gap z5 (z5 from seeds 42-46 vs top-5 Jaccard among seeds 47-51, and reverse),
      and sensitivity of the "z < 1 = tie" threshold.
R2.2  dependence of z5 on the number of seeds m (z5 uses the per-seed SD, not a standard error).
R2.3  random-ranking control for the consensus (averaged exactly like Eq. 6).
Usage: python3 p12_rev_analysis.py <results_v2.0 dir> <out dir>
"""
import sys, os, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SEEDS = list(range(42, 52)); MODELS = ['DT', 'RF', 'XGB', 'LGBM']; DS = ['NSL-KDD', 'UNSW-NB15', 'CICIDS2017']
G = pd.concat([pd.read_csv(f"{R}/seed_{s}/global_importance.csv") for s in SEEDS])
G = G[G['sample'] == 'A']
vec = {(ds, mo): g.pivot(index='seed', columns='feature', values='mean_abs_shap') for (ds, mo), g in G.groupby(['dataset', 'model'])}
share = lambda P: P.div(P.sum(axis=1), axis=0)
rng0 = np.random.RandomState(2026)


def topk(v, k, rng):
    """indices of the top-k of v, ties broken at random (reproducible)"""
    key = np.lexsort((rng.rand(len(v)), -np.asarray(v)))
    return set(key[:k])


def j5_pairs(S, seeds, k=5):
    rng = np.random.RandomState(7)
    vals = [len(topk(S.loc[a].values, k, rng) & topk(S.loc[b].values, k, rng)) / len(topk(S.loc[a].values, k, rng) | topk(S.loc[b].values, k, rng))
            for a, b in itertools.combinations(seeds, 2)]
    return float(np.mean(vals))


def zk(S, seeds, k=5):
    X = S.loc[seeds]; mu, sd = X.mean(), X.std(ddof=1)
    o = mu.sort_values(ascending=False).index
    a, b = o[k - 1], o[k]
    return float((mu[a] - mu[b]) / np.sqrt(sd[a] ** 2 + sd[b] ** 2)), a, b


def cons_frame(ds, fam_vec=None):
    """per-seed consensus share vector (rows: seeds)"""
    fam_vec = fam_vec or {mo: share(vec[(ds, mo)]) for mo in MODELS}
    return sum(fam_vec[mo] for mo in MODELS) / len(MODELS)


# ---------- R1.1: out-of-sample z5 ----------
H1, H2 = SEEDS[:5], SEEDS[5:]
rows = []
for ds in DS:
    for mo in MODELS + ['Consensus']:
        S = share(vec[(ds, mo)]) if mo != 'Consensus' else cons_frame(ds)
        z_all = zk(S, SEEDS)[0]; j_all = j5_pairs(S, SEEDS)
        z1, z2 = zk(S, H1)[0], zk(S, H2)[0]
        rows.append(dict(dataset=ds, model=mo, z5_all=z_all, J5_all=j_all, z5_h1=z1, J5_h2=j5_pairs(S, H2),
                         z5_h2=z2, J5_h1=j5_pairs(S, H1)))
O = pd.DataFrame(rows); O.to_csv(f"{OUT}/r11_out_of_sample.csv", index=False)
D = O[O.model != 'Consensus']
res = {}
res['in-sample (10 seeds)'] = spearmanr(D.z5_all, D.J5_all)
res['z5 from 42-46 -> J5 among 47-51'] = spearmanr(D.z5_h1, D.J5_h2)
res['z5 from 47-51 -> J5 among 42-46'] = spearmanr(D.z5_h2, D.J5_h1)
with open(f"{OUT}/r11_summary.txt", "w") as f:
    for k, v in res.items():
        f.write(f"{k}: Spearman rho = {v.statistic:.3f}, p = {v.pvalue:.4f} (n = {len(D)})\n")
    # agreement of the classification "z5 < 1" between the halves
    agree = ((D.z5_h1 < 1) == (D.z5_h2 < 1)).mean()
    f.write(f"cases classified the same way (z5 < 1) by the two halves: {agree:.2f}\n")
    # threshold sweep on out-of-sample direction 1
    f.write("threshold sweep (z5 from 42-46; J5 among 47-51): c, n below, mean J5 below, n above, mean J5 above\n")
    for c in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        lo, hi = D[D.z5_h1 < c], D[D.z5_h1 >= c]
        f.write(f"  {c:4.2f}  {len(lo):2d}  {lo.J5_h2.mean():.3f}   {len(hi):2d}  {hi.J5_h2.mean() if len(hi) else float('nan'):.3f}\n")
    f.write("threshold sweep (in-sample, 10 seeds):\n")
    for c in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        lo, hi = D[D.z5_all < c], D[D.z5_all >= c]
        f.write(f"  {c:4.2f}  {len(lo):2d}  {lo.J5_all.mean():.3f}   {len(hi):2d}  {hi.J5_all.mean() if len(hi) else float('nan'):.3f}\n")

# ---------- R2.2: z5 against the number of seeds m ----------
zr = []
for ds in DS:
    for mo in MODELS + ['Consensus']:
        S = share(vec[(ds, mo)]) if mo != 'Consensus' else cons_frame(ds)
        for m in (3, 5, 10):
            combos = list(itertools.combinations(SEEDS, m))
            if len(combos) > 200:
                combos = [combos[i] for i in rng0.choice(len(combos), 200, replace=False)]
            z = np.array([zk(S, list(c))[0] for c in combos])
            zr.append(dict(dataset=ds, model=mo, m=m, subsets=len(combos), z5_median=np.median(z),
                           z5_q10=np.quantile(z, .1), z5_q90=np.quantile(z, .9)))
Z = pd.DataFrame(zr); Z.to_csv(f"{OUT}/r22_z_vs_m.csv", index=False)

# ---------- R2.3: random-ranking control for the consensus ----------
# (a) fully random: every (family, seed) importance vector is the family's observed share vector with its feature
#     labels permuted independently (keeps the shape of real importance vectors). Averaged exactly as Eq. (6).
# (b) family-fixed permutation: each family keeps its real seed-to-seed variation but its feature labels are
#     permuted once (same permutation for all seeds), so families disagree at random while each is as stable as
#     the real detector. Shows how much consensus stability comes from averaging stable but unrelated rankings.
NREP = 100
def pair_list(m):
    combos = list(itertools.combinations(SEEDS, m))
    pairs = [(a, b) for a in combos for b in combos if a < b and not set(a) & set(b)]
    r = np.random.RandomState(7)
    if len(pairs) > 300:
        pairs = [pairs[i] for i in r.choice(len(pairs), 300, replace=False)]
    return pairs
PAIRS = {m: pair_list(m) for m in (1, 3, 5)}
def cons_j5(C, m, npairs=None):
    """mean top-5 Jaccard between consensus averaged over disjoint seed sets of size m (paper's scheme, Table 10)"""
    rng = np.random.RandomState(11); pr = PAIRS[m] if npairs is None else PAIRS[m][:npairs]
    out = []
    for a, b in pr:
        ta, tb = topk(C.loc[list(a)].mean().values, 5, rng), topk(C.loc[list(b)].mean().values, 5, rng)
        out.append(len(ta & tb) / len(ta | tb))
    return float(np.mean(out))
rc = []
for ds in DS:
    fam = {mo: share(vec[(ds, mo)]) for mo in MODELS}
    nf = fam['DT'].shape[1]
    real = cons_frame(ds)
    obs = {m: cons_j5(real, m) for m in (1, 3, 5)}
    r = np.random.RandomState(99)
    sims = {('a', m): [] for m in (1, 3, 5)}; sims.update({('b', m): [] for m in (1, 3, 5)})
    for _ in range(NREP):
        fa = {mo: pd.DataFrame(np.array([r.permutation(fam[mo].loc[s].values) for s in SEEDS]), index=SEEDS)
              for mo in MODELS}
        fb = {mo: pd.DataFrame(fam[mo].values[:, r.permutation(nf)], index=SEEDS) for mo in MODELS}
        Ca, Cb = cons_frame(ds, fa), cons_frame(ds, fb)
        for m in (1, 3, 5):
            sims[('a', m)].append(cons_j5(Ca, m, 30)); sims[('b', m)].append(cons_j5(Cb, m, 30))
    for m in (1, 3, 5):
        rc.append(dict(dataset=ds, m=m, observed_J5=obs[m],
                       random_a_mean=np.mean(sims[('a', m)]), random_a_q95=np.quantile(sims[('a', m)], .95),
                       famperm_b_mean=np.mean(sims[('b', m)]), famperm_b_q95=np.quantile(sims[('b', m)], .95)))
RC = pd.DataFrame(rc); RC.to_csv(f"{OUT}/r23_random_control.csv", index=False)

pd.set_option('display.width', 200)
print(O.round(3).to_string(index=False)); print(open(f"{OUT}/r11_summary.txt").read())
print(Z.round(2).to_string(index=False)); print(RC.round(3).to_string(index=False))
