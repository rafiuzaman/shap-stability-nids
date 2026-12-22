"""P12 revision 3: one confidence interval for every contrast between retraining and model family (Table 8 and Section 4.4).
Every interval uses the bootstrap of Section 3.5 (code/analysis/boot.py): the ten seeds are resampled with replacement 5,000
times, the within-detector mean is recomputed over the pairs of distinct resampled seeds and the between-family mean over the
same resampled seeds, and the 2.5th and 97.5th percentiles of the difference are reported. (The intervals printed in the first
two revisions of Table 8 resampled only the between-family part.) For the rows "other settings" both parts have one value per
seed, so their difference is resampled.
Usage: python3 p12_rev_table8.py <repository root> <out file>
"""
import sys, os
import numpy as np, pandas as pd
root, out = sys.argv[1:3]; R = os.path.join(root, "results"); SE = np.arange(42, 52); B = 5000
rd = lambda *p: pd.read_csv(os.path.join(R, *p))
Wm, Cm = (rd("main_seeds_42-51", "summary", f).rename(columns={"rbo": "RBO", "jaccard@5": "J5", "seed_1": "s1", "seed_2": "s2"})
          for f in ("within_model_pairs.csv", "cross_model_pairs.csv"))
W4, C4 = rd("revision", "out4", "r12_within.csv"), rd("revision", "out4", "r12_cross.csv")
PW, PB, HP = rd("revision", "extra_v1", "pi_within.csv"), rd("revision", "extra_v1", "pi_between.csv"), rd("revision", "extra_v1", "hp_pairs.csv")


def gap_ci(w, c):
    rng, i = np.random.RandomState(2026), np.triu_indices(10, 1); M = []
    for _, g in w.groupby("model"):
        A = np.full((10, 10), np.nan); a, b = g.s1.astype(int) - 42, g.s2.astype(int) - 42; A[a, b] = A[b, a] = g.RBO; M.append(A)
    cs = c.groupby("seed").RBO.mean().loc[SE].to_numpy(); bs = []
    for _ in range(B):
        d = rng.choice(SE, 10, replace=True) - 42; x, y = d[i[0]], d[i[1]]; k = x != y
        bs.append(np.mean([A[x[k], y[k]].mean() for A in M]) - cs[d].mean())
    return np.percentile(bs, [2.5, 97.5])


rows = []
for ds in ("NSL-KDD", "UNSW-NB15", "CICIDS2017"):
    f = lambda t, **k: t[(t.dataset == ds) & np.logical_and.reduce([t[a] == b for a, b in k.items()] or [np.ones(len(t), bool)])]
    for name, w, c in [("Path TreeSHAP (main)", f(Wm), f(Cm)), ("Interventional, probability", f(W4, space="intprob"), f(C4, space="intprob")),
                       ("Interventional, native scale", f(W4, space="intnative"), f(C4, space="intnative")), ("Permutation importance", f(PW), f(PB))]:
        lo, hi = gap_ci(w, c)
        rows.append((ds, name, w.J5.mean(), c.J5.mean(), w.RBO.mean(), c.RBO.mean(), w.RBO.mean() - c.RBO.mean(), lo, hi))
    h = f(HP); h = h[~h.seed.astype(str).str.contains("-")].assign(seed=lambda t: t.seed.astype(int))
    w, c = h[h.kind.str.startswith("across settings")], h[h.kind.str.startswith("between")]
    d = (w.groupby("seed").RBO.mean() - c.groupby("seed").RBO.mean()).loc[SE].to_numpy(); rng = np.random.RandomState(2026)
    lo, hi = np.percentile([d[rng.choice(10, 10)].mean() for _ in range(B)], [2.5, 97.5])
    rows.append((ds, "Other settings (path)", w.J5.mean(), c.J5.mean(), w.RBO.mean(), c.RBO.mean(), w.RBO.mean() - c.RBO.mean(), lo, hi))
T = pd.DataFrame(rows, columns=["dataset", "method", "within_J5", "between_J5", "within_RBO", "between_RBO", "gap_RBO", "lo", "hi"])
T.to_csv(out, index=False); print(T.round(3).to_string(index=False))
