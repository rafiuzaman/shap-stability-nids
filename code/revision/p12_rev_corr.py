"""R1.3: correlation between the 5th- and 6th-ranked features of each detector (boundary_gap.csv, k = 5), on the
training partition, Spearman and Pearson, with the distribution over all feature pairs as reference."""
import sys, os, importlib.util, logging, numpy as np, pandas as pd
from scipy.stats import spearmanr
run_py, papers, gap_csv, out = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("p12run", run_py); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
P.log = logging.getLogger("x")
p6 = os.path.join(papers, "Paper6")
D = {"NSL-KDD": P.prepare("NSL-KDD", P.read_nsl(f"{p6}/KDDTrain+.txt"), P.read_nsl(f"{p6}/KDDTest+.txt"), P.NSL_CAT),
     "UNSW-NB15": P.prepare("UNSW-NB15", P.read_unsw(f"{p6}/UNSW_NB15_training-set.csv"), P.read_unsw(f"{p6}/UNSW_NB15_testing-set.csv"), P.UNSW_CAT)}
B = pd.read_csv(gap_csv); B = B[(B.k == 5) & B.dataset.isin(D)]
rows = []
for ds, d in D.items():
    X = pd.DataFrame(d["Xtr"], columns=d["features"])
    S = X.corr(method="spearman").abs().values; iu = np.triu_indices_from(S, 1); allp = S[iu]; allp = allp[~np.isnan(allp)]
    for r in B[B.dataset == ds].itertuples():
        rs = spearmanr(X[r.feat_k], X[r.feat_k1]).statistic; rp = np.corrcoef(X[r.feat_k], X[r.feat_k1])[0, 1]
        rows.append(dict(dataset=ds, model=r.model, z5=r.z, feat5=r.feat_k, feat6=r.feat_k1, spearman=rs, pearson=rp,
                         pct_rank_among_pairs=(allp < abs(rs)).mean(), median_abs_spearman_all_pairs=np.median(allp)))
R = pd.DataFrame(rows); R.to_csv(out, index=False); print(R.round(3).to_string(index=False))
