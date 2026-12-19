"""R1.3 for CICIDS2017: correlation between the 5th- and 6th-ranked features of each detector (boundary_gap.csv, k = 5)
on the training partition, as p12_rev_corr.py does for NSL-KDD and UNSW-NB15. Uses load_datasets() of the v2.0 script."""
import sys, logging, importlib.util, numpy as np, pandas as pd
from scipy.stats import spearmanr
run_py, papers, gap_csv, out = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("p12run", run_py); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
P.log = logging.getLogger("x")
d = [x for x in P.load_datasets(papers) if x["name"] == "CICIDS2017"][0]
B = pd.read_csv(gap_csv); B = B[(B.k == 5) & (B.dataset == "CICIDS2017")]
X = pd.DataFrame(d["Xtr"], columns=d["features"])
S = X.corr(method="spearman").abs().values; iu = np.triu_indices_from(S, 1); allp = S[iu]; allp = allp[~np.isnan(allp)]
rows = []
for r in B.itertuples():
    rs = spearmanr(X[r.feat_k], X[r.feat_k1]).statistic; rp = np.corrcoef(X[r.feat_k], X[r.feat_k1])[0, 1]
    rows.append(dict(dataset="CICIDS2017", model=r.model, z5=r.z, feat5=r.feat_k, feat6=r.feat_k1, spearman=rs, pearson=rp,
                     pct_rank_among_pairs=(allp < abs(rs)).mean(), median_abs_spearman_all_pairs=np.median(allp)))
R = pd.DataFrame(rows); R.to_csv(out, index=False); print(R.round(3).to_string(index=False))
