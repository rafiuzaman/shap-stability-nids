"""p12_rev_extra.py -- P12 revision (JJCIT-2026-11-989), extra robustness checks for reviewer points R1.2/R1.3.
Rebuilds the v2.0 models exactly (functions imported from P12_run_v2.0.py) and, per dataset/seed/model, saves:
  perm   : permutation importance on sample A (model-agnostic, not SHAP): mean and SD of the increase in log-loss
           over 10 shuffles per feature (sklearn.inspection.permutation_importance, random_state = seed);
           also the path-dependent TreeSHAP global importance on A, as a reproduction check against v2.0.
  hparam : two further settings per family besides the v2.0 one (depth or leaves smaller and larger), with
           path-dependent TreeSHAP global importance on A and held-out accuracy/F1 for each setting.
Usage: python3 p12_rev_extra.py <P12_run_v2.0.py> <papers dir with Paper6/ and Paper7/> <out dir> <dataset> <seeds 42-51> <perm|hparam>
"""
import sys, os, time, importlib.util, logging
import numpy as np

run_py, papers, out, dsname, seeds, mode = sys.argv[1:7]
a, b = (int(x) for x in seeds.split("-"))
SEEDS = list(range(a, b + 1))
spec = importlib.util.spec_from_file_location("p12run", run_py)
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
P.log = logging.getLogger("p12extra"); logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

# variants other than the v2.0 setting (which is "base" and is not recomputed here)
VARIANTS = {
    "DT":   {"d8": dict(max_depth=8), "dNone": dict(max_depth=None)},
    "RF":   {"d8": dict(max_depth=8), "dNone": dict(max_depth=None)},
    "XGB":  {"d3": dict(max_depth=3), "d10": dict(max_depth=10)},
    "LGBM": {"l15": dict(num_leaves=15), "l127": dict(num_leaves=127)},
}

os.makedirs(out, exist_ok=True)
p6 = os.path.join(papers, "Paper6")
if dsname == "NSL-KDD":
    ds = P.prepare("NSL-KDD", P.read_nsl(os.path.join(p6, "KDDTrain+.txt")), P.read_nsl(os.path.join(p6, "KDDTest+.txt")), P.NSL_CAT)
elif dsname == "UNSW-NB15":
    ds = P.prepare("UNSW-NB15", P.read_unsw(os.path.join(p6, "UNSW_NB15_training-set.csv")),
                   P.read_unsw(os.path.join(p6, "UNSW_NB15_testing-set.csv")), P.UNSW_CAT)
elif dsname == "CICIDS2017":
    cic = P.read_cic(os.path.join(papers, "Paper7", "cicids2017_cleaned.csv")).drop_duplicates().reset_index(drop=True)
    cic = cic.iloc[P.strat_sample(cic["y"].values, P.CIC_ROWS, P.SPLIT_SEED)].reset_index(drop=True)
    ds = P.prepare("CICIDS2017", cic, None, [])
else:
    sys.exit("dataset must be NSL-KDD, UNSW-NB15 or CICIDS2017")
idx_a = P.strat_sample(ds["yho"], P.EVAL_N, P.SPLIT_SEED)
XA, yA = ds["Xho"][idx_a], ds["yho"][idx_a]
assert np.array_equal(XA, ds["samples"]["A"])
np.savez_compressed(os.path.join(out, f"meta_{dsname}.npz"), features=np.array(ds["features"]), yA=yA)

from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score

for seed in SEEDS:
    sub = P.strat_sample(ds["ytr"], int(round(P.TRAIN_FRAC * len(ds["ytr"]))), seed)
    Xtr, ytr = ds["Xtr"][sub], ds["ytr"][sub]
    for m in P.MODELS:
        if mode == "perm":
            f = os.path.join(out, f"perm_{dsname}_{m}_{seed}.npz")
            if os.path.exists(f):
                continue
            t0 = time.time()
            model = P.build_model(m, seed).fit(Xtr, ytr)
            gA = np.abs(P.shap_matrix(m, model, XA)).mean(0)
            t1 = time.time()
            pi = permutation_importance(model, XA, yA, scoring="neg_log_loss", n_repeats=10,
                                        random_state=seed, n_jobs=1)
            np.savez_compressed(f, pi_mean=pi.importances_mean, pi_std=pi.importances_std, shapA=gA)
            logging.info("%s seed %d %-4s fit+SHAP %.1fs  permutation %.1fs", dsname, seed, m, t1 - t0, time.time() - t1)
        elif mode == "hparam":
            for vname, over in VARIANTS[m].items():
                f = os.path.join(out, f"hp_{dsname}_{m}_{vname}_{seed}.npz")
                if os.path.exists(f):
                    continue
                t0 = time.time()
                model = P.build_model(m, seed)
                model.set_params(**over)
                model.fit(Xtr, ytr)
                gA = np.abs(P.shap_matrix(m, model, XA)).mean(0)
                pred = model.predict(ds["Xho"])
                acc, f1 = accuracy_score(ds["yho"], pred), f1_score(ds["yho"], pred, pos_label=1)
                np.savez_compressed(f, shapA=gA, acc_ho=acc, f1_ho=f1, params=str(over))
                logging.info("%s seed %d %-4s %-5s %.1fs  held-out acc %.4f F1 %.4f", dsname, seed, m, vname,
                             time.time() - t0, acc, f1)
        else:
            sys.exit("mode must be perm or hparam")
logging.info("DONE %s %s %s", dsname, seeds, mode)
