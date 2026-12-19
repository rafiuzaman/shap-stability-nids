"""p12_rev_rerun.py -- P12 revision re-run (JJCIT-2026-11-989), reviewer points R1.2, R1.3, R2.1.
Rebuilds every v2.0 model exactly (same data preparation, 90 % subsample and seed; functions imported from
P12_run_v2.0.py) and, per dataset/seed/model, saves:
  * check: path-dependent TreeSHAP global importance on sample A, to compare with the saved v2.0 results
  * R1.2/R1.3: interventional TreeSHAP in probability space for all four families on sample A (background: 100
    stratified records of the training partition, fixed by SPLIT_SEED)
  * R2.1: predictions and labels for samples A and T, and path-dependent SHAP for T (for the correct-record and
    prior-matched controls)
Usage: python3 p12_rev_rerun.py <P12_run_v2.0.py> <papers dir with Paper6/ and Paper7/> <out dir> <dataset> <seeds, e.g. 42-51>
       [--no-interventional] [--corr]
"""
import sys, os, time, importlib.util, json
import numpy as np

run_py, papers, out, dsname, seeds = sys.argv[1:6]
NO_INT = "--no-interventional" in sys.argv
a, b = (int(x) for x in seeds.split("-"))
SEEDS = list(range(a, b + 1))
spec = importlib.util.spec_from_file_location("p12run", run_py)
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
import logging; P.log = logging.getLogger("p12rev"); logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
import shap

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
elif dsname == "CICIDS2017-days":
    # R2.1 extra (18 Dec 2026): a time-based shift. Training partition, held-out samples A/B from the Monday to
    # Wednesday capture days; sample T from the Thursday and Friday capture days (original MachineLearningCVE files,
    # same cleaning as read_cic: float32, infinities and missing values dropped, duplicates dropped).
    import glob, pandas as pd
    def read_days(patterns):
        parts = []
        for pat in patterns:
            for fp in sorted(glob.glob(os.path.join(papers, "Paper7", "MachineLearningCVE", pat))):
                cols = pd.read_csv(fp, nrows=0).columns
                d = pd.read_csv(fp, dtype={c: "float32" for c in cols if c.strip() != "Label"}, low_memory=False)
                d.columns = d.columns.str.strip()
                d["y"] = (d["Label"].astype(str).str.strip() != "BENIGN").astype(int)
                parts.append(d.drop(columns=["Label"]).replace([np.inf, -np.inf], np.nan).dropna())
                logging.info("  read %s: %d rows, attack %.3f", os.path.basename(fp), len(parts[-1]), parts[-1]["y"].mean())
        return pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
    early = read_days(["Monday-*.csv", "Tuesday-*.csv", "Wednesday-*.csv"])
    early = early.iloc[P.strat_sample(early["y"].values, P.CIC_ROWS, P.SPLIT_SEED)].reset_index(drop=True)
    late = read_days(["Thursday-*.csv", "Friday-*.csv"])
    ds = P.prepare("CICIDS2017-days", early, late, [])
    del early, late
else:
    sys.exit("dataset must be NSL-KDD, UNSW-NB15, CICIDS2017 or CICIDS2017-days")
HAS_T = ds["Xte"] is not None

# labels of the evaluation samples (same indices as prepare())
idx_a = P.strat_sample(ds["yho"], P.EVAL_N, P.SPLIT_SEED)
yA = ds["yho"][idx_a]
assert np.array_equal(ds["Xho"][idx_a], ds["samples"]["A"])
if HAS_T:
    idx_t = P.strat_sample(ds["yte"], P.EVAL_N, P.SPLIT_SEED); yT = ds["yte"][idx_t]
    assert np.array_equal(ds["Xte"][idx_t], ds["samples"]["T"])
else:
    yT = np.array([])
bg = ds["Xtr"][P.strat_sample(ds["ytr"], 100, P.SPLIT_SEED)]
np.savez_compressed(os.path.join(out, f"meta_{dsname}.npz"), features=np.array(ds["features"]), yA=yA, yT=yT,
                    XA=ds["samples"]["A"], XT=ds["samples"].get("T", np.zeros((0, 0))), bg=bg)
if "--corr" in sys.argv:   # R1.3: correlation of all feature pairs on the training partition
    import pandas as pd
    pd.DataFrame(ds["Xtr"], columns=ds["features"]).corr(method="spearman").to_csv(os.path.join(out, f"spearman_{dsname}.csv"))


def interventional_prob(model, X):
    ex = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional", model_output="probability")
    sv = ex.shap_values(X, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


for seed in SEEDS:
    sub = P.strat_sample(ds["ytr"], int(round(P.TRAIN_FRAC * len(ds["ytr"]))), seed)
    Xtr, ytr = ds["Xtr"][sub], ds["ytr"][sub]
    for m in P.MODELS:
        f = os.path.join(out, f"{dsname}_{m}_{seed}.npz")
        if os.path.exists(f):
            continue
        t0 = time.time()
        model = P.build_model(m, seed).fit(Xtr, ytr)
        svA = P.shap_matrix(m, model, ds["samples"]["A"])
        svT = P.shap_matrix(m, model, ds["samples"]["T"]) if HAS_T else np.zeros((0, 0))
        pA = model.predict(ds["samples"]["A"]); pT = model.predict(ds["samples"]["T"]) if HAS_T else np.zeros(0)
        t1 = time.time()
        svI = None if NO_INT else interventional_prob(model, ds["samples"]["A"])
        t2 = time.time()
        np.savez_compressed(f, svA=svA.astype(np.float32), svT=svT.astype(np.float32), pA=pA, pT=pT,
                            **({} if svI is None else {"svA_int_prob": svI.astype(np.float32)}))
        logging.info("%s seed %d %-4s fit+pathSHAP %.1fs  interventional %.1fs  acc A %.4f T %.4f",
                     dsname, seed, m, t1 - t0, t2 - t1, (pA == yA).mean(), (pT == yT).mean() if HAS_T else float("nan"))
logging.info("DONE %s %s", dsname, seeds)
