"""P12 revision 3: re-run of the held-out versus test comparison without the test rows that also occur in the training or
in the held-out partition.
The detectors of seeds 42-51 are rebuilt exactly. Every row of the test partition whose feature vector occurs in the training
or in the held-out partition is removed, a new stratified sample T of 2,000 records is drawn from the rest with the same fixed
seed, and performance, predictions and path-dependent SHAP values on T are saved. Samples A and B do not change, so their
values are taken from the main results and from the arrays of p12_rev_rerun.py (see p12_rev_clean_analysis.py).
Usage: python3 p12_rev_clean_test.py <P12_run_v2.0.py> <papers dir> <out dir> <dataset> <seeds, e.g. 42-51>
"""
import sys, os, time, logging
import numpy as np, pandas as pd
run_py, papers, out, name, seeds = sys.argv[1:6]
sys.argv = [sys.argv[0], run_py, papers, out]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p12_rev_audit import P, load, keys

a, b = (int(x) for x in seeds.split("-"))
ds, _ = load(name)
seen = np.isin(keys(ds["Xte"]), np.r_[keys(ds["Xtr"]), keys(ds["Xho"])])
Xc, yc = ds["Xte"][~seen], ds["yte"][~seen]
it = P.strat_sample(yc, P.EVAL_N, P.SPLIT_SEED); XT, yT = Xc[it], yc[it]
np.savez_compressed(os.path.join(out, "meta_%s.npz" % name), features=np.array(ds["features"]), yT=yT, kept=~seen)
logging.info("%s: test rows %d, removed %d, kept %d (attack %.4f)", name, len(seen), seen.sum(), len(yc), yc.mean())
for s in range(a, b + 1):
    sub = P.strat_sample(ds["ytr"], int(round(P.TRAIN_FRAC * len(ds["ytr"]))), s)
    for m in P.MODELS:
        f = os.path.join(out, "%s_%s_%d.npz" % (name, m, s))
        if os.path.exists(f):
            continue
        t0 = time.time()
        model = P.build_model(m, s).fit(ds["Xtr"][sub], ds["ytr"][sub])
        full, clean = P.performance(model, ds["Xte"], ds["yte"]), P.performance(model, Xc, yc)
        svT = P.shap_matrix(m, model, XT)
        np.savez_compressed(f, svT=svT.astype(np.float32), pT=model.predict(XT), f1_full=full["f1_attack"], f1_clean=clean["f1_attack"],
                            acc_full=full["accuracy"], acc_clean=clean["accuracy"])
        logging.info("%s seed %d %-4s %.0fs F1 full %.4f clean %.4f acc full %.4f clean %.4f", name, s, m, time.time() - t0,
                     full["f1_attack"], clean["f1_attack"], full["accuracy"], clean["accuracy"])
logging.info("DONE %s", name)
