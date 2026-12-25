"""P12 revision 3: held-out versus test comparison on the test rows that occur neither in the training
nor in the held-out partition.
Inputs: arrays of p12_rev_clean_test.py (new sample T), of p12_rev_rerun.py (samples A and their predictions) and the main
results of seeds 42-51 (importance on A and B, performance).
  * clean_performance.csv : attack-class F1 and accuracy on the full and on the overlap-free test partition
  * clean_shift_table.csv : A-B against A-T as in Table 9, with Wilcoxon tests and Holm correction, full and overlap-free T
  * r21_table.csv         : the controls of Section 3.6 (v) and (vi) with the overlap-free T (p12_rev_r12_r21.py, unchanged)
Usage: python3 p12_rev_clean_analysis.py <P12_run_v2.0.py> <clean dir> <main results dir> <out dir> --arrays DIR [DIR ...]
"""
import sys, os, glob, shutil, subprocess, tempfile, importlib.util
import numpy as np, pandas as pd

run_py, clean, main, out = sys.argv[1:5]; ARR = sys.argv[sys.argv.index("--arrays") + 1:]
spec = importlib.util.spec_from_file_location("p12", run_py); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
os.makedirs(out, exist_ok=True)
SEEDS, MODELS, NICE = range(42, 52), P.MODELS, P.MODEL_LABELS
find = lambda n: next(os.path.join(d, n) for d in ARR if os.path.exists(os.path.join(d, n)))
HAVE = [d for d in ("NSL-KDD", "UNSW-NB15", "CICIDS2017-days") if len(glob.glob(os.path.join(clean, d + "_*_*.npz"))) == 40]

# performance
rows = [dict(dataset=d, model=m, seed=s, **{k: float(np.load(os.path.join(clean, "%s_%s_%d.npz" % (d, m, s)))[k])
        for k in ("f1_full", "f1_clean", "acc_full", "acc_clean")}) for d in HAVE for m in MODELS for s in SEEDS]
F = pd.DataFrame(rows); F.to_csv(os.path.join(out, "clean_performance_per_seed.csv"), index=False)
T = F.groupby(["dataset", "model"])[["f1_full", "f1_clean", "acc_full", "acc_clean"]].agg(["mean", "std"])
T.columns = ["_".join(c) for c in T.columns]; T.to_csv(os.path.join(out, "clean_performance.csv")); print(T.round(3).to_string())
chk = pd.concat([pd.read_csv(os.path.join(main, "seed_%d" % s, "performance.csv")) for s in SEEDS])
chk = chk[chk.eval_set == "official test"].merge(F, on=["dataset", "model", "seed"])
print("largest difference between rebuilt and saved F1 on the full test file: %.2e" % (chk.f1_attack - chk.f1_full).abs().max())

# Table 9 with both versions of sample T
G = pd.concat([pd.read_csv(os.path.join(main, "seed_%d" % s, "global_importance.csv")) for s in SEEDS])
rows = []
for d in [x for x in HAVE if x != "CICIDS2017-days"]:
    for m in MODELS:
        for s in SEEDS:
            g = G[(G.dataset == d) & (G.model == m) & (G.seed == s)]
            v = {k: g[g["sample"] == k].mean_abs_shap.to_numpy() for k in "ABT"}
            v["Tc"] = np.abs(np.load(os.path.join(clean, "%s_%s_%d.npz" % (d, m, s)))["svT"]).astype(float).mean(0)
            o = {k: P.ranking(v[k], (d, m, s, k[0])) for k in v}
            for k in ("B", "T", "Tc"):
                rows.append(dict(dataset=d, model=m, seed=s, pair="A-" + k, **P.pair_metrics(v["A"], o["A"], v[k], o[k])))
R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "clean_shift_pairs.csv"), index=False)
MET = ["jaccard@5", "jaccard@10", "jaccard@20", "rbo", "kendall_tau"]; tab = []
for d in R.dataset.unique():
    for c in MET:
        for t in ("A-T", "A-Tc"):
            ps = []
            for m in MODELS:
                w = R[(R.dataset == d) & (R.model == m)].pivot(index="seed", columns="pair", values=c)
                ps.append(P.wilcoxon_p(w["A-B"], w[t]))
                tab.append(dict(dataset=d, model=m, metric=c, test_sample="full" if t == "A-T" else "overlap-free",
                                A_B=w["A-B"].mean(), A_T=w[t].mean(), p=ps[-1]))
            for r, h in zip(tab[-4:], P.holm(ps)):
                r["p_holm"] = h
B = pd.DataFrame(tab); B.to_csv(os.path.join(out, "clean_shift_table.csv"), index=False)
print(B[B.metric.isin(["jaccard@5", "rbo", "kendall_tau"])].round(3).to_string(index=False))

# controls: same script as before, with the arrays of T replaced
def controls(dsets, sub):
    tmp = tempfile.mkdtemp()
    for d in dsets:
        a, c = np.load(find("meta_%s.npz" % d), allow_pickle=True), np.load(os.path.join(clean, "meta_%s.npz" % d), allow_pickle=True)
        np.savez(os.path.join(tmp, "meta_%s.npz" % d), yA=a["yA"], yT=c["yT"])
        for m in MODELS:
            for s in SEEDS:
                n = "%s_%s_%d.npz" % (d, m, s); a, c = np.load(find(n)), np.load(os.path.join(clean, n))
                np.savez(os.path.join(tmp, n), svA=a["svA"], pA=a["pA"], svT=c["svT"], pT=c["pT"])
    o = os.path.join(out, sub); os.makedirs(o, exist_ok=True)
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "p12_rev_r12_r21.py"), run_py, tmp, o] + dsets,
                       capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-1500:] if r.returncode else ""); shutil.rmtree(tmp)
    for f in ("r12_within.csv", "r12_cross.csv", "r12_scale.csv"):
        if os.path.exists(os.path.join(o, f)):
            os.remove(os.path.join(o, f))
a = [d for d in HAVE if d != "CICIDS2017-days"]
if a: controls(a, "controls_official_test")
if "CICIDS2017-days" in HAVE: controls(["CICIDS2017-days"], "controls_time_split")
