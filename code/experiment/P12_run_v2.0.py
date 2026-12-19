"""
Paper 12 (v2.0, 4 Nov 2026) - How stable are SHAP explanations of network intrusion detectors?
v2.0 = v1.0 with CICIDS2017 included (JJCIT version), run on the workstation VM; the CICIDS2017 file is read
with float32 columns so that it fits in the VM memory; outputs go to results_v2.0. Nothing else changed.
Overnight batch run: DT, RF, XGBoost and LightGBM on NSL-KDD, UNSW-NB15 and CICIDS 2017 (cleaned).

Design (approved 27 Sep 2026)
  * Binary task: normal (0) vs attack (1)
  * 10 retraining seeds (42-51). For each seed, every model is trained on a stratified 90% subsample
    of the training partition and uses that seed for its own randomness (RF bootstrap, XGBoost and
    LightGBM row/column subsampling). This mimics retraining the same IDS on refreshed data.
  * Exact TreeSHAP for every model (shap.TreeExplainer for DT and RF; the built-in TreeSHAP of
    XGBoost and LightGBM, i.e. pred_contribs / pred_contrib)
  * Fixed evaluation samples, identical for every seed and model (2,000 records each, stratified):
        A = held-out sample, B = a second, disjoint held-out sample, T = official test sample
    (CICIDS 2017 has no official test set, so it has A and B only)
  * Agreement measures between global rankings (mean |SHAP| on a sample): top-k Jaccard (k = 5, 10, 20),
    rank-biased overlap (RBO, p = 0.9), Kendall tau-b, and the top-k intersection over N runs used by
    Arreche et al. (IEEE Access 2024) for their stability metric
  * Local agreement: per-record top-5 Jaccard on sample A
  * Three comparisons: (a) across seeds of the same model, (b) across model families at the same seed,
    (c) held-out vs official test (A-T) against a sampling-noise control (A-B)
  * Random-ranking baselines; Friedman, Wilcoxon signed-rank and Holm correction

How to run (Anaconda Prompt)
  pip install shap xgboost lightgbm                      (once)
  cd /d "H:\\My Drive\\Publish\\Papers\\Paper12"
  python P12_run_v1.0.py --quick                          (check everything works, a few minutes)
  python P12_run_v1.0.py                                  (full run, several hours)

Other options
  --seeds 42 43           run only these seeds
  --aggregate-only        rebuild summary tables and figures from finished seeds
  --papers-dir PATH       folder that contains Paper6, Paper7 and Paper12 (default: H:, then G:, then Colab path)
  --skip-cic             use NSL-KDD and UNSW-NB15 only
  --cic-file PATH         the CICIDS 2017 cleaned CSV (default: C:\P12data\cicids2017_cleaned.csv if it exists,
                          otherwise Paper7\cicids2017_cleaned.csv). Google Drive for desktop can fail to stream
                          this 700 MB file ("OSError: [Errno 22] Invalid argument"); a local copy avoids that.

Data: NSL-KDD and UNSW-NB15 from Paper6, cicids2017_cleaned.csv from Paper7.
Outputs go to Paper12/results_v1.0/ (Paper12/results_v1.0_quicktest/ with --quick).
The progress log is run_log.txt in that folder.
"""
import argparse
import glob
import itertools
import json
import logging
import os
import sys
import time
import traceback
import warnings
import zlib

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ configuration
SEEDS = list(range(42, 52))               # 10 retraining seeds
MODELS = ["DT", "RF", "XGB", "LGBM"]
MODEL_LABELS = {"DT": "DT", "RF": "RF", "XGB": "XGBoost", "LGBM": "LightGBM"}
KS = [5, 10, 20]                           # top-k sizes for the set-based measures
LOCAL_K = 5
RBO_P = 0.9
EVAL_N = 2000                              # records per evaluation sample
HOLDOUT_FRAC = 0.20
TRAIN_FRAC = 0.90                          # per-seed stratified subsample of the training partition
SPLIT_SEED = 2026                          # fixes partitions and evaluation samples for the whole study
CIC_ROWS = 300_000                         # fixed stratified sample of the cleaned CICIDS 2017 file
N_RANDOM = 2000                            # random-ranking pairs for the baselines

NSL_CAT = ['protocol_type', 'service', 'flag']
UNSW_CAT = ['proto', 'service', 'state']
NSL_COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land',
    'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in', 'num_compromised',
    'root_shell', 'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login',
    'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
    'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

# Figure colors: fixed categorical order per model; random baseline drawn as a neutral dashed reference
MODEL_COLORS = {"DT": "#2a78d6", "RF": "#eb6834", "XGB": "#1baf7a", "LGBM": "#8a5cc7"}
BASELINE_COLOR = "#6b6a66"
INK = "#0b0b0b"
INK_2 = "#52514e"

log = logging.getLogger("P12")
QUICK = False


# ------------------------------------------------------------------ helpers
def setup_logging(out_dir):
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(os.path.join(out_dir, "run_log.txt"), encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.handlers = [fh, sh]


def keep_awake(on):
    """Stop Windows from sleeping while the run is in progress (no effect on other systems).
    Closing the lid or choosing Sleep manually still suspends the laptop."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
        return True
    except Exception:
        return False


def find_papers_dir(cli_value):
    candidates = [cli_value] if cli_value else [
        r"H:\My Drive\Publish\Papers",                  # laptop
        r"G:\My Drive\Publish\Papers",                  # office workstation
        "/content/drive/MyDrive/Publish/Papers",        # Google Colab
    ]
    for c in candidates:
        if c and os.path.isdir(os.path.join(c, "Paper6")):
            return c
    sys.exit("Could not find the Papers folder (looked for Paper6 inside: %s). "
             "Use --papers-dir to point to it." % ", ".join(str(c) for c in candidates))


def stable_rng(*parts):
    # Reproducible random stream for a given key (used only to break ties in rankings)
    return np.random.RandomState(zlib.crc32("|".join(str(p) for p in parts).encode()) % (2 ** 31))


def encode_categoricals(train, test, cat_cols):
    # Codes fitted on the training file; categories seen only in the test file become -1
    for col in cat_cols:
        codes = {v: i for i, v in enumerate(sorted(train[col].astype(str).unique()))}
        train[col] = train[col].astype(str).map(codes).astype(int)
        if test is not None:
            test[col] = test[col].astype(str).map(codes).fillna(-1).astype(int)
    return train, test


def strat_sample(y, n, seed, exclude=None):
    """Indices of a stratified random sample of size n (optionally excluding some indices)."""
    from sklearn.model_selection import train_test_split
    pool = np.arange(len(y))
    if exclude is not None:
        pool = np.setdiff1d(pool, exclude)
    if n >= len(pool):
        return pool
    idx, _ = train_test_split(pool, train_size=n, stratify=y[pool], random_state=seed)
    return np.sort(idx)


# ------------------------------------------------------------------ data
def read_nsl(path):
    df = pd.read_csv(path, names=NSL_COLUMNS)
    df["y"] = (df["label"].astype(str).str.strip() != "normal").astype(int)
    return df.drop(columns=["label", "difficulty"])


def read_unsw(path):
    df = pd.read_csv(path)
    df["y"] = df["label"].astype(int)
    return df.drop(columns=["id", "attack_cat", "label"])      # attack_cat would leak the label


def read_cic(path):
    cols = pd.read_csv(path, nrows=0).columns
    dt = {c: "float32" for c in cols if c.strip() != "Attack Type"}
    df = pd.read_csv(path, dtype=dt, low_memory=False)
    df.columns = df.columns.str.strip()
    df["y"] = (df["Attack Type"].astype(str).str.strip().str.lower() != "normal traffic").astype(int)
    df = df.drop(columns=["Attack Type"]).replace([np.inf, -np.inf], np.nan).dropna()
    return df


def prepare(name, train_df, test_df, cat_cols):
    """Deduplicate, encode, split the training file into training partition and held-out partition,
    drop constant features, and draw the fixed evaluation samples."""
    from sklearn.model_selection import train_test_split
    train_df = train_df.drop_duplicates().reset_index(drop=True)
    if test_df is not None:
        test_df = test_df.drop_duplicates().reset_index(drop=True)
    train_df, test_df = encode_categoricals(train_df, test_df, cat_cols)

    tr_part, held = train_test_split(train_df, test_size=HOLDOUT_FRAC, stratify=train_df["y"],
                                     random_state=SPLIT_SEED)
    tr_part, held = tr_part.reset_index(drop=True), held.reset_index(drop=True)
    if QUICK:
        keep = strat_sample(tr_part["y"].values, 20000, SPLIT_SEED)
        tr_part = tr_part.iloc[keep].reset_index(drop=True)

    features = [c for c in tr_part.columns if c != "y" and tr_part[c].nunique() > 1]
    to_xy = lambda d: (d[features].to_numpy(dtype=np.float32), d["y"].to_numpy(dtype=int))
    Xtr, ytr = to_xy(tr_part)
    Xho, yho = to_xy(held)

    n_eval = 300 if QUICK else EVAL_N
    idx_a = strat_sample(yho, n_eval, SPLIT_SEED)
    idx_b = strat_sample(yho, n_eval, SPLIT_SEED + 1, exclude=idx_a)
    samples = {"A": Xho[idx_a], "B": Xho[idx_b]}
    ds = {"name": name, "features": features, "Xtr": Xtr, "ytr": ytr, "Xho": Xho, "yho": yho,
          "samples": samples, "Xte": None, "yte": None}
    if test_df is not None:
        Xte, yte = to_xy(test_df)
        samples["T"] = Xte[strat_sample(yte, n_eval, SPLIT_SEED)]
        ds["Xte"], ds["yte"] = Xte, yte
    log.info("  %-10s features=%d  train=%d (attack %.3f)  held-out=%d  test=%s  samples=%s",
             name, len(features), len(ytr), ytr.mean(), len(yho),
             "-" if test_df is None else len(ds["yte"]), {k: len(v) for k, v in samples.items()})
    return ds


def find_cic_file(papers, cli_value):
    candidates = [cli_value] if cli_value else [
        r"C:\P12data\cicids2017_cleaned.csv",               # local copy on the laptop (recommended)
        os.path.join(papers, "Paper7", "cicids2017_cleaned.csv"),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def load_datasets(papers, cic_file=None, skip_cic=False):
    p6, p7 = os.path.join(papers, "Paper6"), os.path.join(papers, "Paper7")
    out = []
    out.append(prepare("NSL-KDD", read_nsl(os.path.join(p6, "KDDTrain+.txt")),
                       read_nsl(os.path.join(p6, "KDDTest+.txt")), NSL_CAT))
    out.append(prepare("UNSW-NB15", read_unsw(os.path.join(p6, "UNSW_NB15_training-set.csv")),
                       read_unsw(os.path.join(p6, "UNSW_NB15_testing-set.csv")), UNSW_CAT))
    if skip_cic:
        log.info("  CICIDS 2017 skipped (--skip-cic)")
        return out
    cic_path = find_cic_file(papers, cic_file)
    if cic_path:
        log.info("  Reading CICIDS 2017 from %s", cic_path)
        try:
            cic = read_cic(cic_path)
        except OSError as err:
            sys.exit("Could not read %s (%s).\nGoogle Drive could not stream the file. Copy it to a local "
                     "folder, e.g.  C:\\P12data\\cicids2017_cleaned.csv , and run the script again." % (cic_path, err))
        cic = cic.drop_duplicates().reset_index(drop=True)
        n_rows = 60000 if QUICK else CIC_ROWS
        cic = cic.iloc[strat_sample(cic["y"].values, n_rows, SPLIT_SEED)].reset_index(drop=True)
        out.append(prepare("CICIDS2017", cic, None, []))
    else:
        log.warning("  CICIDS 2017 file not found at %s - it will be skipped", cic_path)
    return out


# ------------------------------------------------------------------ models and SHAP
def build_model(name, seed):
    if name == "DT":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=20, min_samples_leaf=2, random_state=seed)
    if name == "RF":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=20 if QUICK else 100, max_depth=15, min_samples_leaf=2,
                                      max_features="sqrt", n_jobs=-1, random_state=seed)
    if name == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=50 if QUICK else 300, max_depth=6, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                             eval_metric="logloss", n_jobs=-1, random_state=seed)
    if name == "LGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=50 if QUICK else 300, num_leaves=31, learning_rate=0.1,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              n_jobs=-1, random_state=seed, verbose=-1)
    raise ValueError(name)


def shap_matrix(name, model, X):
    """Exact TreeSHAP values for the attack class, shape (records, features)."""
    if name == "XGB":
        import xgboost as xgb
        contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        return np.asarray(contrib)[:, :-1]                     # last column is the bias term
    if name == "LGBM":
        contrib = model.predict(X, pred_contrib=True)
        return np.asarray(contrib)[:, :-1]                     # last column is the bias term
    import shap
    sv = shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    if isinstance(sv, list):                                   # older shap: one array per class
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                                           # newer shap: (records, features, classes)
        sv = sv[:, :, 1]
    return sv


def performance(model, X, y):
    from sklearn.metrics import accuracy_score, f1_score
    pred = model.predict(X)
    return {"accuracy": accuracy_score(y, pred), "f1_attack": f1_score(y, pred, pos_label=1),
            "f1_macro": f1_score(y, pred, average="macro")}


def run_seed(seed, datasets, seed_dir):
    os.makedirs(seed_dir, exist_ok=True)
    perf_rows, imp_rows, time_rows = [], [], []
    for ds in datasets:
        sub = strat_sample(ds["ytr"], int(round(TRAIN_FRAC * len(ds["ytr"]))), seed)
        Xtr, ytr = ds["Xtr"][sub], ds["ytr"][sub]
        for m in MODELS:
            t0 = time.time()
            model = build_model(m, seed).fit(Xtr, ytr)
            fit_s = time.time() - t0
            evals = [("held-out", ds["Xho"], ds["yho"])]
            if ds["Xte"] is not None:
                evals.append(("official test", ds["Xte"], ds["yte"]))
            for ev_name, Xe, ye in evals:
                perf_rows.append({"dataset": ds["name"], "model": m, "seed": seed, "eval_set": ev_name,
                                  **performance(model, Xe, ye)})
            shap_s = 0.0
            for s_name, Xs in ds["samples"].items():
                t1 = time.time()
                sv = shap_matrix(m, model, Xs)
                shap_s += time.time() - t1
                if sv.shape != Xs.shape:
                    raise RuntimeError("SHAP shape %s does not match data %s (%s, %s)"
                                       % (sv.shape, Xs.shape, ds["name"], m))
                imp = np.abs(sv).mean(axis=0)
                for f, v in zip(ds["features"], imp):
                    imp_rows.append({"dataset": ds["name"], "model": m, "seed": seed, "sample": s_name,
                                     "feature": f, "mean_abs_shap": float(v)})
                if s_name == "A":
                    np.savez_compressed(os.path.join(seed_dir, "local_%s_%s.npz" % (ds["name"], m)),
                                        shap=sv.astype(np.float32))
            time_rows.append({"dataset": ds["name"], "model": m, "seed": seed,
                              "fit_seconds": round(fit_s, 2), "shap_seconds": round(shap_s, 2)})
            log.info("[seed %d] %-10s %-4s fit %.1fs  SHAP %.1fs  held-out F1(attack)=%.4f",
                     seed, ds["name"], m, fit_s, shap_s,
                     [r for r in perf_rows if r["dataset"] == ds["name"] and r["model"] == m
                      and r["eval_set"] == "held-out"][-1]["f1_attack"])
    pd.DataFrame(perf_rows).to_csv(os.path.join(seed_dir, "performance.csv"), index=False)
    pd.DataFrame(imp_rows).to_csv(os.path.join(seed_dir, "global_importance.csv"), index=False)
    pd.DataFrame(time_rows).to_csv(os.path.join(seed_dir, "timing.csv"), index=False)


# ------------------------------------------------------------------ agreement measures
def ranking(values, key):
    """Feature indices from most to least important; exact ties broken at random (reproducibly),
    so that features with equal (e.g. zero) importance do not create artificial agreement."""
    tie = stable_rng(*key).rand(len(values))
    return np.lexsort((tie, -np.asarray(values)))


def jaccard_top(o1, o2, k):
    a, b = set(o1[:k]), set(o2[:k])
    return len(a & b) / len(a | b)


def rbo(o1, o2, p=RBO_P):
    """Extrapolated rank-biased overlap (Webber et al., 2010) for two full rankings of the same items."""
    depth = len(o1)
    seen1, seen2, overlap, total = set(), set(), 0, 0.0
    for d in range(1, depth + 1):
        x, y = o1[d - 1], o2[d - 1]
        if x == y:
            overlap += 1
        else:
            overlap += (x in seen2) + (y in seen1)
        seen1.add(x)
        seen2.add(y)
        total += (overlap / d) * p ** d
    return (overlap / depth) * p ** depth + (1 - p) / p * total


def kendall(v1, v2):
    from scipy.stats import kendalltau
    t = kendalltau(v1, v2)[0]                                   # tau-b (handles ties)
    return 0.0 if np.isnan(t) else float(t)


def pair_metrics(v1, o1, v2, o2):
    out = {"jaccard@%d" % k: jaccard_top(o1, o2, k) for k in KS if k <= len(o1)}
    out["rbo"] = rbo(o1, o2)
    out["kendall_tau"] = kendall(v1, v2)
    return out


def exai_intersection(orders, k):
    """Top-k features common to all runs divided by k (stability metric of Arreche et al., 2024)."""
    common = set(orders[0][:k])
    for o in orders[1:]:
        common &= set(o[:k])
    return len(common) / k


def random_baseline(n_feat, n_runs_list, seed=SPLIT_SEED):
    rng = np.random.RandomState(seed)
    rows = []
    for _ in range(N_RANDOM if not QUICK else 200):
        v1, v2 = rng.rand(n_feat), rng.rand(n_feat)
        rows.append(pair_metrics(v1, np.argsort(-v1), v2, np.argsort(-v2)))
    base = pd.DataFrame(rows).mean().to_dict()
    for n_runs in n_runs_list:
        for k in KS:
            if k <= n_feat:
                base["exai@%d_N%d" % (k, n_runs)] = np.mean(
                    [exai_intersection([rng.permutation(n_feat) for _ in range(n_runs)], k)
                     for _ in range(500 if not QUICK else 50)])
    # Local: two random top-5 sets
    sims = []
    for _ in range(N_RANDOM):
        a, b = set(rng.choice(n_feat, LOCAL_K, replace=False)), set(rng.choice(n_feat, LOCAL_K, replace=False))
        sims.append(len(a & b) / len(a | b))
    base["local_jaccard@%d" % LOCAL_K] = float(np.mean(sims))
    return base


# ------------------------------------------------------------------ statistics
def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m, running = len(idx), 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def wilcoxon_p(x, y=None, alternative="two-sided"):
    from scipy.stats import wilcoxon
    x = np.asarray(x, dtype=float)
    d = x - (0 if y is None else np.asarray(y, dtype=float))
    if len(d) < 2 or np.allclose(d, 0):
        return np.nan
    try:
        return float(wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue)
    except ValueError:
        return np.nan


def friedman_p(columns):
    from scipy.stats import friedmanchisquare
    try:
        return float(friedmanchisquare(*columns).pvalue)
    except ValueError:
        return np.nan


def ms(series):
    return "%.3f ± %.3f" % (np.mean(series), np.std(series, ddof=1) if len(series) > 1 else 0.0)


# ------------------------------------------------------------------ aggregation
def aggregate(out_dir):
    dirs = sorted(d for d in glob.glob(os.path.join(out_dir, "seed_*"))
                  if os.path.exists(os.path.join(d, "DONE.json")))
    if len(dirs) < 2:
        log.info("Summary needs at least 2 finished seeds (have %d)", len(dirs))
        return
    agg_dir = os.path.join(out_dir, "summary")
    os.makedirs(agg_dir, exist_ok=True)
    load = lambda f: pd.concat([pd.read_csv(os.path.join(d, f)) for d in dirs], ignore_index=True)
    perf, imp, timing = load("performance.csv"), load("global_importance.csv"), load("timing.csv")
    seeds = sorted(imp["seed"].unique())
    datasets = list(dict.fromkeys(imp["dataset"]))
    metrics_order = ["jaccard@%d" % k for k in KS] + ["rbo", "kendall_tau"]

    # Importance vectors and rankings
    vec, order, feats = {}, {}, {}
    for (dsn, m, s, smp), g in imp.groupby(["dataset", "model", "seed", "sample"], sort=False):
        feats[dsn] = list(g["feature"])
        v = g["mean_abs_shap"].to_numpy()
        vec[(dsn, m, s, smp)] = v
        order[(dsn, m, s, smp)] = ranking(v, (dsn, m, s, smp))

    baselines = {dsn: random_baseline(len(feats[dsn]), [3, len(seeds)]) for dsn in datasets}
    pd.DataFrame([{"dataset": d, **b} for d, b in baselines.items()]).to_csv(
        os.path.join(agg_dir, "random_baseline.csv"), index=False)

    # ---- (a) within-model agreement across seeds (sample A)
    pair_rows = []
    for dsn in datasets:
        for m in MODELS:
            for s1, s2 in itertools.combinations(seeds, 2):
                k1, k2 = (dsn, m, s1, "A"), (dsn, m, s2, "A")
                if k1 in vec and k2 in vec:
                    pair_rows.append({"dataset": dsn, "model": m, "seed_1": s1, "seed_2": s2,
                                      **pair_metrics(vec[k1], order[k1], vec[k2], order[k2])})
    within = pd.DataFrame(pair_rows)
    within.to_csv(os.path.join(agg_dir, "within_model_pairs.csv"), index=False)
    metrics = [c for c in metrics_order if c in within.columns]

    def per_seed_scores(df, dsn, m, metric):
        g = df[(df.dataset == dsn) & (df.model == m)]
        return np.array([g[(g.seed_1 == s) | (g.seed_2 == s)][metric].mean() for s in seeds])

    within_tab, exai_rows = [], []
    for dsn in datasets:
        for m in MODELS:
            g = within[(within.dataset == dsn) & (within.model == m)]
            if g.empty:
                continue
            row = {"dataset": dsn, "model": MODEL_LABELS[m]}
            for c in metrics:
                row[c] = ms(g[c])
                row[c + " (random)"] = "%.3f" % baselines[dsn][c]
            within_tab.append(row)
            orders = [order[(dsn, m, s, "A")] for s in seeds]
            er = {"dataset": dsn, "model": MODEL_LABELS[m]}
            for k in KS:
                if k <= len(feats[dsn]):
                    er["top-%d, first 3 seeds" % k] = exai_intersection(orders[:3], k)
                    er["top-%d, first 3 (random)" % k] = baselines[dsn]["exai@%d_N3" % k]
                    er["top-%d, all %d seeds" % (k, len(seeds))] = exai_intersection(orders, k)
                    er["top-%d, all (random)" % k] = baselines[dsn]["exai@%d_N%d" % (k, len(seeds))]
            exai_rows.append(er)
    pd.DataFrame(within_tab).to_csv(os.path.join(agg_dir, "table_within_model_stability.csv"), index=False)
    pd.DataFrame(exai_rows).round(3).to_csv(os.path.join(agg_dir, "table_exai_intersection.csv"), index=False)

    # Statistics for (a): Friedman across models; pairwise Wilcoxon; each model vs random (one-sided)
    stat_rows = []
    for dsn in datasets:
        for c in metrics:
            cols = {m: per_seed_scores(within, dsn, m, c) for m in MODELS}
            stat_rows.append({"comparison": "(a) Friedman across models", "dataset": dsn, "metric": c,
                              "detail": "DT, RF, XGBoost, LightGBM", "p": friedman_p(list(cols.values()))})
            for m1, m2 in itertools.combinations(MODELS, 2):
                stat_rows.append({"comparison": "(a) model vs model", "dataset": dsn, "metric": c,
                                  "detail": "%s vs %s (median diff %.3f)" % (
                                      MODEL_LABELS[m1], MODEL_LABELS[m2], np.median(cols[m1] - cols[m2])),
                                  "p": wilcoxon_p(cols[m1], cols[m2])})
            for m in MODELS:
                stat_rows.append({"comparison": "(a) model vs random", "dataset": dsn, "metric": c,
                                  "detail": "%s > random %.3f" % (MODEL_LABELS[m], baselines[dsn][c]),
                                  "p": wilcoxon_p(cols[m] - baselines[dsn][c], alternative="greater")})

    # ---- (b) agreement across model families at the same seed (sample A)
    cross_rows = []
    for dsn in datasets:
        for s in seeds:
            for m1, m2 in itertools.combinations(MODELS, 2):
                k1, k2 = (dsn, m1, s, "A"), (dsn, m2, s, "A")
                if k1 in vec and k2 in vec:
                    cross_rows.append({"dataset": dsn, "seed": s, "model_1": m1, "model_2": m2,
                                       **pair_metrics(vec[k1], order[k1], vec[k2], order[k2])})
    cross = pd.DataFrame(cross_rows)
    cross.to_csv(os.path.join(agg_dir, "cross_model_pairs.csv"), index=False)
    cross_tab = []
    for (dsn, m1, m2), g in cross.groupby(["dataset", "model_1", "model_2"], sort=False):
        cross_tab.append({"dataset": dsn, "pair": "%s–%s" % (MODEL_LABELS[m1], MODEL_LABELS[m2]),
                          **{c: ms(g[c]) for c in metrics}})
    pd.DataFrame(cross_tab).to_csv(os.path.join(agg_dir, "table_cross_model_agreement.csv"), index=False)
    for dsn in datasets:
        for c in metrics:
            w = np.mean([per_seed_scores(within, dsn, m, c) for m in MODELS], axis=0)
            g = cross[cross.dataset == dsn]
            x = np.array([g[g.seed == s][c].mean() for s in seeds])
            stat_rows.append({"comparison": "(b) within-model vs cross-model", "dataset": dsn, "metric": c,
                              "detail": "within %.3f vs cross %.3f" % (w.mean(), x.mean()),
                              "p": wilcoxon_p(w, x)})

    # ---- (c) distribution shift: A-T (held-out vs official test) against A-B (sampling noise)
    shift_rows = []
    for dsn in datasets:
        for m in MODELS:
            for s in seeds:
                ka, kb, kt = (dsn, m, s, "A"), (dsn, m, s, "B"), (dsn, m, s, "T")
                if kt not in vec:
                    continue
                shift_rows.append({"dataset": dsn, "model": m, "seed": s, "pair": "A-B",
                                   **pair_metrics(vec[ka], order[ka], vec[kb], order[kb])})
                shift_rows.append({"dataset": dsn, "model": m, "seed": s, "pair": "A-T",
                                   **pair_metrics(vec[ka], order[ka], vec[kt], order[kt])})
    shift = pd.DataFrame(shift_rows)
    shift_tab = []
    if not shift.empty:
        shift.to_csv(os.path.join(agg_dir, "shift_pairs.csv"), index=False)
        for (dsn, m), g in shift.groupby(["dataset", "model"], sort=False):
            ab, at = g[g.pair == "A-B"].sort_values("seed"), g[g.pair == "A-T"].sort_values("seed")
            row = {"dataset": dsn, "model": MODEL_LABELS[m]}
            for c in metrics:
                row[c + " A-B"] = ms(ab[c])
                row[c + " A-T"] = ms(at[c])
                stat_rows.append({"comparison": "(c) held-out (A-B) vs official test (A-T)", "dataset": dsn,
                                  "metric": c, "detail": "%s: A-B %.3f vs A-T %.3f" % (
                                      MODEL_LABELS[m], ab[c].mean(), at[c].mean()),
                                  "p": wilcoxon_p(ab[c].to_numpy(), at[c].to_numpy())})
            shift_tab.append(row)
        pd.DataFrame(shift_tab).to_csv(os.path.join(agg_dir, "table_shift_agreement.csv"), index=False)

    # ---- local agreement (per-record top-5 Jaccard on sample A)
    local_rows, local_record = [], {}
    for dsn in datasets:
        tops = {}
        for m in MODELS:
            for s, d in zip(seeds, dirs):
                f = os.path.join(d, "local_%s_%s.npz" % (dsn, m))
                if os.path.exists(f):
                    a = np.abs(np.load(f)["shap"])
                    tie = stable_rng("local", dsn, m, s).rand(*a.shape)
                    top = np.lexsort((tie, -a), axis=1)[:, :LOCAL_K]     # ties broken at random
                    mem = np.zeros(a.shape, dtype=bool)
                    np.put_along_axis(mem, top, True, axis=1)
                    tops[(m, s)] = mem
        for m in MODELS:
            per_pair = []
            for s1, s2 in itertools.combinations(seeds, 2):
                if (m, s1) in tops and (m, s2) in tops:
                    inter = (tops[(m, s1)] & tops[(m, s2)]).sum(axis=1)
                    per_pair.append(inter / (2 * LOCAL_K - inter))
            if not per_pair:
                continue
            per_record = np.mean(per_pair, axis=0)
            local_record[(dsn, m)] = per_record
            per_seed = []
            for s in seeds:
                vals = [np.mean(((tops[(m, s)] & tops[(m, t)]).sum(1)) /
                                (2 * LOCAL_K - (tops[(m, s)] & tops[(m, t)]).sum(1)))
                        for t in seeds if t != s and (m, t) in tops and (m, s) in tops]
                per_seed.append(np.mean(vals))
            cross_vals = []
            for m2 in MODELS:
                if m2 == m:
                    continue
                for s in seeds:
                    if (m, s) in tops and (m2, s) in tops:
                        inter = (tops[(m, s)] & tops[(m2, s)]).sum(axis=1)
                        cross_vals.append(np.mean(inter / (2 * LOCAL_K - inter)))
            local_rows.append({"dataset": dsn, "model": MODEL_LABELS[m],
                               "local_jaccard@5 across seeds": ms(np.mean(per_pair, axis=1)),
                               "median record": "%.3f" % np.median(per_record),
                               "records below 0.5": "%.1f%%" % (100 * np.mean(per_record < 0.5)),
                               "local_jaccard@5 vs other models": ms(cross_vals),
                               "random": "%.3f" % baselines[dsn]["local_jaccard@%d" % LOCAL_K],
                               "_per_seed": per_seed})
        if local_rows:
            cols = [r["_per_seed"] for r in local_rows if r["dataset"] == dsn]
            if len(cols) == len(MODELS):
                stat_rows.append({"comparison": "(a) Friedman across models", "dataset": dsn,
                                  "metric": "local_jaccard@5", "detail": "DT, RF, XGBoost, LightGBM",
                                  "p": friedman_p(cols)})
    for r in local_rows:
        r.pop("_per_seed")
    pd.DataFrame(local_rows).to_csv(os.path.join(agg_dir, "table_local_stability.csv"), index=False)

    stats = pd.DataFrame(stat_rows)
    stats["p_holm"] = np.nan
    # Holm family = one comparison type on one dataset and one metric (e.g. the 4 "model vs random" tests)
    for _, g in stats.groupby(["comparison", "dataset", "metric"]):
        stats.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    stats["significant (Holm, 0.05)"] = stats["p_holm"] < 0.05
    stats.round(5).to_csv(os.path.join(agg_dir, "stats_tests.csv"), index=False)

    # ---- detection performance and timing
    perf_tab = []
    for (dsn, m, ev), g in perf.groupby(["dataset", "model", "eval_set"], sort=False):
        perf_tab.append({"dataset": dsn, "model": MODEL_LABELS[m], "eval_set": ev,
                         **{c: ms(g[c]) for c in ["accuracy", "f1_attack", "f1_macro"]}})
    pd.DataFrame(perf_tab).to_csv(os.path.join(agg_dir, "table_performance.csv"), index=False)
    time_tab = timing.groupby(["dataset", "model"], sort=False)[["fit_seconds", "shap_seconds"]].mean().round(1)
    time_tab.reset_index().to_csv(os.path.join(agg_dir, "table_timing.csv"), index=False)

    # ---- most frequent top-5 features per dataset and model (sample A)
    top_rows = []
    for dsn in datasets:
        for m in MODELS:
            counts = {}
            for s in seeds:
                for i in order[(dsn, m, s, "A")][:5]:
                    counts[feats[dsn][i]] = counts.get(feats[dsn][i], 0) + 1
            best = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            top_rows.append({"dataset": dsn, "model": MODEL_LABELS[m], "distinct features in top-5": len(counts),
                             "most frequent (seeds out of %d)" % len(seeds):
                                 "; ".join("%s (%d)" % kv for kv in best[:7])})
    pd.DataFrame(top_rows).to_csv(os.path.join(agg_dir, "table_top5_features.csv"), index=False)

    try:
        make_figures(within, cross, shift, local_record, baselines, datasets, seeds, agg_dir)
    except Exception:
        log.error("Figures failed (tables are saved)\n%s", traceback.format_exc())

    write_text_summary(agg_dir, seeds, within_tab, exai_rows, cross_tab, shift_tab, local_rows,
                       perf_tab, stats, top_rows)
    log.info("Summary updated from %d seeds: %s", len(seeds), agg_dir)


def write_text_summary(agg_dir, seeds, within_tab, exai_rows, cross_tab, shift_tab, local_rows,
                       perf_tab, stats, top_rows):
    lines = ["Paper 12 v1.0 summary (%d seeds: %s)" % (len(seeds), ", ".join(map(str, seeds))),
             "Values are mean ± SD. 'random' = expected value for two random rankings.", ""]
    for title, rows in [("Detection performance", perf_tab),
                        ("(a) Within-model global agreement across seeds (sample A)", within_tab),
                        ("(a) E-XAI top-k intersection (Arreche et al., 2024)", exai_rows),
                        ("(b) Cross-model global agreement at the same seed (sample A)", cross_tab),
                        ("(c) Held-out vs official test", shift_tab),
                        ("Local top-5 agreement (sample A)", local_rows),
                        ("Most frequent top-5 features", top_rows)]:
        lines += ["=" * 100, title, "=" * 100]
        if rows:
            lines.append(pd.DataFrame(rows).to_string(index=False))
        lines.append("")
    lines += ["=" * 100, "Statistical tests (Wilcoxon signed-rank / Friedman over seeds; Holm correction within each "
              "comparison x dataset x metric family)", "=" * 100,
              stats.round(4).to_string(index=False)]
    with open(os.path.join(agg_dir, "P12_v1.0_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


# ------------------------------------------------------------------ figures
def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)
    ax.grid(axis="y", color="#e4e2dd", linewidth=0.6)
    ax.set_axisbelow(True)


def make_figures(within, cross, shift, local_record, baselines, datasets, seeds, agg_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    width = 0.8 / len(MODELS)

    # Figure 1: within-model global agreement across seeds (RBO and Jaccard@5)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric, label in [(axes[0], "rbo", "Rank-biased overlap (p = 0.9)"),
                              (axes[1], "jaccard@5", "Top-5 Jaccard")]:
        for i, m in enumerate(MODELS):
            means = [within[(within.dataset == d) & (within.model == m)][metric].mean() for d in datasets]
            sds = [within[(within.dataset == d) & (within.model == m)][metric].std() for d in datasets]
            x = np.arange(len(datasets)) + (i - (len(MODELS) - 1) / 2) * width
            ax.bar(x, means, width * 0.92, yerr=sds, color=MODEL_COLORS[m], label=MODEL_LABELS[m],
                   error_kw={"elinewidth": 0.8, "ecolor": INK_2, "capsize": 2})
        for j, d in enumerate(datasets):
            ax.hlines(baselines[d][metric], j - 0.42, j + 0.42, colors=BASELINE_COLOR, linestyles="--",
                      linewidth=1, label="Random ranking" if j == 0 else None)
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels(datasets)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(label)
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=8, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.16))
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "fig1_within_model_stability.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: agreement matrix (diagonal = across seeds of the same model; off-diagonal = across models)
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 3.2))
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, datasets):
        mat = np.zeros((len(MODELS), len(MODELS)))
        for i, m1 in enumerate(MODELS):
            for j, m2 in enumerate(MODELS):
                if i == j:
                    mat[i, j] = within[(within.dataset == d) & (within.model == m1)]["rbo"].mean()
                else:
                    g = cross[(cross.dataset == d) & (((cross.model_1 == m1) & (cross.model_2 == m2)) |
                                                     ((cross.model_1 == m2) & (cross.model_2 == m1)))]
                    mat[i, j] = g["rbo"].mean()
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="Blues")
        for i in range(len(MODELS)):
            for j in range(len(MODELS)):
                ax.text(j, i, "%.2f" % mat[i, j], ha="center", va="center", fontsize=8,
                        color="white" if mat[i, j] > 0.6 else INK)
        ax.set_xticks(range(len(MODELS)))
        ax.set_yticks(range(len(MODELS)))
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], rotation=30, ha="right")
        ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS])
        ax.set_title(d, fontsize=9, color=INK)
    fig.colorbar(im, ax=list(axes), shrink=0.8, label="Rank-biased overlap")
    fig.savefig(os.path.join(agg_dir, "fig2_cross_model_agreement.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: held-out vs official test
    if not shift.empty:
        sds_list = list(dict.fromkeys(shift["dataset"]))
        fig, axes = plt.subplots(1, len(sds_list), figsize=(4.6 * len(sds_list), 3.4), squeeze=False)
        for ax, d in zip(axes[0], sds_list):
            for i, m in enumerate(MODELS):
                g = shift[(shift.dataset == d) & (shift.model == m)]
                for off, pair, hatch in [(-0.18, "A-B", None), (0.18, "A-T", "///")]:
                    v = g[g.pair == pair]["rbo"]
                    ax.bar(i + off, v.mean(), 0.34, yerr=v.std(), color=MODEL_COLORS[m],
                           alpha=1.0 if pair == "A-B" else 0.55, hatch=hatch, edgecolor="white",
                           error_kw={"elinewidth": 0.8, "ecolor": INK_2, "capsize": 2})
            ax.set_xticks(range(len(MODELS)))
            ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Rank-biased overlap")
            ax.set_title(d, fontsize=9, color=INK)
            style_axes(ax)
        from matplotlib.patches import Patch
        axes[0][0].legend(handles=[Patch(facecolor=INK_2, label="Held-out A vs held-out B"),
                                   Patch(facecolor=INK_2, alpha=0.55, hatch="///", edgecolor="white",
                                         label="Held-out A vs official test")],
                          frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.08))
        fig.tight_layout()
        fig.savefig(os.path.join(agg_dir, "fig3_shift.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Figure 4: per-record local top-5 agreement across seeds
    if local_record:
        fig, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 3.2), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, d in zip(axes, datasets):
            data = [local_record.get((d, m), np.array([np.nan])) for m in MODELS]
            bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                            medianprops={"color": INK, "linewidth": 1})
            for patch, m in zip(bp["boxes"], MODELS):
                patch.set_facecolor(MODEL_COLORS[m])
                patch.set_alpha(0.85)
            ax.axhline(baselines[d]["local_jaccard@%d" % LOCAL_K], color=BASELINE_COLOR, linestyle="--",
                       linewidth=1)
            ax.set_xticks(range(1, len(MODELS) + 1))
            ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], rotation=30, ha="right")
            ax.set_title(d, fontsize=9, color=INK)
            ax.set_ylim(0, 1.05)
            style_axes(ax)
        axes[0].set_ylabel("Per-record top-5 Jaccard\n(mean over seed pairs)")
        fig.tight_layout()
        fig.savefig(os.path.join(agg_dir, "fig4_local_stability.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    global QUICK
    ap = argparse.ArgumentParser(description="Paper 12 v2.0 run")
    ap.add_argument("--quick", action="store_true", help="short check: 2 seeds, small models, subsampled data")
    ap.add_argument("--seeds", type=int, nargs="+", help="seeds to run (default: 42 to 51)")
    ap.add_argument("--aggregate-only", action="store_true", help="only rebuild summary tables and figures")
    ap.add_argument("--papers-dir", help="folder containing Paper6, Paper7 and Paper12")
    ap.add_argument("--skip-cic", action="store_true", help="use NSL-KDD and UNSW-NB15 only")
    ap.add_argument("--cic-file", help="path to cicids2017_cleaned.csv (a local copy is recommended)")
    args = ap.parse_args()
    QUICK = args.quick

    papers = find_papers_dir(args.papers_dir)
    out_dir = os.path.join(papers, "Paper12", "results_v2.0_quicktest" if QUICK else "results_v2.0")
    os.makedirs(out_dir, exist_ok=True)
    setup_logging(out_dir)

    if args.aggregate_only:
        aggregate(out_dir)
        return

    missing = []
    versions = {}
    for mod in ("shap", "xgboost", "lightgbm", "sklearn"):
        try:
            versions[mod] = __import__(mod).__version__
        except ImportError:
            missing.append(mod)
    if missing:
        sys.exit("Missing packages: %s. Run:  pip install shap xgboost lightgbm" % ", ".join(missing))

    seeds = args.seeds or (SEEDS[:2] if QUICK else SEEDS)
    awake = keep_awake(True)
    log.info("=" * 70)
    log.info("Paper 12 v2.0 run started | quick=%s | seeds=%s | versions %s | sleep blocked: %s",
             QUICK, seeds, versions, awake)
    log.info("Results: %s", out_dir)
    log.info("Loading data")
    datasets = load_datasets(papers, args.cic_file, args.skip_cic)
    t_all = time.time()
    try:
        for seed in seeds:
            seed_dir = os.path.join(out_dir, "seed_%d" % seed)
            if os.path.exists(os.path.join(seed_dir, "DONE.json")):
                log.info("[seed %d] already finished - skipping", seed)
                continue
            t0 = time.time()
            log.info("[seed %d] starting", seed)
            try:
                run_seed(seed, datasets, seed_dir)
                with open(os.path.join(seed_dir, "DONE.json"), "w") as fh:
                    json.dump({"seed": seed, "minutes": round((time.time() - t0) / 60, 1),
                               "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "quick": QUICK}, fh)
                log.info("[seed %d] finished in %.1f min", seed, (time.time() - t0) / 60)
            except Exception:
                log.error("[seed %d] FAILED - moving on to the next seed\n%s", seed, traceback.format_exc())
                continue
            try:
                aggregate(out_dir)
            except Exception:
                log.error("Summary update failed (seed results are saved)\n%s", traceback.format_exc())
    finally:
        keep_awake(False)
    log.info("All done in %.1f min. Summary: %s", (time.time() - t_all) / 60, os.path.join(out_dir, "summary"))


if __name__ == "__main__":
    main()
