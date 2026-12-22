"""P12 revision 3: audit of the boundary between the training and the evaluation partitions, and checksums.
For every dataset the partitions are rebuilt with the functions of P12_run_v2.0.py (same fixed split seed) and
  * overlap.csv   : rows of the official test file (or of the later capture days) whose feature vector occurs verbatim in
                    the training partition, with and without the label; the same for the held-out partition and sample T
  * checksums.csv : SHA-256 of every partition and of the source files
A feature vector is compared as the detectors see it: encoded, constant features removed, 32-bit floats. For NSL-KDD and
UNSW-NB15 the counts were checked against a comparison of the unencoded rows of the files and are the same.
Checksum of a partition: SHA-256 of the feature matrix (little-endian float32, row by row, negative zero written as zero)
followed by the label vector (little-endian int64). Rows and features are in the order in which prepare() returns them.
Usage: python3 p12_rev_audit.py <P12_run_v2.0.py> <papers dir with Paper6/ and Paper7/> <out dir> <dataset> [<dataset> ...]
       datasets: NSL-KDD UNSW-NB15 CICIDS2017 CICIDS2017-days
"""
import sys, os, glob, hashlib, importlib.util, logging
import numpy as np, pandas as pd

run_py, papers, out, dsets = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
spec = importlib.util.spec_from_file_location("p12run", run_py)
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
P.log = logging.getLogger("p12audit"); logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
os.makedirs(out, exist_ok=True)
p6, p7 = os.path.join(papers, "Paper6"), os.path.join(papers, "Paper7")


def read_days(patterns):
    """Daily CICIDS2017 files, cleaned as in p12_rev_rerun.py."""
    parts, files = [], []
    for pat in patterns:
        for fp in sorted(glob.glob(os.path.join(p7, "MachineLearningCVE", pat))):
            cols = pd.read_csv(fp, nrows=0).columns
            d = pd.read_csv(fp, dtype={c: "float32" for c in cols if c.strip() != "Label"}, low_memory=False,
                            encoding_errors="replace")
            d.columns = d.columns.str.strip()
            d["y"] = (d["Label"].astype(str).str.strip() != "BENIGN").astype(int)
            parts.append(d.drop(columns=["Label"]).replace([np.inf, -np.inf], np.nan).dropna()); files.append(fp)
    return pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True), files


def load(name):
    """Partitions of one dataset and the list of its source files."""
    if name == "NSL-KDD":
        f = [os.path.join(p6, x) for x in ("KDDTrain+.txt", "KDDTest+.txt")]
        return P.prepare(name, P.read_nsl(f[0]), P.read_nsl(f[1]), P.NSL_CAT), f
    if name == "UNSW-NB15":
        f = [os.path.join(p6, x) for x in ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv")]
        return P.prepare(name, P.read_unsw(f[0]), P.read_unsw(f[1]), P.UNSW_CAT), f
    if name == "CICIDS2017":
        f = [os.path.join(p7, "cicids2017_cleaned.csv")]
        cic = P.read_cic(f[0]).drop_duplicates().reset_index(drop=True)
        cic = cic.iloc[P.strat_sample(cic["y"].values, P.CIC_ROWS, P.SPLIT_SEED)].reset_index(drop=True)
        return P.prepare(name, cic, None, []), f
    if name == "CICIDS2017-days":
        early, f1 = read_days(["Monday-*.csv", "Tuesday-*.csv", "Wednesday-*.csv"])
        early = early.iloc[P.strat_sample(early["y"].values, P.CIC_ROWS, P.SPLIT_SEED)].reset_index(drop=True)
        late, f2 = read_days(["Thursday-*.csv", "Friday-*.csv"])
        return P.prepare(name, early, late, []), f1 + f2
    sys.exit("unknown dataset " + name)


def keys(X, y=None):
    """One 64-bit key per row; equal rows give equal keys (adding 0.0 turns -0.0 into 0.0)."""
    A = np.ascontiguousarray(X.astype("<f4") + np.float32(0))
    if y is not None:
        A = np.c_[A, y.astype("<f4")]
    return pd.util.hash_pandas_object(pd.DataFrame(A), index=False).values


def sha_partition(X, y):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X.astype("<f4") + np.float32(0)).tobytes()); h.update(y.astype("<i8").tobytes())
    return h.hexdigest()


def sha_file(fp):
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    for name in dsets:
        ds, files = load(name)
        ktr, kho = keys(ds["Xtr"]), keys(ds["Xho"])
        ktrl, khol = keys(ds["Xtr"], ds["ytr"]), keys(ds["Xho"], ds["yho"])
        ov, ck = [], []
        def count(part, X, y):
            k, kl = keys(X), keys(X, y); hit = np.isin(k, ktr); hitl = np.isin(kl, ktrl)
            ov.append(dict(dataset=name, partition=part, rows=len(k), in_training_features=int(hit.sum()),
                           pct_features=round(100 * hit.mean(), 3), in_training_features_and_label=int(hitl.sum()),
                           pct_features_and_label=round(100 * hitl.mean(), 3), of_which_normal=int((hit & (y == 0)).sum()),
                           of_which_attack=int((hit & (y == 1)).sum()),
                           in_held_out_features=0 if part == "held-out" else int(np.isin(k, kho).sum())))
        count("held-out", ds["Xho"], ds["yho"])
        parts = [("training", ds["Xtr"], ds["ytr"]), ("held-out", ds["Xho"], ds["yho"])]
        if ds["Xte"] is not None:
            count("test", ds["Xte"], ds["yte"])
            it = P.strat_sample(ds["yte"], P.EVAL_N, P.SPLIT_SEED)
            count("sample T", ds["Xte"][it], ds["yte"][it])
            parts.append(("test", ds["Xte"], ds["yte"]))
        for part, X, y in parts:
            ck.append(dict(dataset=name, item=part + " partition", rows=len(y), features=X.shape[1],
                           attack_share=round(float(y.mean()), 6), sha256=sha_partition(X, y)))
        for fp in files:
            ck.append(dict(dataset=name, item="source file " + os.path.basename(fp), rows="", features="", attack_share="",
                           sha256=sha_file(fp)))
        O, C = pd.DataFrame(ov), pd.DataFrame(ck)
        O.to_csv(os.path.join(out, "overlap_%s.csv" % name), index=False)
        C.to_csv(os.path.join(out, "checksums_%s.csv" % name), index=False)
        pd.Series(ds["features"]).to_csv(os.path.join(out, "features_%s.csv" % name), index=False, header=["feature"])
        print(O.to_string(index=False)); print(C.to_string(index=False)); print("DONE", name)
