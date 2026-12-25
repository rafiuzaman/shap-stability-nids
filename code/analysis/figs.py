"""Figures for P12 v3.0 (JJCIT) from results_v2.0 and the v3 analyses."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
S = os.path.join(ROOT, "results", "main_seeds_42-51", "summary", "")
OUT = os.path.join(ROOT, "results", "tables", "")          # aggregated tables read below
FIG = os.path.join(ROOT, "figures", ""); os.makedirs(FIG, exist_ok=True)
DS = ["NSL-KDD", "UNSW-NB15", "CICIDS2017"]; MOD = ["DT", "RF", "XGB", "LGBM"]
LAB = {"DT": "DT", "RF": "RF", "XGB": "XGBoost", "LGBM": "LightGBM", "Consensus": "Consensus"}
COL = {"DT": "#2a78d6", "RF": "#eb6834", "XGB": "#1baf7a", "LGBM": "#eda100", "Consensus": "#222222"}
MK = {"DT": "o", "RF": "s", "XGB": "^", "LGBM": "D", "Consensus": "*"}
INK2, GRID = "#52514e", "#e4e2dd"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8.5})
def style(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7.5)
    if grid: ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
m = lambda x: float(str(x).split("±")[0])
BS = pd.read_csv(OUT + "bootstrap.csv"); RB = pd.read_csv(S + "random_baseline.csv").set_index("dataset")

# ---------- Figure 1: design
fig, ax = plt.subplots(figsize=(7.2, 3.4)); ax.axis("off"); ax.set_xlim(-1.5, 101.5); ax.set_ylim(0, 52)
def box(x, y, w, h, t, fc="#f3f1ec", fs=6.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=INK2, lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, weight="bold" if bold else None, wrap=True)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
box(0, 38, 23, 11, "Official training file\n(NSL-KDD, UNSW-NB15,\nCICIDS2017 sample)", bold=False)
box(0, 20, 23, 11, "Official test file\n(NSL-KDD, UNSW-NB15)")
box(30, 41, 20, 8, "Training partition P\n(80%, fixed)")
box(30, 28.5, 20, 9, "Held-out partition H\n(20%, fixed)\nsamples A, B")
box(30, 20, 20, 6, "Test sample T")
arr(23, 45, 30, 45); arr(23, 41, 30, 33); arr(23, 25.5, 30, 23)
box(56, 41, 19, 8, "Seed s = 42…51:\n90% subsample of P", fc="#e8f0fb")
box(56, 28, 19, 9, "Train DT, RF,\nXGBoost, LightGBM\n(random state s)", fc="#e8f0fb")
box(56, 15, 19, 9, "Exact TreeSHAP on\nA, B, T  →  mean |φ|\nper feature", fc="#e8f0fb")
arr(50, 45, 56, 45); arr(65.5, 41, 65.5, 37); arr(65.5, 28, 65.5, 24); arr(50, 33, 56, 19.5); arr(50, 23, 56, 18)
box(80, 37, 20, 12, "(a) Retraining:\nseed vs seed\n(45 pairs, sample A)", fc="#fbefe8")
box(80, 22, 20, 12, "(b) Model family:\ndetector vs detector\n(same seed)", fc="#fbefe8")
box(80, 7, 20, 12, "(c) Distribution:\nA–T vs control A–B\n(same model)", fc="#fbefe8")
arr(75, 19.5, 80, 43); arr(75, 19.5, 80, 28); arr(75, 19.5, 80, 13)
box(23, 1, 54, 9, "(d) Seed averaging (m = 1, 2, 3, 5 seeds), top-k boundary gap\nand cross-family consensus ranking", fc="#eef6ef")
arr(65.5, 15, 65.5, 10)
fig.savefig(FIG + "fig1_design.png", dpi=600, bbox_inches="tight"); plt.close(fig)

# ---------- Figure 2: within-detector agreement with bootstrap CI and random baseline
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
for ax, met, lab in ((axes[0], "jaccard@5", "Top-5 Jaccard"), (axes[1], "rbo", "RBO")):
    x = np.arange(len(DS)); w = 0.19
    for i, mo in enumerate(MOD):
        g = BS[(BS.kind == "within") & (BS.metric == met) & (BS.a == mo)].set_index("dataset").loc[DS]
        ax.bar(x + (i - 1.5) * w, g.est, w, color=COL[mo], label=LAB[mo], yerr=[g.est - g.lo, g.hi - g.est],
               error_kw=dict(elinewidth=0.7, capsize=1.5, ecolor="#333"))
    for j, ds in enumerate(DS):
        ax.plot([j - 0.42, j + 0.42], [RB.loc[ds, met]] * 2, ls="--", color="#777", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(DS, fontsize=7); ax.set_ylim(0, 1.05); ax.set_ylabel(lab); style(ax)
h, l = axes[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.legend(h, l, ncol=4, fontsize=7, frameon=False, loc="upper center")
fig.savefig(FIG + "fig2_within.png", dpi=600, bbox_inches="tight"); plt.close(fig)

# ---------- Figure 3: RBO matrices
W = pd.read_csv(S + "table_within_model_stability.csv"); C = pd.read_csv(S + "table_cross_model_agreement.csv")
rn = {"XGBoost": "XGB", "LightGBM": "LGBM"}
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.35))
for ax, ds in zip(axes, DS):
    M = np.zeros((4, 4))
    for i, mo in enumerate(MOD):
        M[i, i] = m(W[(W.dataset == ds) & (W.model.replace(rn) == mo)].rbo.iloc[0])
    for _, r in C[C.dataset == ds].iterrows():
        a, b = [rn.get(s, s) for s in r.pair.split("–")]
        i, j = MOD.index(a), MOD.index(b); M[i, j] = M[j, i] = m(r.rbo)
    im = ax.imshow(M, cmap="Blues", vmin=0.4, vmax=1.0)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, "%.2f" % M[i, j], ha="center", va="center", fontsize=7, color="white" if M[i, j] > 0.8 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(["DT", "RF", "XGB", "LGBM"], fontsize=7)
    ax.set_yticklabels(["DT", "RF", "XGB", "LGBM"] if ds == DS[0] else [], fontsize=7); ax.set_title(ds, fontsize=8.5)
fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02).ax.tick_params(labelsize=7)
fig.savefig(FIG + "fig3_matrix.png", dpi=600, bbox_inches="tight"); plt.close(fig)

# ---------- Figure 4: shift A-B vs A-T, RBO
SP = pd.read_csv(S + "shift_pairs.csv"); SP["model"] = SP.model.replace(rn)
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=True)
for ax, ds in zip(axes, DS[:2]):
    for i, mo in enumerate(MOD):
        for k, (pr, mk) in enumerate((("A-B", "o"), ("A-T", "s"))):
            v = SP[(SP.dataset == ds) & (SP.model == mo) & (SP.pair == pr)].rbo
            ax.errorbar(i + (k - 0.5) * 0.28, v.mean(), yerr=v.std(), fmt=mk, ms=4.5, color=COL[mo],
                        mfc=COL[mo] if k == 0 else "white", capsize=2, lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels([LAB[x] for x in MOD]); ax.set_title(ds, fontsize=8.5); style(ax)
axes[0].set_ylabel("RBO"); axes[0].set_ylim(0.88, 1.008)
from matplotlib.lines import Line2D
axes[1].legend([Line2D([], [], marker="o", ls="", color="#555"), Line2D([], [], marker="s", ls="", color="#555", mfc="white")],
               ["A vs B (two held-out samples)", "A vs T (held-out vs official test)"], fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG + "fig4_shift.png", dpi=600, bbox_inches="tight"); plt.close(fig)

# ---------- Figure 5: seed averaging and consensus (top-5 Jaccard vs m), and boundary z vs single-seed J5
A = pd.concat([pd.read_csv(OUT + "agg_within.csv"), pd.read_csv(OUT + "agg_consensus.csv")])
Bg = pd.read_csv(OUT + "boundary_gap.csv"); Bg = Bg[Bg.k == 5]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
for ax, ds in zip(axes[:3], DS):
    for mo in MOD + ["Consensus"]:
        g = A[(A.dataset == ds) & (A.model == mo)].sort_values("m")
        ax.plot(g.m, g.J5, marker=MK[mo], color=COL[mo], ms=4 if mo != "Consensus" else 7, lw=1.6 if mo == "Consensus" else 0.9,
                label=LAB[mo])
    ax.set_xticks([1, 2, 3, 5]); ax.set_ylim(0.5, 1.03); ax.set_title(ds, fontsize=8.5); ax.set_xlabel("Seeds averaged (m)"); style(ax)
axes[0].set_ylabel("Top-5 Jaccard, disjoint seed sets")
for ax in axes[1:3]: ax.set_yticklabels([])
J = pd.read_csv(S + "table_within_model_stability.csv"); J["model"] = J.model.replace(rn); J["J5"] = J["jaccard@5"].map(m)
Z = Bg[Bg.model != "Consensus"].merge(J[["dataset", "model", "J5"]])
ax = axes[3]
for _, r in Z.iterrows():
    ax.scatter(r.z, r.J5, marker=MK[r.model], color=COL[r.model], s=22, zorder=3)
ax.set_xscale("symlog", linthresh=0.1); ax.set_xticks([0, 0.1, 1, 5]); ax.set_xticklabels(["0", "0.1", "1", "5"])
ax.set_xlabel("Boundary gap z (5th vs 6th)"); ax.set_ylabel("Top-5 Jaccard (m = 1)"); ax.set_ylim(0.5, 1.03); style(ax, "both")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=5, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(); fig.savefig(FIG + "fig5_consensus.png", dpi=600, bbox_inches="tight"); plt.close(fig)
print("ok")
