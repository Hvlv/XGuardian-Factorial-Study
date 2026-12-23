"""Regenerates manuscript Figures 2 and 3 (files fig1_*/fig2_* in this folder)
from the Study 1 result tables in ../results/study1/.

Inputs (all in this repository): results/study1/per_run_all.csv,
boot_cfg_f1.csv, pareto.csv. No data or model access is needed.
Usage:  python figures/make_figures.py   (run from the repository root)

Note: file names fig1_*/fig2_* are the working names of the manuscript's
Fig. 3 (F1 versus latency) and Fig. 2 (F1 by configuration), respectively.
The pareto-front polyline below is the observed mean-level envelope read from
pareto.csv (TCN 48 Reduced -> TCN 48 Full); it is hard-coded for plotting only.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, "..", "results", "study1") + os.sep
run = pd.read_csv(O + "per_run_all.csv")
boot = pd.read_csv(O + "boot_cfg_f1.csv").set_index("cfg")
par = pd.read_csv(O + "pareto.csv").set_index("cfg")
g = run.groupby("cfg").agg(f1=("f1", "mean"), lat=("le_med", "mean"), lat_sd=("le_med", "std"))
d = g.join(boot[["lo", "hi"]]).join(par[["nondominated"]])
name = lambda c: c.replace(" full", " Full").replace(" reduced", " Reduced")
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#6B6B6B"
col = lambda c: ORANGE if c.startswith("TCN") else BLUE


def style(base, mid, small):
    plt.rcParams.update({
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "xtick.labelsize": small, "ytick.labelsize": small, "legend.fontsize": mid,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "normal",
        "axes.titlelocation": "left", "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


# ---- latency / F1 trade-off (manuscript Fig. 3; working name fig1) ----
style(9, 8, 7)
fig, ax = plt.subplots(figsize=(7.2, 3.7))
ax.plot([5.12, 5.72, 5.72, 8.45], [0.4373, 0.4373, 0.4782, 0.4782], color="#222222", lw=1.2, ls="--", zorder=1)
for c, r in d.iterrows():
    mk = "o" if " 96 " in c else "s"
    filled = " full" in c
    ax.errorbar(r.lat, r.f1, yerr=[[r.f1 - r.lo], [r.hi - r.f1]], xerr=r.lat_sd, fmt="none",
                ecolor=col(c), elinewidth=0.9, alpha=0.55, capsize=0, zorder=2)
    ax.scatter(r.lat, r.f1, s=46 if r.nondominated else 34, marker=mk,
               facecolor=col(c) if filled else "white", edgecolor=col(c),
               linewidth=1.0 if filled else 1.6, zorder=3)
near = {"TCN 48 full": (6, 6, "left"), "TCN 48 reduced": (6, 8, "left"),
        "GRU 48 reduced": (6, -12, "left"), "GRU 48 full": (6, -10, "left")}
for c, (dx, dy, ha) in near.items():
    r = d.loc[c]
    ax.annotate(name(c), (r.lat, r.f1), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7)
lead = {"TCN 96 full": 0.545, "TCN 96 reduced": 0.515, "GRU 96 full": 0.395, "GRU 96 reduced": 0.36}
for c, ty in lead.items():
    r = d.loc[c]
    ax.annotate(name(c), (r.lat, r.f1), xytext=(7.75, ty), textcoords="data", ha="left", va="center", fontsize=7,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6, shrinkA=0, shrinkB=3))
ax.set_xlim(4.8, 8.5); ax.set_ylim(0.28, 0.60)
ax.set_xlabel("Median CPU latency per elimination (ms)"); ax.set_ylabel("Cheating-class F1")
ax.set_title("Only the 48-tick TCN models are non-dominated, but F1 intervals overlap")
h = [Line2D([], [], marker="o", color=BLUE, ls="", label="GRU"),
     Line2D([], [], marker="o", color=ORANGE, ls="", label="TCN"),
     Line2D([], [], marker="o", color=GREY, ls="", label="96 ticks (circle)"),
     Line2D([], [], marker="s", color=GREY, ls="", label="48 ticks (square)"),
     Line2D([], [], marker="o", color=GREY, mfc=GREY, ls="", label="Full features (filled)"),
     Line2D([], [], marker="o", color=GREY, mfc="white", ls="", label="Reduced (open)"),
     Line2D([], [], color="#222222", ls="--", label="Pareto front")]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=7, fontsize=7,
          handletextpad=0.3, columnspacing=1.0)
fig.savefig(os.path.join(HERE, "fig1_f1_vs_latency_pareto.png"))
fig.savefig(os.path.join(HERE, "fig1_f1_vs_latency_pareto.pdf"))
plt.close(fig)

# ---- F1 by configuration (manuscript Fig. 2; working name fig2) ----
style(10, 9, 8)
fig, ax = plt.subplots(figsize=(3.4, 3.6))
order = ["GRU 96 full", "GRU 96 reduced", "GRU 48 full", "GRU 48 reduced",
         "TCN 96 full", "TCN 96 reduced", "TCN 48 full", "TCN 48 reduced"][::-1]
for i, c in enumerate(order):
    r = d.loc[c]
    s = run[run.cfg == c].f1.values
    ax.plot([r.lo, r.hi], [i, i], color=col(c), lw=2.0, alpha=0.45, solid_capstyle="butt", zorder=1)
    ax.scatter(s, [i] * len(s), s=9, color=GREY, zorder=2, alpha=0.8, linewidth=0)
    ax.scatter(r.f1, i, s=40, color=col(c), zorder=3, marker="o" if " full" in c else "D",
               edgecolor="white", linewidth=0.6)
ax.set_yticks(range(len(order))); ax.set_yticklabels([name(c) for c in order])
ax.set_xlim(0.25, 0.60); ax.set_xlabel("Cheating-class F1 (test set)")
ax.set_title("F1 intervals overlap across configs")
h = [Line2D([], [], marker="o", color="#444444", ls="", ms=5, label="Seed mean"),
     Line2D([], [], marker="o", color=GREY, ls="", ms=3, label="Single seed"),
     Line2D([], [], color="#444444", lw=2, alpha=0.45, label="Bootstrap 95% interval")]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.35, -0.2), ncol=1, fontsize=8)
ax.margins(y=0.04)
fig.savefig(os.path.join(HERE, "fig2_f1_by_config_ci.png"))
fig.savefig(os.path.join(HERE, "fig2_f1_by_config_ci.pdf"))
plt.close(fig)
