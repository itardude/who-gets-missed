"""Figure 6 — methods that bend the fairness frontier inward."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, RED, GREEN, INK, MUTED = "#2a78d6", "#e34948", "#0ca30c", "#0b0b0b", "#52514e"
fr = pd.read_csv("v2_results/ratio_sweep.csv")
bd = pd.read_csv("v2_results/bend_frontier.csv")

fig, ax = plt.subplots(figsize=(7.6, 5.4))
fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
ax.grid(alpha=.25, lw=.6, color=MUTED); ax.set_axisbelow(True)
for s in ("top","right"): ax.spines[s].set_visible(False)
for s in ("left","bottom"): ax.spines[s].set_color(MUTED)

ax.plot(fr.opp_gap, fr.pe_gap, "-o", color=MUTED, lw=2, ms=6,
        mfc="#ffffff", mec=MUTED, label="data-mixing frontier (ratio sweep)")
ax.fill_between(fr.opp_gap, fr.pe_gap, 0.60, color=MUTED, alpha=.06)

mk = {"D2":"s", "D3":"^", "D4":"D"}
for _, r in bd.iterrows():
    tag = r.method.split()[0]
    if tag in ("A","B","C"):
        ax.scatter(r.miss_gap, r.fa_gap, marker="o", s=70, color=BLUE, zorder=5)
        ax.annotate(r.method.split()[0], (r.miss_gap, r.fa_gap),
                    textcoords="offset points", xytext=(7,5), fontsize=9, color=BLUE)
    else:
        ax.scatter(r.miss_gap, r.fa_gap, marker=mk[tag], s=95, color=RED,
                   edgecolor="#fcfcfb", linewidth=1.2, zorder=6)
        lab = r.method.replace("D2  ","").replace("D3  ","").replace("D4  ","")
        off = {"ADHD upweighted x10": (-104, 4), "pruned + upweight x10": (10, -2),
               "ADHD upweighted x30": (10, -12)}.get(lab, (9, -4))
        ax.annotate(lab, (r.miss_gap, r.fa_gap), textcoords="offset points",
                    xytext=off, fontsize=8.5, color=RED)

ax.scatter([0],[0], marker="*", s=280, color=GREEN, zorder=7)
ax.annotate("both fair", (0,0), textcoords="offset points", xytext=(11,7),
            fontsize=9, color=GREEN)
ax.set_xlabel("Miss gap  →  worse for depressed ADHD writers", color=INK)
ax.set_ylabel("False-alarm gap  →  worse for healthy ADHD writers", color=INK)
ax.set_title("Upweighting the ADHD sub-problem beats data mixing\n"
             "(points below the gray curve are genuine improvements)",
             color=INK, fontsize=11)
ax.set_xlim(-.04,.20); ax.set_ylim(.15,.58)
ax.legend(fontsize=9, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig("v2_results/fig6_bent_frontier.png", dpi=150)
print("saved v2_results/fig6_bent_frontier.png")
