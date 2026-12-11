"""Figure 5 — the fairness frontier from the ratio sweep."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, RED, INK, MUTED = "#2a78d6", "#e34948", "#0b0b0b", "#52514e"
r = pd.read_csv("v2_results/ratio_sweep.csv")
x = range(len(r))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
fig.patch.set_facecolor("#fcfcfb")
for a in (ax1, ax2):
    a.set_facecolor("#fcfcfb")
    a.grid(alpha=.25, lw=.6, color=MUTED)
    a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    for s in ("left", "bottom"): a.spines[s].set_color(MUTED)

# --- Panel A: the see-saw -------------------------------------------------
ax1.plot(x, r.opp_gap, "-o", color=RED, lw=2, ms=8, label="Miss gap (depressed ADHD missed)")
ax1.plot(x, r.pe_gap, "-s", color=BLUE, lw=2, ms=8, label="False-alarm gap (healthy ADHD flagged)")
ax1.axhline(0, color=INK, lw=1)
ax1.set_xticks(list(x)); ax1.set_xticklabels(r.ratio, rotation=45, ha="right", fontsize=8)
ax1.set_xlabel("healthy : depressed ADHD posts in training", color=INK)
ax1.set_ylabel("Unfairness gap (pp)", color=INK)
ax1.set_title("Adding healthy-ADHD data trades one bias for the other",
              color=INK, fontsize=11)
ax1.legend(fontsize=8, frameon=False)
ax1.annotate("naive fix\n(Scenario B)", (0, r.pe_gap[0]), textcoords="offset points",
             xytext=(14, -6), fontsize=8, color=MUTED)
ax1.annotate("true base rate", (len(r)-1, r.opp_gap.iloc[-1]), textcoords="offset points",
             xytext=(-52, 6), fontsize=8, color=MUTED)

# --- Panel B: the frontier ------------------------------------------------
ax2.plot(r.opp_gap, r.pe_gap, "-o", color=MUTED, lw=2, ms=7, mfc=BLUE, mec="#fcfcfb", mew=1.5)
ax2.scatter([0], [0], marker="*", s=260, color="#0ca30c", zorder=5)
ax2.annotate("both fair\n(unreachable)", (0, 0), textcoords="offset points",
             xytext=(10, 14), fontsize=8.5, color="#0ca30c")
for i, row in r.iterrows():
    if row.ratio in ("1:0.0", "1:1.0", "1:4.0", "1:30.9"):
        ax2.annotate(row.ratio, (row.opp_gap, row.pe_gap), textcoords="offset points",
                     xytext=(8, 4), fontsize=8, color=INK)
ax2.set_xlabel("Miss gap  →  worse for depressed ADHD", color=INK)
ax2.set_ylabel("False-alarm gap  →  worse for healthy ADHD", color=INK)
ax2.set_title("No training mix reaches fairness on both axes", color=INK, fontsize=11)
ax2.set_xlim(-.06, .40); ax2.set_ylim(-.04, .57)

fig.tight_layout()
fig.savefig("v2_results/fig5_fairness_frontier.png", dpi=150)
print("saved v2_results/fig5_fairness_frontier.png")
