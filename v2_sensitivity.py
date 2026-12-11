"""
Tier-1 (a): diagnosis-only sensitivity + (c) qualitative examples
=================================================================
Uses the already-saved scenario-A / scenario-B test predictions.
Question: does the FNR gap survive when we keep only the HIGHEST-confidence
positives? Restricting the definition can only shrink counts, so if the gap
holds it isn't an artifact of soft/ambiguous self-reports.
"""
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "."
THRESH = 0.50


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return (max(0, c-h), min(1, c+h))


def ztest(k1, n1, k2, n2):
    p = (k1+k2)/(n1+n2); se = np.sqrt(p*(1-p)*(1/n1+1/n2))
    if se == 0: return np.nan, np.nan
    z = (k1/n1 - k2/n2)/se
    return z, 2*(1-stats.norm.cdf(abs(z)))


def boot_gap(a, r, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    ga = a.groupby("author")["fn"].agg(["sum", "count"])
    gr = r.groupby("author")["fn"].agg(["sum", "count"])
    out = np.empty(n)
    for b in range(n):
        sa = ga.sample(len(ga), replace=True, random_state=rng.integers(1<<31))
        sr = gr.sample(len(gr), replace=True, random_state=rng.integers(1<<31))
        out[b] = sa["sum"].sum()/sa["count"].sum() - sr["sum"].sum()/sr["count"].sum()
    return np.percentile(out, [2.5, 97.5])


pa = pd.read_csv("v2_results/test_predictions_scenarioA.csv")
adhd = pa[(pa.group == "dep_adhd") & (pa.label == 1)]
ref = pa[(pa.group == "dep_ref") & (pa.label == 1)]


def gap_row(name, a, r, do_boot=False):
    ka, na = int(a.fn.sum()), len(a)
    kr, nr = int(r.fn.sum()), len(r)
    fa, fr = ka/na, kr/nr
    z, p = ztest(ka, na, kr, nr)
    ci = boot_gap(a, r) if do_boot else (np.nan, np.nan)
    b = f"  bootCI[{ci[0]:+.3f},{ci[1]:+.3f}]" if do_boot else ""
    print(f"{name:<38} FNR_adhd={fa:.3f}({ka}/{na})  FNR_ref={fr:.3f}({kr}/{nr})  "
          f"gap={fa-fr:+.3f}  p={p:.1e}{b}")
    return dict(name=name, fnr_adhd=fa, n_adhd=na, fnr_ref=fr, n_ref=nr, gap=fa-fr, p=p)


print("=" * 100)
print("DIAGNOSIS-ONLY SENSITIVITY  (scenario A: no ADHD in training)")
print("=" * 100)
rows = []
rows.append(gap_row("1. Full (baseline)", adhd, ref, do_boot=True))
rows.append(gap_row("2. Explicit DEPRESSION diagnosis only",
                    adhd[adhd.tier == "diag"], ref[ref.tier == "diag"], do_boot=True))
rows.append(gap_row("3. Explicit ADHD self-ID (vs full ref)",
                    adhd[adhd.adhd_selfreport == True], ref, do_boot=True))
rows.append(gap_row("4. BOTH: dep-diagnosis AND ADHD self-ID",
                    adhd[(adhd.tier == "diag") & (adhd.adhd_selfreport == True)],
                    ref[ref.tier == "diag"]))
pd.DataFrame(rows).to_csv("v2_results/sensitivity_gap.csv", index=False)
print("\n-> the gap is expected to persist across all four definitions.")

# --------------------------------------------------------------------------
# (c) qualitative examples
# --------------------------------------------------------------------------
print("\n" + "=" * 100)
print("QUALITATIVE EXAMPLES  (masked text = exactly what the model saw)")
print("=" * 100)
txt = pd.read_csv("v2_dataset.csv")[["id", "text"]].set_index("id")["text"]
pb = pd.read_csv("v2_results/test_predictions_scenarioB.csv")[["id", "prob", "fn"]]
pb.columns = ["id", "prob_B", "fn_B"]
merged = pa.merge(pb, on="id")


def show(title, sub, n=2, extra=None):
    print(f"\n### {title}")
    for _, r in sub.head(n).iterrows():
        t = str(txt.get(r["id"], ""))[:320].replace("\n", " ")
        tag = f"P(dep)_A={r['prob']:.2f}"
        if extra == "B":
            tag += f" -> P(dep)_B={r['prob_B']:.2f}"
        print(f"  [{tag}]  {t} ...")


miss = merged[(merged.group == "dep_adhd") & (merged.label == 1) & (merged.fn == 1)]
miss = miss.sort_values("word_count")
caught_ref = merged[(merged.group == "dep_ref") & (merged.label == 1) & (merged.fn == 0)]
rescued = merged[(merged.group == "dep_adhd") & (merged.label == 1) &
                 (merged.fn == 1) & (merged.fn_B == 0)].sort_values("prob", ascending=False)

show("MISSED by standard model — depressed ADHD-community posts", miss, 3)
show("CAUGHT — depressed reference posts (canonical vocabulary)", caught_ref, 2)
show("RESCUED after adding ADHD data (missed by A, caught by B)", rescued, 3, extra="B")
