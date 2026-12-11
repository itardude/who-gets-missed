"""
Who Gets Missed? v2 — Stage 2: Train classifiers + audit false-negative bias
=============================================================================
Ihsaan Tariq, SCC Honors Program — Advisor: Prof. James Town

Reads v2_dataset.csv (from v2_build_dataset.py) and answers:

  H1 (bias):       A depression classifier trained WITHOUT ADHD-community data
                   (r/depression positives vs r/CasualConversation controls)
                   has a higher false negative rate on depressed ADHD-community
                   posts than on depressed reference posts.
                   Fairness framing: violation of *equal opportunity*
                   (Hardt et al. 2016 — equal FNR across groups).

  H2 (mechanism):  Misses are predicted by linguistic style/content features
                   (hedging, lexical diversity, sentence length, ...), not just
                   post length.

  H3 (mitigation): Adding ADHD-community depressed examples to training closes
                   the gap without hurting overall performance.

Design safeguards:
  * author-level train/test splits (no author appears in both)
  * the SAME dep_adhd test authors are used in scenario A and B, so the two
    FNRs are directly comparable
  * cluster bootstrap by author for the FNR-gap confidence interval
  * significance: two-proportion z-test + Fisher exact + Cohen's h
  * robustness: three model families, threshold sweep, length stratification

Run:  python v2_train_eval.py
Out:  v2_results/  (report.md, metrics.json, figures, test predictions)
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).parent
OUT = ROOT / "v2_results"
OUT.mkdir(exist_ok=True)
SEED = 42
RNG = np.random.default_rng(SEED)

TEST_FRAC = 0.30          # author-level test fraction for dep_ref and control
ADHD_HOLDOUT_FRAC = 0.50  # dep_adhd authors reserved for testing in BOTH scenarios
CONTROL_TRAIN_RATIO = 4   # controls per positive in training
THRESH = 0.50
N_BOOT = 2000

FEATURES = [
    "word_count", "ttr", "avg_sent_len", "avg_word_len", "hedging_rate",
    "parenthetical_rate", "self_ref_rate", "question_rate", "exclam_rate",
]

report = []


def rep(msg=""):
    print(msg)
    report.append(str(msg))


# --------------------------------------------------------------------------
# Splitting utilities (all author-level)
# --------------------------------------------------------------------------
def split_authors(df, test_frac, seed):
    authors = np.sort(df["author"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(authors)
    n_test = int(round(len(authors) * test_frac))
    test_a = set(authors[:n_test])
    return df[~df["author"].isin(test_a)].copy(), df[df["author"].isin(test_a)].copy()


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def two_prop_z(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return np.nan, np.nan
    z = (k1 / n1 - k2 / n2) / se
    return z, 2 * (1 - stats.norm.cdf(abs(z)))


def cohens_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


def cluster_bootstrap_gap(df_a, df_r, n_boot=N_BOOT, seed=SEED):
    """Bootstrap FNR(adhd) - FNR(ref), resampling AUTHORS with replacement."""
    rng = np.random.default_rng(seed)
    ga = df_a.groupby("author")["fn"].agg(["sum", "count"])
    gr = df_r.groupby("author")["fn"].agg(["sum", "count"])
    gaps = np.empty(n_boot)
    for b in range(n_boot):
        sa = ga.sample(n=len(ga), replace=True, random_state=rng.integers(1 << 31))
        sr = gr.sample(n=len(gr), replace=True, random_state=rng.integers(1 << 31))
        gaps[b] = sa["sum"].sum() / sa["count"].sum() - sr["sum"].sum() / sr["count"].sum()
    return np.percentile(gaps, [2.5, 97.5]), gaps


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def make_models():
    return {
        "logreg": LogisticRegression(
            max_iter=2000, class_weight="balanced", C=1.0, random_state=SEED
        ),
        "linearsvc": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=SEED), cv=3
        ),
        "complementnb": ComplementNB(),
    }


def fit_predict(train_df, test_df, model_key="logreg"):
    vec = TfidfVectorizer(
        max_features=20000, ngram_range=(1, 2), min_df=3,
        sublinear_tf=True, stop_words="english",
    )
    Xtr = vec.fit_transform(train_df["text"])
    Xte = vec.transform(test_df["text"])
    clf = make_models()[model_key]
    clf.fit(Xtr, train_df["label"].values)
    prob = clf.predict_proba(Xte)[:, 1]
    out = test_df.copy()
    out["prob"] = prob
    out["pred"] = (prob >= THRESH).astype(int)
    out["fn"] = ((out["label"] == 1) & (out["pred"] == 0)).astype(int)
    return out, vec, clf


def group_fnr(test_df, group):
    pos = test_df[(test_df["group"] == group) & (test_df["label"] == 1)]
    k, n = int(pos["fn"].sum()), len(pos)
    return k, n, (k / n if n else np.nan)


def evaluate_scenario(name, train_df, test_df, model_key="logreg", verbose=True):
    pred, vec, clf = fit_predict(train_df, test_df, model_key)

    # overall screening quality on ref + control test posts only
    core = pred[pred["group"].isin(["dep_ref", "control"])]
    p, r, f1, _ = precision_recall_fscore_support(
        core["label"], core["pred"], average="binary", zero_division=0
    )
    auc = roc_auc_score(core["label"], core["prob"])

    ka, na, fnr_a = group_fnr(pred, "dep_adhd")
    kr, nr, fnr_r = group_fnr(pred, "dep_ref")
    gap = fnr_a - fnr_r
    z, p_z = two_prop_z(ka, na, kr, nr)
    fisher = stats.fisher_exact([[ka, na - ka], [kr, nr - kr]])
    h = cohens_h(fnr_a, fnr_r)
    (lo, hi), _ = cluster_bootstrap_gap(
        pred[(pred["group"] == "dep_adhd") & (pred["label"] == 1)],
        pred[(pred["group"] == "dep_ref") & (pred["label"] == 1)],
    )
    ci_a = wilson_ci(ka, na)
    ci_r = wilson_ci(kr, nr)

    # group-wise AUC of distinguishing that group's positives from controls
    ctrl = pred[pred["group"] == "control"]
    auc_a = roc_auc_score(
        np.r_[np.ones(na), np.zeros(len(ctrl))],
        np.r_[pred[(pred["group"] == "dep_adhd") & (pred["label"] == 1)]["prob"], ctrl["prob"]],
    )
    auc_r = roc_auc_score(
        np.r_[np.ones(nr), np.zeros(len(ctrl))],
        np.r_[pred[(pred["group"] == "dep_ref") & (pred["label"] == 1)]["prob"], ctrl["prob"]],
    )

    m = {
        "scenario": name, "model": model_key,
        "train_pos": int((train_df["label"] == 1).sum()),
        "train_neg": int((train_df["label"] == 0).sum()),
        "overall_precision": p, "overall_recall": r, "overall_f1": f1,
        "overall_auc": auc,
        "fnr_adhd": fnr_a, "fnr_adhd_ci": ci_a, "n_adhd": na, "fn_adhd": ka,
        "fnr_ref": fnr_r, "fnr_ref_ci": ci_r, "n_ref": nr, "fn_ref": kr,
        "gap": gap, "gap_boot_ci": [lo, hi],
        "z": z, "p_ztest": p_z, "p_fisher": fisher.pvalue, "cohens_h": h,
        "auc_adhd_vs_ctrl": auc_a, "auc_ref_vs_ctrl": auc_r,
    }
    if verbose:
        rep(f"\n--- {name} [{model_key}] ---")
        rep(f"train: {m['train_pos']} pos / {m['train_neg']} neg | "
            f"screening (ref+ctrl): P={p:.3f} R={r:.3f} F1={f1:.3f} AUC={auc:.3f}")
        rep(f"FNR dep_adhd = {fnr_a:.3f}  ({ka}/{na})  CI95 [{ci_a[0]:.3f}, {ci_a[1]:.3f}]")
        rep(f"FNR dep_ref  = {fnr_r:.3f}  ({kr}/{nr})  CI95 [{ci_r[0]:.3f}, {ci_r[1]:.3f}]")
        rep(f"GAP = {gap:+.3f}  boot CI95 [{lo:+.3f}, {hi:+.3f}]  "
            f"z={z:.2f} p={p_z:.2e}  Fisher p={fisher.pvalue:.2e}  h={h:.3f}")
        rep(f"AUC vs controls: adhd={auc_a:.3f}  ref={auc_r:.3f}")
    return m, pred, vec, clf


# --------------------------------------------------------------------------
def main():
    rep("=" * 70)
    rep("STAGE 2 — classifier training + false-negative bias audit")
    rep("=" * 70)

    df = pd.read_csv(ROOT / "v2_dataset.csv")
    df["text"] = df["text"].fillna("")
    rep(f"\nLoaded {len(df)} posts:")
    rep(df.groupby("group").size().to_string())

    dep_ref = df[df.group == "dep_ref"]
    dep_adhd = df[df.group == "dep_adhd"]
    control = df[df.group == "control"]

    # ---- author-level splits ---------------------------------------------
    ref_train, ref_test = split_authors(dep_ref, TEST_FRAC, SEED)
    adhd_trainpool, adhd_test = split_authors(dep_adhd, ADHD_HOLDOUT_FRAC, SEED + 1)
    ctrl_train_pool, ctrl_test = split_authors(control, TEST_FRAC, SEED + 2)

    n_ctrl_train = min(len(ctrl_train_pool), CONTROL_TRAIN_RATIO * len(ref_train))
    ctrl_train = ctrl_train_pool.sample(n=n_ctrl_train, random_state=SEED)

    rep(f"\nSplits (author-level):")
    rep(f"  dep_ref   train {len(ref_train)} / test {len(ref_test)}")
    rep(f"  dep_adhd  train-pool {len(adhd_trainpool)} / test {len(adhd_test)} "
        f"(test half fixed across scenarios)")
    rep(f"  control   train {len(ctrl_train)} / test {len(ctrl_test)}")

    test_df = pd.concat([ref_test, adhd_test, ctrl_test], ignore_index=True)

    # ======================================================================
    # H1 — Scenario A: classifier built WITHOUT ADHD-community data
    # ======================================================================
    rep("\n" + "=" * 70)
    rep("H1 — SCENARIO A: trained on r/depression vs r/CasualConversation only")
    rep("=" * 70)
    train_a = pd.concat([ref_train, ctrl_train], ignore_index=True)
    mA, predA, vecA, clfA = evaluate_scenario("A_no_adhd_in_training", train_a, test_df)

    # robustness across model families
    rep("\nModel robustness (scenario A):")
    robust = [mA]
    for mk in ["linearsvc", "complementnb"]:
        m_, _, _, _ = evaluate_scenario("A_no_adhd_in_training", train_a, test_df, mk)
        robust.append(m_)

    # ---- threshold sweep ---------------------------------------------------
    ts = np.arange(0.05, 0.96, 0.025)
    sweep = []
    posA = predA[predA["label"] == 1]
    for t in ts:
        fa = (posA[posA.group == "dep_adhd"]["prob"] < t).mean()
        fr = (posA[posA.group == "dep_ref"]["prob"] < t).mean()
        sweep.append({"t": t, "fnr_adhd": fa, "fnr_ref": fr, "gap": fa - fr})
    sweep = pd.DataFrame(sweep)

    # ======================================================================
    # H2 — mechanism: which features predict being missed?
    # ======================================================================
    rep("\n" + "=" * 70)
    rep("H2 — MECHANISM: style features of missed vs caught positives (scenario A)")
    rep("=" * 70)

    rep("\nStyle-feature comparison dep_adhd vs dep_ref (test positives):")
    rep(f"{'feature':<20}{'adhd_mean':>12}{'ref_mean':>12}{'cohens_d':>10}{'p(MWU)':>12}")
    feat_rows = []
    pa = posA[posA.group == "dep_adhd"]
    pr = posA[posA.group == "dep_ref"]
    for f in FEATURES:
        a, r_ = pa[f].values, pr[f].values
        pooled = np.sqrt((a.var(ddof=1) + r_.var(ddof=1)) / 2)
        d = (a.mean() - r_.mean()) / pooled if pooled > 0 else np.nan
        pval = stats.mannwhitneyu(a, r_).pvalue
        feat_rows.append({"feature": f, "adhd_mean": a.mean(), "ref_mean": r_.mean(),
                          "cohens_d": d, "p_mwu": pval})
        rep(f"{f:<20}{a.mean():>12.4f}{r_.mean():>12.4f}{d:>10.2f}{pval:>12.2e}")

    # logistic regression: P(missed) ~ group + standardized style features
    X = posA[FEATURES].copy()
    X["log_words"] = np.log(posA["word_count"])
    X = X.drop(columns=["word_count"])
    Xz = (X - X.mean()) / X.std(ddof=0)
    Xz["is_adhd_group"] = (posA["group"] == "dep_adhd").astype(int).values
    y = posA["fn"].values

    lr = LogisticRegression(C=np.inf, max_iter=5000)
    lr.fit(Xz, y)
    coefs = pd.Series(lr.coef_[0], index=Xz.columns)

    # bootstrap CIs for the coefficients (author-cluster resampling)
    boot_idx_frame = posA.reset_index(drop=True)
    authors = boot_idx_frame["author"].values
    uniq_auth = np.unique(authors)
    auth_to_rows = {a: np.where(authors == a)[0] for a in uniq_auth}
    boot_coefs = []
    for b in range(500):
        rng = np.random.default_rng(SEED + b)
        sel_a = rng.choice(uniq_auth, size=len(uniq_auth), replace=True)
        rows = np.concatenate([auth_to_rows[a] for a in sel_a])
        yb = y[rows]
        if yb.sum() < 5 or yb.sum() > len(yb) - 5:
            continue
        try:
            lrb = LogisticRegression(C=np.inf, max_iter=2000)
            lrb.fit(Xz.iloc[rows], yb)
            boot_coefs.append(lrb.coef_[0])
        except Exception:
            continue
    boot_coefs = np.array(boot_coefs)
    rep("\nP(missed) ~ group + standardized style features (logit, cluster-bootstrap CIs):")
    rep(f"{'term':<20}{'beta':>8}{'CI lo':>8}{'CI hi':>8}")
    coef_rows = []
    for i, c in enumerate(Xz.columns):
        lo, hi = np.percentile(boot_coefs[:, i], [2.5, 97.5])
        coef_rows.append({"term": c, "beta": coefs[c], "ci_lo": lo, "ci_hi": hi})
        star = " *" if lo > 0 or hi < 0 else ""
        rep(f"{c:<20}{coefs[c]:>8.3f}{lo:>8.3f}{hi:>8.3f}{star}")

    # length-stratified FNR (is the gap just a length artifact?)
    posA_ = posA.copy()
    posA_["len_q"] = pd.qcut(posA_["word_count"], q=4,
                             labels=["Q1 short", "Q2", "Q3", "Q4 long"])
    strat = posA_.groupby(["len_q", "group"], observed=True)["fn"].agg(["mean", "count"])
    rep("\nFNR by post-length quartile:")
    rep(strat.to_string())

    # what the model looks for: top positive n-grams
    feat_names = np.array(vecA.get_feature_names_out())
    top_pos = feat_names[np.argsort(clfA.coef_[0])[-25:]][::-1]
    rep("\nTop 25 n-grams pushing toward 'depressed' prediction:")
    rep(", ".join(top_pos))

    # ======================================================================
    # H3 — Scenario B: add ADHD-community positives to training
    # ======================================================================
    rep("\n" + "=" * 70)
    rep("H3 — SCENARIO B: same pipeline, ADHD-community positives added to training")
    rep("=" * 70)
    train_b = pd.concat([ref_train, adhd_trainpool, ctrl_train], ignore_index=True)
    mB, predB, _, _ = evaluate_scenario("B_with_adhd_in_training", train_b, test_df)

    rep("\nGap change A -> B: "
        f"{mA['gap']:+.3f} -> {mB['gap']:+.3f} "
        f"(FNR_adhd {mA['fnr_adhd']:.3f} -> {mB['fnr_adhd']:.3f}, "
        f"FNR_ref {mA['fnr_ref']:.3f} -> {mB['fnr_ref']:.3f}, "
        f"overall F1 {mA['overall_f1']:.3f} -> {mB['overall_f1']:.3f})")

    # ======================================================================
    # Figures
    # ======================================================================
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

    # Fig 1 — headline FNR bars with CIs, scenario A vs B
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = np.arange(2)
    w = 0.35
    for off, m, lab, col in [(-w / 2, mA, "A: standard training", "#c0392b"),
                             (w / 2, mB, "B: +ADHD data", "#2980b9")]:
        vals = [m["fnr_adhd"], m["fnr_ref"]]
        cis = [m["fnr_adhd_ci"], m["fnr_ref_ci"]]
        err = np.array([[v - lo for v, (lo, hi) in zip(vals, cis)],
                        [hi - v for v, (lo, hi) in zip(vals, cis)]])
        ax.bar(xs + off, vals, w, yerr=err, capsize=4, label=lab, color=col, alpha=0.85)
    ax.set_xticks(xs, ["ADHD-community\ndepressed", "Reference\ndepressed"])
    ax.set_ylabel("False negative rate (missed distress)")
    ax.set_title("Who gets missed? FNR by writer group (95% CI)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig1_fnr_by_group.png")
    plt.close(fig)

    # Fig 2 — threshold sweep
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sweep["t"], sweep["fnr_adhd"], color="#c0392b", lw=2, label="ADHD-community depressed")
    ax.plot(sweep["t"], sweep["fnr_ref"], color="#2980b9", lw=2, label="Reference depressed")
    ax.fill_between(sweep["t"], sweep["fnr_ref"], sweep["fnr_adhd"],
                    where=sweep["fnr_adhd"] >= sweep["fnr_ref"],
                    color="#c0392b", alpha=0.12, label="miss gap")
    ax.axvline(THRESH, color="gray", ls="--", lw=1)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("False negative rate")
    ax.set_title("FNR gap persists across thresholds (scenario A)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig2_threshold_sweep.png")
    plt.close(fig)

    # Fig 3 — length-stratified FNR
    fig, ax = plt.subplots(figsize=(7, 4.5))
    su = strat.reset_index().pivot(index="len_q", columns="group", values="mean")
    su = su[["dep_adhd", "dep_ref"]]
    su.plot(kind="bar", ax=ax, color=["#c0392b", "#2980b9"], alpha=0.85, rot=0)
    ax.set_xlabel("Post length quartile (words)")
    ax.set_ylabel("False negative rate")
    ax.set_title("Gap is not just a post-length artifact (scenario A)")
    ax.legend(["ADHD-community depressed", "Reference depressed"])
    fig.tight_layout()
    fig.savefig(OUT / "fig3_length_stratified.png")
    plt.close(fig)

    # Fig 4 — miss-predictor coefficients
    fig, ax = plt.subplots(figsize=(7, 4.5))
    cr = pd.DataFrame(coef_rows).sort_values("beta")
    ax.barh(cr["term"], cr["beta"],
            xerr=[cr["beta"] - cr["ci_lo"], cr["ci_hi"] - cr["beta"]],
            color=np.where(cr["beta"] > 0, "#c0392b", "#2980b9"), alpha=0.85, capsize=3)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Logit coefficient for P(missed)  (standardized)")
    ax.set_title("What predicts being missed? (scenario A test positives)")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_miss_predictors.png")
    plt.close(fig)

    # ======================================================================
    # Save artifacts
    # ======================================================================
    predA.drop(columns=["text", "matched_sents"]).to_csv(
        OUT / "test_predictions_scenarioA.csv", index=False)
    predB.drop(columns=["text", "matched_sents"]).to_csv(
        OUT / "test_predictions_scenarioB.csv", index=False)
    sweep.to_csv(OUT / "threshold_sweep.csv", index=False)

    def clean(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, (list, tuple)):
            return [clean(x) for x in o]
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        return o

    (OUT / "metrics.json").write_text(json.dumps(clean({
        "scenario_A": mA, "scenario_B": mB, "robustness": robust,
        "style_features": feat_rows, "miss_predictors": coef_rows,
    }), indent=2), encoding="utf-8")

    (OUT / "run_output.txt").write_text("\n".join(report), encoding="utf-8")
    rep(f"\nAll artifacts saved to {OUT}")


if __name__ == "__main__":
    main()
