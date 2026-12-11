"""
Tier-1 (b): hard negatives + equalized-odds + disentanglement
=============================================================
The main study measured only the MISS side (FNR) — equal opportunity.
This adds NON-depressed r/ADHD posts as hard negatives so we can also measure
the FALSE-ALARM side (FPR) — predictive equality — i.e. the full equalized-odds
picture, and test the entanglement concern from the mechanism analysis:

  A  standard         pos = ref            ; neg = casual
  B  mitigation       pos = ref + adhd_dep ; neg = casual
  C  disentangled     pos = ref + adhd_dep ; neg = casual + adhd_nondep

Test set (fixed): ref(+), adhd_dep(+), casual(-), adhd_nondep(-).

Equal opportunity  = equal FNR on adhd_dep vs ref
Predictive equality= equal FPR on adhd_nondep vs casual
Concern: does B raise the FPR on non-depressed ADHD people (collateral
over-flagging)? Does C fix that while keeping the FNR gap closed?
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

import v2_build_dataset as B   # reuse stream_posts / mask_terms / extract_features / FILES

SEED, THRESH = 42, 0.50


def split_authors(df, frac, seed):
    a = np.sort(df["author"].unique())
    r = np.random.default_rng(seed); r.shuffle(a)
    test = set(a[:int(round(len(a)*frac))])
    return df[~df["author"].isin(test)].copy(), df[df["author"].isin(test)].copy()


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k/n; d = 1+z*z/n
    c = (p+z*z/(2*n))/d; h = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (max(0, c-h), min(1, c+h))


def ztest(k1, n1, k2, n2):
    p = (k1+k2)/(n1+n2); se = np.sqrt(p*(1-p)*(1/n1+1/n2))
    if se == 0: return np.nan, 1.0
    z = (k1/n1-k2/n2)/se
    return z, 2*(1-stats.norm.cdf(abs(z)))


# ---- existing groups (already masked+featurized) -------------------------
df = pd.read_csv("v2_dataset.csv"); df["text"] = df["text"].fillna("")
dep_ref = df[df.group == "dep_ref"]; dep_adhd = df[df.group == "dep_adhd"]
control = df[df.group == "control"]
adhd_authors = set(dep_adhd["author"])

# ---- build NON-depressed r/ADHD hard negatives ---------------------------
print("Building non-depressed r/ADHD hard negatives ...")
rows, seen_auth = [], set()
for post in B.stream_posts(B.FILES["adhd"]):
    low = post["text"].lower()
    if "depres" in low or "diagnos" in low:      # clean negatives: no depression content
        continue
    if post["author"] in adhd_authors:           # keep disjoint from the positive ADHD group
        continue
    masked = B.mask_terms(post["text"])
    feats = B.extract_features(masked)
    if feats is None:
        continue
    rows.append({"id": post["id"], "author": post["author"], "text": masked, **feats})
adhd_nd = pd.DataFrame(rows)
adhd_nd = (adhd_nd.sample(frac=1, random_state=SEED)
           .groupby("author", sort=False).head(1).reset_index(drop=True))
print(f"  non-depressed r/ADHD posts: {len(adhd_nd)}")

# ---- author-level splits (match main pipeline seeds for shared groups) ----
ref_tr, ref_te = split_authors(dep_ref, 0.30, SEED)
adhd_tr, adhd_te = split_authors(dep_adhd, 0.50, SEED+1)
ctrl_trp, ctrl_te = split_authors(control, 0.30, SEED+2)
ctrl_tr = ctrl_trp.sample(n=min(len(ctrl_trp), 4*len(ref_tr)), random_state=SEED)
nd_trp, nd_te = split_authors(adhd_nd, 0.30, SEED+3)
nd_tr = nd_trp.sample(n=min(len(nd_trp), len(adhd_tr)), random_state=SEED)  # balance ADHD +/-
if len(nd_te) > 2500:
    nd_te = nd_te.sample(2500, random_state=SEED)

test = pd.concat([
    ref_te.assign(g="ref", y=1), adhd_te.assign(g="adhd_dep", y=1),
    ctrl_te.assign(g="casual", y=0), nd_te.assign(g="adhd_nondep", y=0),
], ignore_index=True)
print(f"  test: ref+{len(ref_te)}  adhd_dep+{len(adhd_te)}  "
      f"casual-{len(ctrl_te)}  adhd_nondep-{len(nd_te)}\n")

vec_kw = dict(max_features=20000, ngram_range=(1, 2), min_df=3,
              sublinear_tf=True, stop_words="english")


def run(name, pos_parts, neg_parts):
    tr = pd.concat(pos_parts + neg_parts, ignore_index=True)
    y = np.r_[np.ones(sum(len(p) for p in pos_parts)),
              np.zeros(sum(len(p) for p in neg_parts))]
    vec = TfidfVectorizer(**vec_kw)
    Xtr = vec.fit_transform(tr["text"]); Xte = vec.transform(test["text"])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0,
                             random_state=SEED).fit(Xtr, y)
    prob = clf.predict_proba(Xte)[:, 1]; pred = (prob >= THRESH).astype(int)
    t = test.assign(prob=prob, pred=pred)

    def rate(g, positive):  # FNR if positive group else FPR
        s = t[t.g == g]
        if positive:
            k = int((s.pred == 0).sum())
        else:
            k = int((s.pred == 1).sum())
        return k, len(s), k/len(s), wilson(k, len(s))

    fa = rate("adhd_dep", True); fr = rate("ref", True)
    pa = rate("adhd_nondep", False); pc = rate("casual", False)
    # screening quality on the standard population (ref + casual)
    core = t[t.g.isin(["ref", "casual"])]
    P, R, F1, _ = precision_recall_fscore_support(
        core.y, core.pred, average="binary", zero_division=0)
    _, opp_p = ztest(fa[0], fa[1], fr[0], fr[1])
    _, pe_p = ztest(pa[0], pa[1], pc[0], pc[1])
    print(f"=== {name} ===")
    print(f"  FNR  adhd_dep={fa[2]:.3f}  ref={fr[2]:.3f}  "
          f"OPPORTUNITY gap={fa[2]-fr[2]:+.3f} (p={opp_p:.1e})")
    print(f"  FPR  adhd_nd ={pa[2]:.3f}  casual={pc[2]:.3f}  "
          f"PRED-EQUALITY gap={pa[2]-pc[2]:+.3f} (p={pe_p:.1e})")
    print(f"  screening (ref+casual): P={P:.3f} R={R:.3f} F1={F1:.3f}\n")
    return dict(scenario=name, fnr_adhd=fa[2], fnr_ref=fr[2], fpr_adhd_nd=pa[2],
                fpr_casual=pc[2], opp_gap=fa[2]-fr[2], pe_gap=pa[2]-pc[2],
                opp_p=opp_p, pe_p=pe_p, f1=F1)


print("=" * 78)
print("EQUALIZED-ODDS EXPERIMENT")
print("=" * 78)
res = [
    run("A  standard        (no ADHD)", [ref_tr], [ctrl_tr]),
    run("B  mitigation      (+adhd_dep as pos)", [ref_tr, adhd_tr], [ctrl_tr]),
    run("C  disentangled    (+adhd_dep pos, +adhd_nondep neg)",
        [ref_tr, adhd_tr], [ctrl_tr, nd_tr]),
]
pd.DataFrame(res).to_csv("v2_results/equalized_odds.csv", index=False)
print("Saved -> v2_results/equalized_odds.csv")
