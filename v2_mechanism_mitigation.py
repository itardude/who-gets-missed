"""
How did adding ADHD data fix the miss? — mechanistic analysis
=============================================================
Both scenario-A and scenario-B classifiers are TF-IDF + logistic regression,
so the learned coefficients ARE the decision rule. We fit BOTH models on the
SAME feature space (vectorizer fit on B's training text) so their per-word
weights are directly comparable, then ask:

  1. Which words gained depression-weight when ADHD posts entered training?
     (coef_B - coef_A)  -> the "ADHD dialect of distress" the model learned.
  2. Did it KEEP the canonical clinical vocabulary? (additive vs replacement)
  3. Which specific ADHD test posts flipped from missed -> caught, and what
     newly-weighted words do they contain?

Note: pronouns (i/me/my) are English stopwords -> NOT in the feature space,
so the model never used the "I signal" directly; self-reference was a proxy
for the externalized style whose *content words* differ. This quantifies that.
"""

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = "."
SEED = 42
TEST_FRAC, ADHD_HOLDOUT_FRAC, CTRL_RATIO, THRESH = 0.30, 0.50, 4, 0.50


def split_authors(df, test_frac, seed):
    a = np.sort(df["author"].unique())
    r = np.random.default_rng(seed); r.shuffle(a)
    n = int(round(len(a) * test_frac))
    test = set(a[:n])
    return df[~df["author"].isin(test)].copy(), df[df["author"].isin(test)].copy()


df = pd.read_csv("v2_dataset.csv"); df["text"] = df["text"].fillna("")
dep_ref = df[df.group == "dep_ref"]; dep_adhd = df[df.group == "dep_adhd"]
control = df[df.group == "control"]

ref_tr, ref_te = split_authors(dep_ref, TEST_FRAC, SEED)
adhd_tr, adhd_te = split_authors(dep_adhd, ADHD_HOLDOUT_FRAC, SEED + 1)
ctrl_trp, ctrl_te = split_authors(control, TEST_FRAC, SEED + 2)
ctrl_tr = ctrl_trp.sample(n=min(len(ctrl_trp), CTRL_RATIO * len(ref_tr)), random_state=SEED)

# shared feature space = fit on B's (larger) training text
train_B = pd.concat([ref_tr, adhd_tr, ctrl_tr], ignore_index=True)
vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3,
                      sublinear_tf=True, stop_words="english")
vec.fit(train_B["text"])
feat = np.array(vec.get_feature_names_out())

Xref, Xadhd, Xctrl = (vec.transform(d["text"]) for d in (ref_tr, adhd_tr, ctrl_tr))

def fit(Xparts, yparts):
    X = vstack(Xparts); y = np.concatenate(yparts)
    m = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=SEED)
    m.fit(X, y); return m

mA = fit([Xref, Xctrl], [np.ones(Xref.shape[0]), np.zeros(Xctrl.shape[0])])
mB = fit([Xref, Xadhd, Xctrl],
         [np.ones(Xref.shape[0]), np.ones(Xadhd.shape[0]), np.zeros(Xctrl.shape[0])])

cA, cB = mA.coef_[0], mB.coef_[0]
delta = cB - cA

print("=" * 68)
print("1. WORDS THE MODEL NEWLY LEARNED TO READ AS DISTRESS  (coef_B - coef_A)")
print("=" * 68)
up = np.argsort(delta)[::-1][:30]
for i in up:
    print(f"  {feat[i]:<22} A={cA[i]:+.2f}  B={cB[i]:+.2f}  Δ={delta[i]:+.2f}")

print("\n" + "=" * 68)
print("2. DID IT KEEP THE CANONICAL CLINICAL VOCABULARY? (additive vs replace)")
print("=" * 68)
canonical = ["feel", "therapy", "suicidal", "therapist", "meds", "hate", "worse",
             "anymore", "suicide", "medication", "die", "tired", "struggling", "bed"]
kept = [(w, cA[list(feat).index(w)], cB[list(feat).index(w)])
        for w in canonical if w in feat]
print(f"  {'word':<14}{'coef_A':>8}{'coef_B':>8}{'Δ':>8}")
for w, a, b in kept:
    print(f"  {w:<14}{a:>8.2f}{b:>8.2f}{b-a:>8.2f}")
print(f"\n  mean Δ on canonical words: {np.mean([b-a for _,a,b in kept]):+.3f} "
      f"(≈0 => vocabulary was EXPANDED, not swapped)")

print("\n" + "=" * 68)
print("3. WHICH ADHD POSTS FLIPPED missed->caught, AND WHY")
print("=" * 68)
pa = pd.read_csv("v2_results/test_predictions_scenarioA.csv")
pb = pd.read_csv("v2_results/test_predictions_scenarioB.csv")
m = pa.merge(pb, on="id", suffixes=("_A", "_B"))
adhd_pos = m[(m.group_A == "dep_adhd") & (m.label_A == 1)]
rescued = adhd_pos[(adhd_pos.fn_A == 1) & (adhd_pos.fn_B == 0)]
persist = adhd_pos[(adhd_pos.fn_A == 1) & (adhd_pos.fn_B == 1)]
regress = adhd_pos[(adhd_pos.fn_A == 0) & (adhd_pos.fn_B == 1)]
print(f"  ADHD test positives:        {len(adhd_pos)}")
print(f"  missed by A:                {int(adhd_pos.fn_A.sum())}")
print(f"  missed by B:                {int(adhd_pos.fn_B.sum())}")
print(f"  RESCUED (missed A, caught B): {len(rescued)}")
print(f"  still missed by both:       {len(persist)}")
print(f"  newly missed by B (cost):   {len(regress)}")
print(f"  mean P(depressed) on rescued posts:  A={rescued.prob_A.mean():.3f} -> "
      f"B={rescued.prob_B.mean():.3f}")

# what newly-up-weighted words do rescued posts contain most?
rescued_text = df.set_index("id").loc[rescued.id]["text"]
Xr = vec.transform(rescued_text)
# per-term contribution to the depression score in B, summed over rescued posts
contrib = np.asarray(Xr.multiply(cB).sum(axis=0)).ravel()
# restrict to terms that also GAINED weight A->B
gained = np.where(delta > 0.05, contrib, 0)
top_drivers = np.argsort(gained)[::-1][:20]
print("\n  Top newly-weighted words actually driving the rescued posts:")
print("   ", ", ".join(feat[i] for i in top_drivers))

print("\n" + "=" * 68)
print("4. COST CHECK — reference group unharmed?")
print("=" * 68)
ref_pos = m[(m.group_A == "dep_ref") & (m.label_A == 1)]
print(f"  reference FNR:  A={ref_pos.fn_A.mean():.3f} -> B={ref_pos.fn_B.mean():.3f}")
print(f"  reference positives newly missed by B: "
      f"{int(((ref_pos.fn_A==0)&(ref_pos.fn_B==1)).sum())}  |  "
      f"newly caught by B: {int(((ref_pos.fn_A==1)&(ref_pos.fn_B==0)).sum())}")
