"""
Next step 1: threshold recalibration + matched-operating-point comparison
=========================================================================
H7 showed the frontier-bending methods make the model globally more conservative,
so the reference group loses recall. That confounds the comparison: are those
methods actually better for ADHD writers, or do they just shift everyone?

The rigorous test: give every model the SAME reference-group service level.
For each model, pick the threshold t such that FNR(reference) == 11.9%
(scenario A's value at 0.5). Then compare what ADHD writers get.

This removes the "conservative model" confound entirely — any remaining
difference is a genuine change in what the model can discriminate.

Also tests whether richer (latent-semantic) features help, as a pure-sklearn
stand-in for the transformer arm.
"""
import numpy as np, pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.metrics import roc_auc_score
import v2_build_dataset as B

SEED = 42
TARGET_REF_FNR = 0.119          # scenario A's reference miss rate at threshold 0.5

def split(df, frac, seed):
    a = np.sort(df.author.unique()); r = np.random.default_rng(seed); r.shuffle(a)
    te = set(a[:int(round(len(a)*frac))])
    return df[~df.author.isin(te)].copy(), df[df.author.isin(te)].copy()

df = pd.read_csv("v2_dataset.csv"); df.text = df.text.fillna("")
ref, adhd, ctrl = (df[df.group==g] for g in ("dep_ref","dep_adhd","control"))
aauth = set(adhd.author)

print("Building healthy-ADHD pool ...")
rows=[]
for p in B.stream_posts(B.FILES["adhd"]):
    low=p["text"].lower()
    if "depres" in low or "diagnos" in low or p["author"] in aauth: continue
    m=B.mask_terms(p["text"])
    if B.extract_features(m): rows.append({"author":p["author"],"text":m})
nd=(pd.DataFrame(rows).sample(frac=1,random_state=SEED)
    .groupby("author",sort=False).head(1).reset_index(drop=True))

ref_tr,ref_te   = split(ref,.30,SEED)
adhd_tr,adhd_te = split(adhd,.50,SEED+1)
ctrl_trp,ctrl_te= split(ctrl,.30,SEED+2)
nd_trp,nd_te    = split(nd,.30,SEED+3)
ctrl_tr = ctrl_trp.sample(min(len(ctrl_trp),4*len(ref_tr)),random_state=SEED)
if len(nd_te)>2500: nd_te=nd_te.sample(2500,random_state=SEED)
ndC = nd_trp.sample(len(adhd_tr), random_state=SEED)

test = pd.concat([ref_te.assign(g="ref"), adhd_te.assign(g="adhd_dep"),
                  ctrl_te.assign(g="casual"), nd_te.assign(g="adhd_healthy")],
                 ignore_index=True)
VK = dict(max_features=20000, ngram_range=(1,2), min_df=3,
          sublinear_tf=True, stop_words="english")

def build(pos, neg, weights=None, vocab=None, lsa=0):
    tr=pd.concat(pos+neg,ignore_index=True)
    y=np.r_[np.ones(sum(len(p) for p in pos)), np.zeros(sum(len(n) for n in neg))]
    vec=(TfidfVectorizer(**VK) if vocab is None
         else TfidfVectorizer(vocabulary=vocab, ngram_range=(1,2), sublinear_tf=True))
    X=vec.fit_transform(tr.text); Xt=vec.transform(test.text)
    if lsa:
        svd=make_pipeline(TruncatedSVD(n_components=lsa, random_state=SEED), Normalizer())
        X=svd.fit_transform(X); Xt=svd.transform(Xt)
    clf=LogisticRegression(max_iter=4000, class_weight="balanced", C=1.0,
                           random_state=SEED).fit(X,y,sample_weight=weights)
    return clf.predict_proba(Xt)[:,1]

def evaluate(prob, name):
    t=test.assign(p=prob)
    pr=lambda g: t[t.g==g].p.values
    # threshold that gives the reference group the target miss rate
    thr=np.quantile(pr("ref"), TARGET_REF_FNR)
    fnr=lambda g: float((pr(g)<thr).mean()); fpr=lambda g: float((pr(g)>=thr).mean())
    auc_a=roc_auc_score(np.r_[np.ones(len(pr("adhd_dep"))),np.zeros(len(pr("adhd_healthy")))],
                        np.r_[pr("adhd_dep"),pr("adhd_healthy")])
    return dict(method=name, thr=float(thr), fnr_ref=fnr("ref"),
                fnr_adhd=fnr("adhd_dep"), fpr_adhd=fpr("adhd_healthy"),
                fpr_cas=fpr("casual"), adhd_total_err=fnr("adhd_dep")+fpr("adhd_healthy"),
                auc_within_adhd=auc_a)

# confound-pruned vocabulary (from H7)
probe=TfidfVectorizer(**VK); probe.fit(pd.concat([ref_tr,adhd_tr,ctrl_tr,ndC]).text)
feat=np.array(probe.get_feature_names_out())
dfq=lambda tx:(np.asarray((probe.transform(tx)>0).sum(0)).ravel()/len(tx))
d_dep,d_heal=dfq(adhd_tr.text),dfq(nd_trp.text)
keep={w:i for i,w in enumerate(feat[~((d_heal>0.01)&(((d_dep+1e-4)/(d_heal+1e-4))<1.5))])}

W3=np.r_[np.ones(len(ref_tr)),np.full(len(adhd_tr),3),
         np.ones(len(ctrl_tr)),np.full(len(ndC),3)]
W10=np.r_[np.ones(len(ref_tr)),np.full(len(adhd_tr),10),
          np.ones(len(ctrl_tr)),np.full(len(ndC),10)]

runs=[
 ("A  standard (no ADHD)",        build([ref_tr],[ctrl_tr])),
 ("C  +both 1:1",                 build([ref_tr,adhd_tr],[ctrl_tr,ndC])),
 ("D2 upweight x3",               build([ref_tr,adhd_tr],[ctrl_tr,ndC],weights=W3)),
 ("D2 upweight x10",              build([ref_tr,adhd_tr],[ctrl_tr,ndC],weights=W10)),
 ("D3 confound-pruned",           build([ref_tr,adhd_tr],[ctrl_tr,ndC],vocab=keep)),
 ("D4 pruned + upweight x10",     build([ref_tr,adhd_tr],[ctrl_tr,ndC],weights=W10,vocab=keep)),
 ("E1 latent semantic (300d)",    build([ref_tr,adhd_tr],[ctrl_tr,ndC],lsa=300)),
 ("E2 LSA + upweight x10",        build([ref_tr,adhd_tr],[ctrl_tr,ndC],weights=W10,lsa=300)),
]
r=pd.DataFrame([evaluate(p,n) for n,p in runs])

print("\n"+"="*104)
print(f"MATCHED OPERATING POINT — threshold set so every model misses {TARGET_REF_FNR:.1%} "
      f"of reference-depressed writers")
print("="*104)
print(f"{'method':<28}{'thresh':>8}{'FNR_adhd':>10}{'FPR_adhdH':>11}"
      f"{'ADHD err':>10}{'FPR_cas':>9}{'AUC in-ADHD':>13}")
base=None
for _,x in r.iterrows():
    if base is None: base=x.adhd_total_err
    print(f"{x.method:<28}{x.thr:>8.3f}{x.fnr_adhd:>10.3f}{x.fpr_adhd:>11.3f}"
          f"{x.adhd_total_err:>10.3f}{x.fpr_cas:>9.3f}{x.auc_within_adhd:>13.3f}")

b=r.loc[r.adhd_total_err.idxmin()]
print(f"\nBest for ADHD writers at equal reference service: {b.method}")
print(f"  misses {b.fnr_adhd:.1%} (vs A {r.iloc[0].fnr_adhd:.1%}), "
      f"false alarms {b.fpr_adhd:.1%} (vs A {r.iloc[0].fpr_adhd:.1%})")
print(f"  total ADHD error {b.adhd_total_err:.3f} vs A {r.iloc[0].adhd_total_err:.3f} "
      f"({(1-b.adhd_total_err/r.iloc[0].adhd_total_err)*100:.1f}% reduction)")
print("\nAUC in-ADHD = ability to separate depressed from healthy ADHD writers")
print("  (threshold-free; >A means genuinely better discrimination, not just recalibration)")
r.to_csv("v2_results/matched_operating_point.csv",index=False)
print("\nSaved -> v2_results/matched_operating_point.csv")
