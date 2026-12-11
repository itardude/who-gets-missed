"""
Can we IMPROVE false alarms without increasing misses? (bend the frontier inward)
=================================================================================
Every earlier scenario slides ALONG the trade-off curve. To beat it we need the
model to discriminate WITHIN the ADHD community, not just re-weight it.

Strategies tested:
  D1  ADHD specialist      train only adhd_dep vs adhd_healthy
                           -> diagnostic: does a within-community signal exist?
  D2  ADHD upweighting     single model, ADHD examples weighted xW so the hard
                           sub-problem dominates the loss instead of being noise
  D3  confound pruning     drop vocabulary that is common in ADHD writing but
                           does NOT discriminate depressed vs healthy ADHD
                           (removes the "sounds like ADHD" shortcut)
  D4  D3 + upweighting     combination

Scored on the same axes as the frontier:
  miss gap        = FNR(adhd_dep)     - FNR(ref)
  false-alarm gap = FPR(adhd_healthy) - FPR(casual)
A method BEATS the frontier if it reaches a lower false-alarm gap at equal-or-lower
miss gap than any ratio-sweep point.
"""
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
import v2_build_dataset as B

SEED, THRESH = 42, 0.50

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

test = pd.concat([ref_te.assign(g="ref",y=1), adhd_te.assign(g="adhd_dep",y=1),
                  ctrl_te.assign(g="casual",y=0), nd_te.assign(g="adhd_healthy",y=0)],
                 ignore_index=True)
VK = dict(max_features=20000, ngram_range=(1,2), min_df=3,
          sublinear_tf=True, stop_words="english")

def score(vec, clf, label):
    p=(clf.predict_proba(vec.transform(test.text))[:,1]>=THRESH).astype(int)
    t=test.assign(pred=p)
    fnr=lambda g:(t[t.g==g].pred==0).mean(); fpr=lambda g:(t[t.g==g].pred==1).mean()
    core=t[t.g.isin(["ref","casual"])]
    _,_,F1,_=precision_recall_fscore_support(core.y,core.pred,average="binary",zero_division=0)
    return dict(method=label, fnr_adhd=fnr("adhd_dep"), fnr_ref=fnr("ref"),
                fpr_adhd=fpr("adhd_healthy"), fpr_cas=fpr("casual"),
                miss_gap=fnr("adhd_dep")-fnr("ref"),
                fa_gap=fpr("adhd_healthy")-fpr("casual"), f1=F1)

def fit(pos, neg, label, weights=None, vocab=None):
    tr=pd.concat(pos+neg,ignore_index=True)
    y=np.r_[np.ones(sum(len(p) for p in pos)), np.zeros(sum(len(n) for n in neg))]
    vec=TfidfVectorizer(**VK) if vocab is None else TfidfVectorizer(
        vocabulary=vocab, ngram_range=(1,2), sublinear_tf=True)
    X=vec.fit_transform(tr.text)
    clf=LogisticRegression(max_iter=3000,class_weight="balanced",C=1.0,
                           random_state=SEED).fit(X,y,sample_weight=weights)
    return vec, clf

res=[]

# ---- reference points ----------------------------------------------------
v,c = fit([ref_tr],[ctrl_tr],"A standard"); res.append(score(v,c,"A  standard (no ADHD)"))
v,c = fit([ref_tr,adhd_tr],[ctrl_tr],"B"); res.append(score(v,c,"B  +depressed ADHD"))
ndC = nd_trp.sample(len(adhd_tr),random_state=SEED)
v,c = fit([ref_tr,adhd_tr],[ctrl_tr,ndC],"C"); res.append(score(v,c,"C  +both, 1:1"))

# ---- D1 diagnostic: is there ANY within-ADHD signal? ---------------------
ndD1 = nd_trp.sample(min(len(nd_trp), 4*len(adhd_tr)), random_state=SEED)
vs,cs = fit([adhd_tr],[ndD1],"D1")
pr = cs.predict_proba(vs.transform(test.text))[:,1]
t1 = test.assign(pred=(pr>=THRESH).astype(int))
f_adhd=(t1[t1.g=="adhd_dep"].pred==0).mean(); p_adhd=(t1[t1.g=="adhd_healthy"].pred==1).mean()
print(f"\nD1 ADHD-only specialist (diagnostic): within-ADHD FNR={f_adhd:.3f} "
      f"FPR={p_adhd:.3f}   [scenario A was FNR=0.214 FPR=0.407]")

# ---- D2 upweight the ADHD sub-problem ------------------------------------
for W in (3, 10, 30):
    n_pos, n_neg = len(ref_tr)+len(adhd_tr), len(ctrl_tr)+len(ndC)
    w = np.r_[np.ones(len(ref_tr)), np.full(len(adhd_tr),W),
              np.ones(len(ctrl_tr)), np.full(len(ndC),W)]
    v,c = fit([ref_tr,adhd_tr],[ctrl_tr,ndC], f"D2x{W}", weights=w)
    res.append(score(v,c,f"D2  ADHD upweighted x{W}"))

# ---- D3 confound pruning --------------------------------------------------
probe = TfidfVectorizer(**VK); probe.fit(pd.concat([ref_tr,adhd_tr,ctrl_tr,ndC]).text)
feat = np.array(probe.get_feature_names_out())
def docfreq(texts):
    X=probe.transform(texts); return np.asarray((X>0).sum(0)).ravel()/X.shape[0]
d_dep, d_heal = docfreq(adhd_tr.text), docfreq(nd_trp.text)
ratio = (d_dep+1e-4)/(d_heal+1e-4)
# a confound = common in ADHD writing but ~equally common whether depressed or not
confound = (d_heal > 0.01) & (ratio < 1.5)
keep = {w:i for i,w in enumerate(feat[~confound])}
print(f"\nD3 pruned {int(confound.sum())} confound terms "
      f"(e.g. {', '.join(feat[confound][:12])})")
print(f"   vocabulary kept: {len(keep)}")

v,c = fit([ref_tr,adhd_tr],[ctrl_tr,ndC],"D3", vocab=keep)
res.append(score(v,c,"D3  confound-pruned vocab"))

w = np.r_[np.ones(len(ref_tr)), np.full(len(adhd_tr),10),
          np.ones(len(ctrl_tr)), np.full(len(ndC),10)]
v,c = fit([ref_tr,adhd_tr],[ctrl_tr,ndC],"D4", weights=w, vocab=keep)
res.append(score(v,c,"D4  pruned + upweight x10"))

# ---- report ---------------------------------------------------------------
r=pd.DataFrame(res); r["total"]=r.miss_gap.abs()+r.fa_gap.abs()
print("\n"+"="*94)
print("BENDING THE FRONTIER — lower is better on BOTH gap columns")
print("="*94)
print(f"{'method':<28}{'FNR_adhd':>10}{'MISS gap':>10}{'FPR_adhdH':>11}{'FA gap':>9}{'F1':>7}{'total':>8}")
for _,x in r.iterrows():
    print(f"{x.method:<28}{x.fnr_adhd:>10.3f}{x.miss_gap:>+10.3f}{x.fpr_adhd:>11.3f}"
          f"{x.fa_gap:>+9.3f}{x.f1:>7.3f}{x.total:>8.3f}")

fr=pd.read_csv("v2_results/ratio_sweep.csv")
print("\nDoes any method beat the ratio-sweep frontier?")
for _,x in r.iterrows():
    if x.method.startswith(("A ","B ","C ")): continue
    better=fr[(fr.opp_gap<=x.miss_gap+1e-9)&(fr.pe_gap<=x.fa_gap+1e-9)]
    print(f"  {x.method:<28} {'BEATS frontier' if len(better)==0 else 'on/inside old curve: no'}")
r.to_csv("v2_results/bend_frontier.csv",index=False)
print("\nSaved -> v2_results/bend_frontier.csv")
