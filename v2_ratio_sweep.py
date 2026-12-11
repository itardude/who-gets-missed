"""
How MUCH healthy-ADHD data should go into training?
===================================================
Scenario C used a 1:1 mix of depressed:healthy ADHD posts, chosen arbitrarily.
This sweeps that ratio to map the fairness frontier:

  positives = ref_tr + adhd_dep_tr (fixed, 1208 depressed ADHD)
  negatives = casual_tr + N healthy ADHD posts   <-- N is swept

  N = 0     -> Scenario B (naive fix; the shortcut "ADHD = depressed" is available)
  N = 1208  -> Scenario C (1:1)
  N = 26576 -> the true observed base rate in r/ADHD (~1:22)

Reports both fairness axes at every N:
  opportunity gap    = FNR(adhd_dep) - FNR(ref)        [missed when depressed]
  predictive-eq gap  = FPR(adhd_nondep) - FPR(casual)  [false-alarmed when healthy]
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
adhd_auth = set(adhd.author)

print("Building healthy (non-depressed) r/ADHD pool ...")
rows=[]
for p in B.stream_posts(B.FILES["adhd"]):
    low=p["text"].lower()
    if "depres" in low or "diagnos" in low or p["author"] in adhd_auth: continue
    m=B.mask_terms(p["text"])
    if B.extract_features(m): rows.append({"author":p["author"],"text":m})
nd=(pd.DataFrame(rows).sample(frac=1,random_state=SEED)
    .groupby("author",sort=False).head(1).reset_index(drop=True))
print(f"  healthy ADHD pool: {len(nd)}")

ref_tr,ref_te   = split(ref,.30,SEED)
adhd_tr,adhd_te = split(adhd,.50,SEED+1)
ctrl_trp,ctrl_te= split(ctrl,.30,SEED+2)
nd_trp,nd_te    = split(nd,.30,SEED+3)
ctrl_tr = ctrl_trp.sample(min(len(ctrl_trp),4*len(ref_tr)),random_state=SEED)
if len(nd_te)>2500: nd_te=nd_te.sample(2500,random_state=SEED)

test = pd.concat([ref_te.assign(g="ref",y=1), adhd_te.assign(g="adhd_dep",y=1),
                  ctrl_te.assign(g="casual",y=0), nd_te.assign(g="adhd_nondep",y=0)],
                 ignore_index=True)
n_pos_adhd = len(adhd_tr)
print(f"  depressed-ADHD in training: {n_pos_adhd}")
print(f"  healthy-ADHD available for training: {len(nd_trp)}\n")

def run(N):
    negs=[ctrl_tr] if N==0 else [ctrl_tr, nd_trp.sample(min(N,len(nd_trp)),random_state=SEED)]
    tr=pd.concat([ref_tr,adhd_tr]+negs,ignore_index=True)
    y=np.r_[np.ones(len(ref_tr)+len(adhd_tr)), np.zeros(sum(len(n) for n in negs))]
    vec=TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=3,
                        sublinear_tf=True,stop_words="english")
    X=vec.fit_transform(tr.text)
    clf=LogisticRegression(max_iter=2000,class_weight="balanced",C=1.0,
                           random_state=SEED).fit(X,y)
    pred=(clf.predict_proba(vec.transform(test.text))[:,1]>=THRESH).astype(int)
    t=test.assign(pred=pred)
    fnr=lambda g:(t[(t.g==g)].pred==0).mean()
    fpr=lambda g:(t[(t.g==g)].pred==1).mean()
    core=t[t.g.isin(["ref","casual"])]
    P,R,F1,_=precision_recall_fscore_support(core.y,core.pred,average="binary",zero_division=0)
    return dict(N=N, ratio=f"1:{N/n_pos_adhd:.1f}",
                fnr_adhd=fnr("adhd_dep"), fnr_ref=fnr("ref"),
                fpr_adhd_nd=fpr("adhd_nondep"), fpr_casual=fpr("casual"),
                opp_gap=fnr("adhd_dep")-fnr("ref"),
                pe_gap=fpr("adhd_nondep")-fpr("casual"), f1=F1)

Ns=[0,302,604,1208,2416,4832,9664,19328,len(nd_trp)]
res=[run(N) for N in Ns]
r=pd.DataFrame(res)
r["total_unfairness"]=r.opp_gap.abs()+r.pe_gap.abs()

print("="*104)
print("RATIO SWEEP — healthy-ADHD negatives added to training")
print("="*104)
print(f"{'N healthy':>10}{'ratio':>8}{'FNR_adhd':>10}{'FNR_ref':>9}{'MISSgap':>9}"
      f"{'FPR_adhdND':>12}{'FPR_cas':>9}{'FAgap':>8}{'F1':>7}{'unfair':>8}")
for _,x in r.iterrows():
    tag=""
    if x.N==0: tag="  <- Scenario B"
    if x.N==1208: tag="  <- Scenario C"
    print(f"{int(x.N):>10}{x.ratio:>8}{x.fnr_adhd:>10.3f}{x.fnr_ref:>9.3f}{x.opp_gap:>+9.3f}"
          f"{x.fpr_adhd_nd:>12.3f}{x.fpr_casual:>9.3f}{x.pe_gap:>+8.3f}{x.f1:>7.3f}"
          f"{x.total_unfairness:>8.3f}{tag}")

best=r.loc[r.total_unfairness.idxmin()]
print(f"\nMinimum combined unfairness at N={int(best.N)} (ratio {best.ratio}): "
      f"miss gap {best.opp_gap:+.3f}, false-alarm gap {best.pe_gap:+.3f}, F1={best.f1:.3f}")
r.to_csv("v2_results/ratio_sweep.csv",index=False)
print("Saved -> v2_results/ratio_sweep.csv")
