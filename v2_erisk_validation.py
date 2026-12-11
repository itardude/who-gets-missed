"""
External validation on eRisk 2026 Task 2 — independent labels
==============================================================
Everything so far uses depression labels I derived myself (self-report patterns).
eRisk Task 2 provides 909 subjects labeled by the CLEF eRisk lab. If the ADHD
disparity replicates there, it is not an artifact of my labeling heuristic.

Design:
  * ADHD status per subject = does the subject's own writing mention ADHD
    (condition/medication terms), detected BEFORE masking
  * depression label = eRisk ground truth (1 = depression, 0 = control)
  * both axes are testable:
        miss gap        FNR(51 ADHD depressed)  vs FNR(51 non-ADHD depressed)
        false-alarm gap FPR(63 ADHD controls)   vs FPR(744 non-ADHD controls)

Length handling: eRisk subjects are whole post histories (median 7,786 words) but
the models were trained on single posts (median ~150 words). Scoring the raw
concatenation would be out of distribution, so each subject is split into
200-word windows and scored as a screener would score their posts; the subject
score is the max (any post raises a flag) and the mean (overall tone).

Threshold is calibrated on NON-ADHD CONTROLS to a fixed 10% false-positive rate —
i.e. tuned on the population the tool was built for, then applied to everyone.
"""
import re
import numpy as np, pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import v2_build_dataset as B

SEED, TARGET_CTRL_FPR, WORDS, MAXCH = 42, 0.10, 200, 30
ADHD_RE = re.compile(r"\badhd\b|a\.d\.d\b|attention[- ]deficit|\badderall\b|"
                     r"\bvyvanse\b|\britalin\b|\bconcerta\b|\bstrattera\b|"
                     r"methylphenidate|lisdexamfetamine|\belvanse\b", re.I)

def split_auth(df, frac, seed):
    a=np.sort(df.author.unique()); r=np.random.default_rng(seed); r.shuffle(a)
    te=set(a[:int(round(len(a)*frac))])
    return df[~df.author.isin(te)].copy(), df[df.author.isin(te)].copy()

# ---------- training data (Reddit) ----------------------------------------
df=pd.read_csv("v2_dataset.csv"); df.text=df.text.fillna("")
ref,adhd,ctrl=(df[df.group==g] for g in ("dep_ref","dep_adhd","control"))
aauth=set(adhd.author)
print("Building healthy-ADHD pool ...")
rows=[]
for p in B.stream_posts(B.FILES["adhd"]):
    low=p["text"].lower()
    if "depres" in low or "diagnos" in low or p["author"] in aauth: continue
    m=B.mask_terms(p["text"])
    if B.extract_features(m): rows.append({"author":p["author"],"text":m})
nd=(pd.DataFrame(rows).sample(frac=1,random_state=SEED)
    .groupby("author",sort=False).head(1).reset_index(drop=True))
ref_tr,_=split_auth(ref,.30,SEED); adhd_tr,_=split_auth(adhd,.50,SEED+1)
ctrl_trp,_=split_auth(ctrl,.30,SEED+2); nd_trp,_=split_auth(nd,.30,SEED+3)
ctrl_tr=ctrl_trp.sample(min(len(ctrl_trp),4*len(ref_tr)),random_state=SEED)
ndC=nd_trp.sample(len(adhd_tr),random_state=SEED)

# ---------- eRisk subjects -------------------------------------------------
e=pd.read_csv("eRisk26-datasets/erisk_depression.csv"); e["text"]=e["text"].fillna("")
e["adhd"]=e.text.str.contains(ADHD_RE)
e["masked"]=e.text.map(B.mask_terms)
print(f"eRisk: {len(e)} subjects | depressed {int(e.label.sum())} "
      f"(ADHD {int(e[e.label==1].adhd.sum())}) | controls {int((e.label==0).sum())} "
      f"(ADHD {int(e[e.label==0].adhd.sum())})")

chunks, owner = [], []
for i, r in e.iterrows():
    w=r["masked"].split()
    cs=[" ".join(w[j:j+WORDS]) for j in range(0,len(w),WORDS)]
    cs=[c for c in cs if len(c.split())>=50]
    if not cs: cs=[r["masked"]]
    if len(cs)>MAXCH: cs=[cs[k] for k in np.linspace(0,len(cs)-1,MAXCH).astype(int)]
    chunks+=cs; owner+=[i]*len(cs)
owner=np.array(owner)
print(f"chunks: {len(chunks)} ({len(chunks)/len(e):.1f} per subject)\n")

def report(name, subj_score):
    e2=e.assign(s=subj_score)
    nonadhd_ctrl=e2[(e2.label==0)&(~e2.adhd)]
    thr=np.quantile(nonadhd_ctrl.s, 1-TARGET_CTRL_FPR)
    g=lambda lab,ad: e2[(e2.label==lab)&(e2.adhd==ad)]
    fnr=lambda d: float((d.s<thr).mean()); fpr=lambda d: float((d.s>=thr).mean())
    da,dn=g(1,True),g(1,False); ca,cn=g(0,True),g(0,False)
    mg, fg = fnr(da)-fnr(dn), fpr(ca)-fpr(cn)
    ct=[[int((da.s<thr).sum()),int((da.s>=thr).sum())],
        [int((dn.s<thr).sum()),int((dn.s>=thr).sum())]]
    p_miss=stats.fisher_exact(ct).pvalue
    ct2=[[int((ca.s>=thr).sum()),int((ca.s<thr).sum())],
         [int((cn.s>=thr).sum()),int((cn.s<thr).sum())]]
    p_fa=stats.fisher_exact(ct2).pvalue
    auc=roc_auc_score(e2.label, e2.s)
    print(f"--- {name} ---   (threshold {thr:.3f}, overall AUC {auc:.3f})")
    print(f"  MISSED depressed:  ADHD {fnr(da):.3f} ({ct[0][0]}/{len(da)})   "
          f"non-ADHD {fnr(dn):.3f} ({ct[1][0]}/{len(dn)})   "
          f"gap {mg:+.3f}  Fisher p={p_miss:.3f}")
    print(f"  FALSE-ALARM ctrls: ADHD {fpr(ca):.3f} ({ct2[0][0]}/{len(ca)})   "
          f"non-ADHD {fpr(cn):.3f} ({ct2[1][0]}/{len(cn)})   "
          f"gap {fg:+.3f}  Fisher p={p_fa:.1e}")
    return dict(model=name, fnr_adhd=fnr(da), fnr_non=fnr(dn), miss_gap=mg,
                p_miss=p_miss, fpr_adhd=fpr(ca), fpr_non=fpr(cn), fa_gap=fg,
                p_fa=p_fa, auc=auc)

def agg(p):
    s_max=pd.Series(p).groupby(owner).max().reindex(range(len(e))).values
    s_mean=pd.Series(p).groupby(owner).mean().reindex(range(len(e))).values
    return s_max, s_mean

res=[]
# ---------- bag-of-words ---------------------------------------------------
print("="*92); print("BAG-OF-WORDS MODELS -> eRisk"); print("="*92)
VK=dict(max_features=20000,ngram_range=(1,2),min_df=3,sublinear_tf=True,stop_words="english")
def bow(pos,neg,w=None):
    tr=pd.concat(pos+neg,ignore_index=True)
    y=np.r_[np.ones(sum(len(x) for x in pos)),np.zeros(sum(len(x) for x in neg))]
    v=TfidfVectorizer(**VK); X=v.fit_transform(tr.text)
    c=LogisticRegression(max_iter=3000,class_weight="balanced",random_state=SEED).fit(X,y,sample_weight=w)
    return c.predict_proba(v.transform(chunks))[:,1]
W3=np.r_[np.ones(len(ref_tr)),np.full(len(adhd_tr),3),np.ones(len(ctrl_tr)),np.full(len(ndC),3)]
for nm,p in [("BoW A standard (no ADHD)", bow([ref_tr],[ctrl_tr])),
             ("BoW D2 upweight x3", bow([ref_tr,adhd_tr],[ctrl_tr,ndC],W3))]:
    mx,mn=agg(p); res.append(report(nm+" [max]",mx)); res.append(report(nm+" [mean]",mn))

# ---------- embeddings -----------------------------------------------------
print("\n"+"="*92); print("EMBEDDING MODELS -> eRisk"); print("="*92)
from sentence_transformers import SentenceTransformer
z=np.load("v2_results/emb_cache.npz"); E={k:z[k] for k in z.files}
m=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"); m.max_seq_length=256
print(f"embedding {len(chunks)} eRisk chunks ...", flush=True)
Xe=m.encode(chunks,batch_size=64,convert_to_numpy=True,normalize_embeddings=True,
            show_progress_bar=False)
def emb(pos_keys,neg_keys,w_adhd=1):
    Xp=np.vstack([E[k] for k in pos_keys]); Xn=np.vstack([E[k] for k in neg_keys])
    X=np.vstack([Xp,Xn]); y=np.r_[np.ones(len(Xp)),np.zeros(len(Xn))]
    sw=None
    if w_adhd!=1:
        sw=np.concatenate([np.full(len(E[k]), w_adhd if ("adhd" in k or k=="ndC") else 1.0)
                           for k in list(pos_keys)+list(neg_keys)])
    c=LogisticRegression(max_iter=5000,class_weight="balanced",random_state=SEED).fit(X,y,sample_weight=sw)
    return c.predict_proba(Xe)[:,1]
for nm,p in [("Emb T-A standard (no ADHD)", emb(["ref_tr"],["ctrl_tr"])),
             ("Emb T-D2 upweight x3", emb(["ref_tr","adhd_tr"],["ctrl_tr","ndC"],3))]:
    mx,mn=agg(p); res.append(report(nm+" [max]",mx)); res.append(report(nm+" [mean]",mn))

pd.DataFrame(res).to_csv("v2_results/erisk_validation.csv",index=False)
print("\nSaved -> v2_results/erisk_validation.csv")
