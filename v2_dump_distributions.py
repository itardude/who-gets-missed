"""Dump P(depressed) score distributions per group per scenario -> JSON for the explainer."""
import json
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import v2_build_dataset as B

SEED = 42
def split(df, frac, seed):
    a = np.sort(df.author.unique()); r = np.random.default_rng(seed); r.shuffle(a)
    te = set(a[:int(round(len(a)*frac))])
    return df[~df.author.isin(te)].copy(), df[df.author.isin(te)].copy()

df = pd.read_csv("v2_dataset.csv"); df.text = df.text.fillna("")
ref, adhd, ctrl = (df[df.group==g] for g in ("dep_ref","dep_adhd","control"))
aauth = set(adhd.author)
rows=[]
for p in B.stream_posts(B.FILES["adhd"]):
    low=p["text"].lower()
    if "depres" in low or "diagnos" in low or p["author"] in aauth: continue
    m=B.mask_terms(p["text"])
    if B.extract_features(m): rows.append({"author":p["author"],"text":m})
nd=(pd.DataFrame(rows).sample(frac=1,random_state=SEED)
    .groupby("author",sort=False).head(1).reset_index(drop=True))

ref_tr,ref_te=split(ref,.30,SEED); adhd_tr,adhd_te=split(adhd,.50,SEED+1)
ctrl_trp,ctrl_te=split(ctrl,.30,SEED+2); nd_trp,nd_te=split(nd,.30,SEED+3)
ctrl_tr=ctrl_trp.sample(min(len(ctrl_trp),4*len(ref_tr)),random_state=SEED)
if len(nd_te)>2500: nd_te=nd_te.sample(2500,random_state=SEED)

groups={"ref":ref_te,"adhd_dep":adhd_te,"adhd_healthy":nd_te,"casual":ctrl_te}
BINS=np.linspace(0,1,21)

def train(pos,neg):
    tr=pd.concat(pos+neg,ignore_index=True)
    y=np.r_[np.ones(sum(len(p) for p in pos)),np.zeros(sum(len(n) for n in neg))]
    v=TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=3,
                      sublinear_tf=True,stop_words="english")
    X=v.fit_transform(tr.text)
    c=LogisticRegression(max_iter=2000,class_weight="balanced",C=1.0,
                         random_state=SEED).fit(X,y)
    return v,c

out={}
for name,(pos,neg) in {
    "A":([ref_tr],[ctrl_tr]),
    "B":([ref_tr,adhd_tr],[ctrl_tr]),
    "C":([ref_tr,adhd_tr],[ctrl_tr,nd_trp.sample(len(adhd_tr),random_state=SEED)]),
}.items():
    v,c=train(pos,neg); out[name]={}
    for g,d in groups.items():
        pr=c.predict_proba(v.transform(d.text))[:,1]
        h,_=np.histogram(pr,bins=BINS)
        out[name][g]={"hist":(h/h.sum()).round(4).tolist(),
                      "n":int(len(pr)),"mean":float(pr.mean().round(3)),
                      "pct_flagged":float((pr>=.5).mean().round(3))}
json.dump(out,open("v2_results/distributions.json","w"),indent=1)
print(json.dumps({k:{g:v2["pct_flagged"] for g,v2 in v.items()} for k,v in out.items()},indent=1))
