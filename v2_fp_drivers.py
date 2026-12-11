"""
Why does the model false-alarm on non-depressed ADHD posts?
Which words drive it? And what distinguishes CAUGHT vs MISSED depressed-ADHD?
"""
import numpy as np, pandas as pd
from scipy.sparse import vstack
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
adhd_auth = set(adhd.author)

# non-depressed ADHD (test only needed)
rows=[]
for p in B.stream_posts(B.FILES["adhd"]):
    low=p["text"].lower()
    if "depres" in low or "diagnos" in low or p["author"] in adhd_auth: continue
    m=B.mask_terms(p["text"]); f=B.extract_features(m)
    if f: rows.append({"author":p["author"],"text":m})
nd=pd.DataFrame(rows).sample(frac=1,random_state=SEED).groupby("author").head(1)

ref_tr,ref_te=split(ref,.30,SEED); adhd_tr,adhd_te=split(adhd,.50,SEED+1)
ctrl_trp,ctrl_te=split(ctrl,.30,SEED+2); _,nd_te=split(nd,.30,SEED+3)
ctrl_tr=ctrl_trp.sample(min(len(ctrl_trp),4*len(ref_tr)),random_state=SEED)
if len(nd_te)>2500: nd_te=nd_te.sample(2500,random_state=SEED)

# MODEL A: ref(+) vs casual(-)  — the standard screener
vec=TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=3,sublinear_tf=True,stop_words="english")
Xtr=vec.fit_transform(pd.concat([ref_tr,ctrl_tr]).text)
y=np.r_[np.ones(len(ref_tr)),np.zeros(len(ctrl_tr))]
clf=LogisticRegression(max_iter=2000,class_weight="balanced",C=1.0,random_state=SEED).fit(Xtr,y)
feat=np.array(vec.get_feature_names_out()); coef=clf.coef_[0]

def top_contrib(texts, k=20):
    X=vec.transform(texts); contrib=np.asarray(X.multiply(coef).sum(0)).ravel()
    return feat[np.argsort(contrib)[::-1][:k]]

# non-depressed ADHD posts the model FALSELY flags as depressed
ndX=vec.transform(nd_te.text); ndp=clf.predict_proba(ndX)[:,1]
fp=nd_te[ndp>=0.5]
print(f"non-depressed ADHD test: {len(nd_te)}, falsely flagged: {len(fp)} ({len(fp)/len(nd_te):.1%})")
print("\nWORDS DRIVING FALSE ALARMS on non-depressed ADHD posts:")
print(" ", ", ".join(top_contrib(fp.text)))

# depressed-ADHD: caught vs missed
adX=vec.transform(adhd_te.text); adp=clf.predict_proba(adX)[:,1]
caught=adhd_te[adp>=0.5]; missed=adhd_te[adp<0.5]
print(f"\ndepressed-ADHD caught={len(caught)} missed={len(missed)}")
print("\nWords driving CAUGHT depressed-ADHD posts:")
print(" ", ", ".join(top_contrib(caught.text)))
print("\nWords present in MISSED depressed-ADHD posts (top positive-coef terms they contain):")
print(" ", ", ".join(top_contrib(missed.text)))

# the discriminators: high-coef words that are depression-SPECIFIC (rare in ADHD-nondep)
print("\nMost depression-predictive words, and how often they appear in each group:")
top_dep=feat[np.argsort(coef)[::-1][:40]]
def rate(texts,w):
    return np.mean([1 if w in t.split() else 0 for t in texts])
print(f"  {'word':<14}{'coef':>6}{'%dep-ref':>10}{'%adhd-dep':>11}{'%adhd-nondep':>14}")
for w in ["suicidal","suicide","die","worthless","empty","hopeless","cry","therapy",
          "focus","meds","tired","overwhelmed","struggle","brain","work"]:
    if w in feat:
        c=coef[list(feat).index(w)]
        print(f"  {w:<14}{c:>6.2f}{rate(ref_te.text,w):>10.2%}{rate(adhd_te.text,w):>11.2%}{rate(nd_te.text,w):>14.2%}")
