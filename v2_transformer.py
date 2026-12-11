"""
Next step 2: do contextual embeddings bend the frontier? (transformer arm)
==========================================================================
The bag-of-words ceiling (H7/D1): a model trained ONLY to separate depressed from
healthy ADHD writers still gets FNR 36% / FPR 17%. The words are nearly identical
("I can't focus because nothing matters" vs "I can't focus, any tips?"); only the
MEANING differs. That is precisely what sentence embeddings are supposed to capture.

This runs the identical fairness protocol on sentence-transformer embeddings:
  * embed every train/test post once (cached to .npy)
  * train logistic regression on the embeddings
  * evaluate at the MATCHED OPERATING POINT (reference FNR fixed at 11.9%)

Headline metric: AUC within-ADHD — can the representation tell depressed ADHD
writers from healthy ones at all? Threshold-free, so it measures genuine
discriminative power rather than calibration.

  bag-of-words in-ADHD AUC is the number to beat (see matched_operating_point.csv)
"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import v2_build_dataset as B

SEED, TARGET_REF_FNR = 42, 0.119
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = Path("v2_results/emb_cache.npz")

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

parts = {"ref_tr":ref_tr,"ref_te":ref_te,"adhd_tr":adhd_tr,"adhd_te":adhd_te,
         "ctrl_tr":ctrl_tr,"ctrl_te":ctrl_te,"ndC":ndC,"nd_te":nd_te}
print({k:len(v) for k,v in parts.items()})

# ---- embed (cached) -------------------------------------------------------
if CACHE.exists():
    z=np.load(CACHE); E={k:z[k] for k in parts}
    print(f"loaded cached embeddings from {CACHE}")
else:
    from sentence_transformers import SentenceTransformer
    m=SentenceTransformer(MODEL); m.max_seq_length=256
    E={}
    for k,v in parts.items():
        print(f"  embedding {k} ({len(v)}) ...", flush=True)
        E[k]=m.encode(v.text.tolist(), batch_size=64, convert_to_numpy=True,
                      normalize_embeddings=True, show_progress_bar=False)
    np.savez_compressed(CACHE, **E)
    print(f"cached -> {CACHE}")

Xte=np.vstack([E["ref_te"],E["adhd_te"],E["ctrl_te"],E["nd_te"]])
gte=np.r_[["ref"]*len(ref_te),["adhd_dep"]*len(adhd_te),
          ["casual"]*len(ctrl_te),["adhd_healthy"]*len(nd_te)]

def run(name, pos_keys, neg_keys, w_adhd=1):
    Xp=np.vstack([E[k] for k in pos_keys]); Xn=np.vstack([E[k] for k in neg_keys])
    X=np.vstack([Xp,Xn]); y=np.r_[np.ones(len(Xp)),np.zeros(len(Xn))]
    sw=None
    if w_adhd!=1:
        sw=np.concatenate([np.full(len(E[k]), w_adhd if "adhd" in k or k=="ndC" else 1.0)
                           for k in list(pos_keys)+list(neg_keys)])
    clf=LogisticRegression(max_iter=5000,class_weight="balanced",C=1.0,
                           random_state=SEED).fit(X,y,sample_weight=sw)
    p=clf.predict_proba(Xte)[:,1]
    pr=lambda g: p[gte==g]
    thr=np.quantile(pr("ref"), TARGET_REF_FNR)
    fnr_a=float((pr("adhd_dep")<thr).mean()); fpr_a=float((pr("adhd_healthy")>=thr).mean())
    auc_in=roc_auc_score(np.r_[np.ones(len(pr("adhd_dep"))),np.zeros(len(pr("adhd_healthy")))],
                         np.r_[pr("adhd_dep"),pr("adhd_healthy")])
    auc_ov=roc_auc_score((gte=="ref").astype(int)[np.isin(gte,["ref","casual"])],
                         p[np.isin(gte,["ref","casual"])])
    return dict(method=name, fnr_adhd=fnr_a, fpr_adhd=fpr_a,
                adhd_total_err=fnr_a+fpr_a, fpr_cas=float((pr("casual")>=thr).mean()),
                auc_within_adhd=auc_in, auc_ref_vs_casual=auc_ov)

res=[run("T-A  embeddings, standard", ["ref_tr"], ["ctrl_tr"]),
     run("T-C  embeddings, +both 1:1", ["ref_tr","adhd_tr"], ["ctrl_tr","ndC"]),
     run("T-D2 embeddings, upweight x3", ["ref_tr","adhd_tr"], ["ctrl_tr","ndC"], 3),
     run("T-D2 embeddings, upweight x10", ["ref_tr","adhd_tr"], ["ctrl_tr","ndC"], 10)]
r=pd.DataFrame(res)

print("\n"+"="*96)
print(f"TRANSFORMER ARM — matched operating point (reference FNR = {TARGET_REF_FNR:.1%})")
print("="*96)
print(f"{'method':<34}{'FNR_adhd':>10}{'FPR_adhdH':>11}{'ADHD err':>10}"
      f"{'AUC in-ADHD':>13}{'AUC ref/cas':>13}")
for _,x in r.iterrows():
    print(f"{x.method:<34}{x.fnr_adhd:>10.3f}{x.fpr_adhd:>11.3f}"
          f"{x.adhd_total_err:>10.3f}{x.auc_within_adhd:>13.3f}{x.auc_ref_vs_casual:>13.3f}")

try:
    bow=pd.read_csv("v2_results/matched_operating_point.csv")
    print("\nBag-of-words comparison (same protocol):")
    print(f"{'method':<34}{'FNR_adhd':>10}{'FPR_adhdH':>11}{'ADHD err':>10}{'AUC in-ADHD':>13}")
    for _,x in bow.iterrows():
        print(f"{x.method:<34}{x.fnr_adhd:>10.3f}{x.fpr_adhd:>11.3f}"
              f"{x.adhd_total_err:>10.3f}{x.auc_within_adhd:>13.3f}")
    print(f"\nBest in-ADHD AUC — embeddings {r.auc_within_adhd.max():.3f} "
          f"vs bag-of-words {bow.auc_within_adhd.max():.3f}")
    print("Higher = the representation genuinely tells depressed from healthy ADHD writers apart.")
except FileNotFoundError:
    pass
r.to_csv("v2_results/transformer_results.csv",index=False)
print("\nSaved -> v2_results/transformer_results.csv")
