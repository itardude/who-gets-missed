"""
How many r/ADHD posters actually self-report ADHD?
===================================================
Group membership is currently defined by the subreddit alone: if a post came from
r/ADHD, its author is treated as ADHD-community. That is a proxy, and the obvious
objection is that posting in r/ADHD does not confirm anyone has ADHD.

This applies the SMHD-style self-report process to the ADHD condition itself —
the same patterns and the same three guards (negation, hedging, third-party) used
for depression — and reports how much data survives at each strictness tier:

    diag       explicit first-person diagnosis   "I was diagnosed with ADHD"
    self       unhedged first-person self-report "my ADHD", "I have ADHD"
    community  posted in r/ADHD, never says so

Crossed with depression status, this gives the sample sizes available if group
membership were tightened from "posts in r/ADHD" to "says they have ADHD".

Note: label_post() in the build script collapses ADHD evidence to a boolean, so
the tier is recomputed here rather than read from v2_dataset.csv.
"""
import re
import numpy as np, pandas as pd
import v2_build_dataset as B

SEED = 42

def adhd_tier(text):
    """Strongest ADHD self-report tier in this post: 'diag' > 'self' > None."""
    best = None
    for s in B.split_sentences(text):
        sl = s.lower()
        if not re.search(B.ADHD, sl):
            continue
        t = B.sentence_label(sl, B.DIAG_ADHD, B.SELF_ADHD)
        if t == "diag":
            return "diag"
        if t == "self":
            best = "self"
    return best

rows = []
print("Streaming r/ADHD archive ...", flush=True)
for i, p in enumerate(B.stream_posts(B.FILES["adhd"])):
    if i and i % 25000 == 0:
        print(f"  {i:,} posts scanned, {len(rows):,} kept", flush=True)
    raw = p["text"]
    dep_t, _, kept, _ = B.label_post(raw)          # depression tier + label removal
    a_t = adhd_tier(raw)                            # ADHD tier, on the RAW text
    masked = B.mask_terms(" ".join(kept))
    if not B.extract_features(masked):              # same quality bar as the pipeline
        continue
    rows.append({"author": p["author"], "dep_tier": dep_t or "none",
                 "adhd_tier": a_t or "community"})

df = pd.DataFrame(rows)
df["depressed"] = df.dep_tier.ne("none")
print(f"\nposts passing the quality filter: {len(df):,}"
      f"   unique authors: {df.author.nunique():,}\n")

# ---------------------------------------------------------------- post counts
ORDER = ["diag", "self", "community"]
ct = (pd.crosstab(df.adhd_tier, df.depressed)
        .reindex(ORDER).fillna(0).astype(int)
        .rename(columns={False: "healthy", True: "depressed"}))
ct["total"] = ct.sum(axis=1)
print("=" * 74)
print("POSTS by ADHD self-report tier")
print("=" * 74)
print(ct.to_string())
print(f"\nshare of r/ADHD posts with ANY first-person ADHD self-report: "
      f"{(df.adhd_tier != 'community').mean():.1%}")

# -------------------------------------------------------------- author counts
au = (df.groupby("adhd_tier").author.nunique().reindex(ORDER).fillna(0).astype(int))
print("\nunique authors per tier:")
print(au.to_string())

# ------------------------------------------- what survives if we tighten group
print("\n" + "=" * 74)
print("IF GROUP MEMBERSHIP REQUIRED SELF-REPORT")
print("=" * 74)
dep = df[df.depressed]
print(f"{'definition':<42}{'dep posts':>11}{'authors':>10}{'~test half':>12}")
for name, mask in [
    ("current: posted in r/ADHD",            dep.index == dep.index),
    ("stricter: says they have ADHD",        dep.adhd_tier.isin(["diag", "self"])),
    ("strictest: explicit ADHD diagnosis",   dep.adhd_tier.eq("diag")),
]:
    d = dep[mask]
    print(f"{name:<42}{len(d):>11,}{d.author.nunique():>10,}{len(d)//2:>12,}")

heal = df[~df.depressed]
print(f"\nhealthy r/ADHD pool, same tiers:")
for name, mask in [
    ("current: posted in r/ADHD",            heal.index == heal.index),
    ("stricter: says they have ADHD",        heal.adhd_tier.isin(["diag", "self"])),
    ("strictest: explicit ADHD diagnosis",   heal.adhd_tier.eq("diag")),
]:
    h = heal[mask]
    print(f"  {name:<40}{len(h):>11,}{h.author.nunique():>10,}")

df.to_csv("v2_results/adhd_selfreport_audit.csv", index=False)
print("\nSaved -> v2_results/adhd_selfreport_audit.csv")
