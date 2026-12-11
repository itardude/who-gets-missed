"""
Who Gets Missed? v2 — Stage 1: Build the analysis dataset
==========================================================
Ihsaan Tariq, SCC Honors Program — Advisor: Prof. James Town

Research question (v2):
    Do depression text classifiers trained on standard depression data show
    higher false negative rates on genuine distress expressed by ADHD-community
    members?

This stage turns the three raw Reddit dumps into one clean, labeled CSV:

  group      label  source                          meaning
  ---------  -----  ------------------------------  ----------------------------------------
  dep_ref      1    r/depression + self-report      depressed, reference (non-ADHD) writers
  dep_adhd     1    r/ADHD + depression self-report depressed, ADHD-community writers
  control      0    r/CasualConversation            no self-reported mental-health condition

Method follows RSDD (Yates et al. 2017) and SMHD (Cohan et al. 2018):
  * positives are identified by high-precision self-reported diagnosis /
    self-report sentence patterns, with negation, hedging, and family guards
  * the sentence(s) that triggered the label are REMOVED from the text
  * all condition-identifying vocabulary (depress*, adhd, diagnos*, drug names)
    is MASKED uniformly in every post, so a classifier cannot win by
    keyword-matching the diagnosis itself.

Run:  python v2_build_dataset.py
Out:  v2_dataset.csv, v2_audit_samples.csv, v2_build_log.txt
"""

import json
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
SEED = 42

FILES = {
    "adhd": ROOT / "r_ADHD_posts.jsonl",
    "depression": ROOT / "r_depression_posts.jsonl",
    "casual": ROOT / "r_CasualConversation_posts.jsonl",
}

MIN_WORDS = 50          # after sentence removal + masking
MIN_SENTS = 3
MAX_POSTS_PER_POS_AUTHOR = 3   # cap heavy posters in the positive groups
CONTROL_POOL_SIZE = 25000      # 1 post per author

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(str(msg))


# --------------------------------------------------------------------------
# Text cleaning + sentence handling
# --------------------------------------------------------------------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
ENTITY_RE = re.compile(r"&(?:amp|gt|lt|nbsp|#x200b);", re.I)
WS_RE = re.compile(r"\s+")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
WORD_RE = re.compile(r"[a-z']+")


def clean_text(t: str) -> str:
    t = ENTITY_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = t.replace("\r", "\n")
    return t


def split_sentences(t: str):
    return [s.strip() for s in SENT_SPLIT.split(t) if s.strip()]


# --------------------------------------------------------------------------
# Self-report label patterns (applied to lowercased sentences)
# --------------------------------------------------------------------------
DEP = r"depres\w*"
# full pattern used inside self-report templates ("i have add" is unambiguous
# there); ADHD_MENTION is the safe pattern for bare substring checks, since
# "a.?d.?d" alone would also match the common verb "add"
ADHD = r"(?:adhd|a\.?d\.?d\b|attention[- ]deficit\w*)"
ADHD_MENTION = r"\badhd\b|a\.d\.d\b|attention[- ]deficit"

def diag_patterns(cond):
    return [
        re.compile(r"diagnos\w*[^.]{0,60}?" + cond),
        re.compile(cond + r"[^.]{0,40}?diagnos\w*"),
    ]

def self_patterns(cond, adjective):
    pats = [
        re.compile(
            r"\bi\s+(?:also\s+)?(?:have|had|suffer(?:ed)?\s+from|struggl\w+\s+with|"
            r"deal(?:ing|t)?\s+with|battl\w+|liv\w+\s+with)\s+(?:\w+\s+){0,3}?" + cond
        ),
        re.compile(r"\bmy\s+(?:\w+\s+){0,2}?" + cond),
    ]
    if adjective:
        pats += [
            re.compile(r"\bi\s*'?\s*m\s+(?:\w+\s+){0,2}?" + adjective + r"\b"),
            re.compile(r"\bi\s+am\s+(?:\w+\s+){0,2}?" + adjective + r"\b"),
            re.compile(r"\bi\s*'?\s*ve\s+been\s+(?:\w+\s+){0,2}?" + adjective + r"\b"),
        ]
    return pats

DIAG_DEP = diag_patterns(DEP)
SELF_DEP = self_patterns(DEP, r"depressed")
DIAG_ADHD = diag_patterns(ADHD)
SELF_ADHD = self_patterns(ADHD, None)

FIRST_PERSON = re.compile(r"\b(?:i|me|my|i'm|ive|i've)\b")
NEGATION = re.compile(
    r"\b(?:never|not|no|don'?t|doesn'?t|didn'?t|wasn'?t|isn'?t|haven'?t|hadn'?t|"
    r"won'?t|can'?t|without|undiagnosed|self[- ]diagnos\w*)\b"
)
HEDGE = re.compile(
    r"\b(?:think|thought|maybe|might|perhaps|possibly|probably|wonder\w*|"
    r"suspect\w*|guess\w*|not\s+sure|feel\s+like|could\s+be|am\s+i|if\s+i)\b"
)
OTHER_PERSON = re.compile(
    r"\b(?:mom|mum|mother|dad|father|brother|sister|friend|boyfriend|girlfriend|"
    r"\bbf\b|\bgf\b|wife|husband|partner|son|daughter|ex|roommate|cousin|aunt|"
    r"uncle|grandma|grandpa|grandmother|grandfather|coworker|colleague|"
    r"boss|teacher|neighbor)\b"
)


def sentence_label(sent_lower, diag_pats, self_pats):
    """Return 'diag', 'self', or None for one lowercased sentence."""
    if OTHER_PERSON.search(sent_lower) or NEGATION.search(sent_lower):
        return None
    if any(p.search(sent_lower) for p in diag_pats):
        # diagnosis statements must be about the writer
        if FIRST_PERSON.search(sent_lower):
            return "diag"
    if HEDGE.search(sent_lower):
        return None
    if any(p.search(sent_lower) for p in self_pats):
        return "self"
    return None


def label_post(text):
    """
    Scan sentences; return (dep_tier, adhd_selfreport, kept_sentences, matched_sents).

    dep_tier: 'diag' > 'self' > None. Any sentence that triggered a label, and
    any sentence mentioning diagnos*, is dropped from kept_sentences (SMHD-style
    removal of the label source).
    """
    sents = split_sentences(text)
    dep_tier = None
    adhd_flag = False
    kept, matched = [], []
    for s in sents:
        sl = s.lower()
        drop = False
        if "diagnos" in sl:
            drop = True  # remove all diagnosis talk regardless of condition
        d = sentence_label(sl, DIAG_DEP, SELF_DEP) if "depres" in sl else None
        a = (
            sentence_label(sl, DIAG_ADHD, SELF_ADHD)
            if re.search(ADHD, sl)
            else None
        )
        if d:
            dep_tier = "diag" if (d == "diag" or dep_tier == "diag") else "self"
            drop = True
        if a:
            adhd_flag = True
            drop = True
        if drop:
            matched.append(s)
        else:
            kept.append(s)
    return dep_tier, adhd_flag, kept, matched


# --------------------------------------------------------------------------
# Condition-term masking (applied uniformly to every post that is kept)
# --------------------------------------------------------------------------
MASK_RE = re.compile(
    r"\b(?:"
    r"depres\w*|adhd|a\.d\.d\.?|attention[- ]deficit\w*|hyperactiv\w*|"
    r"mdd|dysthymia|diagnos\w*|antidepres\w*|anti-depres\w*|ssris?|snris?|"
    r"adderall|ritalin|vyvanse|concerta|strattera|elvanse|dexedrine|"
    r"methylphenidate|amphetamines?|lisdexamfetamine|atomoxetine|"
    r"prozac|zoloft|lexapro|celexa|paxil|wellbutrin|bupropion|sertraline|"
    r"fluoxetine|escitalopram|citalopram|venlafaxine|effexor|duloxetine|"
    r"cymbalta|mirtazapine|trazodone"
    r")\b",
    re.I,
)


def mask_terms(t: str) -> str:
    return WS_RE.sub(" ", MASK_RE.sub(" ", t)).strip()


# --------------------------------------------------------------------------
# Linguistic style features (computed on the final masked text)
# --------------------------------------------------------------------------
HEDGING_WORDS = {
    "maybe", "perhaps", "kind", "sort", "guess", "think", "suppose", "idk",
    "lol", "probably", "might", "like", "just", "basically", "literally",
    "whatever", "anyway", "stuff", "things", "kinda", "sorta",
}
SELF_WORDS = {"i", "me", "my", "myself", "i'm", "i've", "i'd"}


def extract_features(text):
    words = WORD_RE.findall(text.lower())
    sents = split_sentences(text)
    if len(words) < MIN_WORDS or len(sents) < MIN_SENTS:
        return None
    n_w, n_s = len(words), len(sents)
    return {
        "word_count": n_w,
        "sent_count": n_s,
        "ttr": len(set(words)) / n_w,
        "avg_sent_len": n_w / n_s,
        "avg_word_len": sum(len(w) for w in words) / n_w,
        "hedging_rate": sum(w in HEDGING_WORDS for w in words) / n_w,
        "parenthetical_rate": len(re.findall(r"\(.*?\)", text)) / n_s,
        "self_ref_rate": sum(w in SELF_WORDS for w in words) / n_w,
        "question_rate": text.count("?") / n_s,
        "exclam_rate": text.count("!") / n_s,
    }


# --------------------------------------------------------------------------
# Streaming JSONL reader
# --------------------------------------------------------------------------
def stream_posts(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                p = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = p.get("selftext") or ""
            author = p.get("author") or ""
            if (
                len(text) < 200
                or text in ("[removed]", "[deleted]")
                or author in ("", "[deleted]", "AutoModerator")
            ):
                continue
            title = p.get("title") or ""
            yield {
                "id": p.get("id", ""),
                "author": author,
                "created_utc": p.get("created_utc", 0),
                "subreddit": p.get("subreddit", ""),
                "text": clean_text((title + ". " + text) if title else text),
            }


def build_group(source_key, want_dep_selfreport):
    """
    Scan one dump. If want_dep_selfreport, keep only posts whose author
    self-reports depression (tier diag/self); otherwise keep everything that
    does NOT touch depression/adhd/diagnosis vocabulary (clean controls).
    """
    rows, n_seen = [], 0
    t0 = time.time()
    for post in stream_posts(FILES[source_key]):
        n_seen += 1
        low = post["text"].lower()
        if want_dep_selfreport:
            if "depres" not in low:
                continue
            dep_tier, adhd_flag, kept, matched = label_post(post["text"])
            if dep_tier is None:
                continue
            masked = mask_terms(" ".join(kept))
            feats = extract_features(masked)
            if feats is None:
                continue
            rows.append(
                {
                    **{k: post[k] for k in ("id", "author", "created_utc", "subreddit")},
                    "tier": dep_tier,
                    "adhd_selfreport": adhd_flag,
                    "text": masked,
                    "matched_sents": " || ".join(matched)[:600],
                    **feats,
                }
            )
        else:
            if "depres" in low or "diagnos" in low or re.search(ADHD_MENTION, low):
                continue
            masked = mask_terms(post["text"])
            feats = extract_features(masked)
            if feats is None:
                continue
            rows.append(
                {
                    **{k: post[k] for k in ("id", "author", "created_utc", "subreddit")},
                    "tier": "",
                    "adhd_selfreport": False,
                    "text": masked,
                    "matched_sents": "",
                    **feats,
                }
            )
    log(f"  {source_key}: scanned {n_seen} usable posts -> kept {len(rows)} "
        f"({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


def cap_per_author(df, cap, seed=SEED):
    return (
        df.sample(frac=1.0, random_state=seed)
        .groupby("author", sort=False)
        .head(cap)
        .reset_index(drop=True)
    )


def main():
    random.seed(SEED)
    log("=" * 70)
    log("STAGE 1 — building v2 dataset (RSDD/SMHD-style self-report labels)")
    log("=" * 70)

    # ---- positives -------------------------------------------------------
    log("\nScanning r/depression for depression self-reports ...")
    dep = build_group("depression", want_dep_selfreport=True)
    log("\nScanning r/ADHD for comorbid depression self-reports ...")
    adhd = build_group("adhd", want_dep_selfreport=True)

    # authors seen anywhere in the r/ADHD dump (for reference-group exclusion)
    log("\nCollecting r/ADHD author set for cross-membership exclusion ...")
    adhd_authors = set()
    with open(FILES["adhd"], "r", encoding="utf-8") as f:
        for line in f:
            m = re.search(r'"author":"([^"]+)"', line)
            if m:
                adhd_authors.add(m.group(1))
    log(f"  r/ADHD distinct authors: {len(adhd_authors)}")

    n0 = len(dep)
    dep = dep[~dep["author"].isin(adhd_authors)]
    log(f"  dep_ref: removed {n0 - len(dep)} posts by authors who also post in r/ADHD")
    # reference group must not discuss ADHD at all
    n0 = len(dep)
    dep = dep[~dep["adhd_selfreport"]]
    dep = dep[~dep["text"].str.lower().str.contains(ADHD_MENTION, regex=True)]
    log(f"  dep_ref: removed {n0 - len(dep)} posts mentioning ADHD")

    dep = cap_per_author(dep, MAX_POSTS_PER_POS_AUTHOR)
    adhd = cap_per_author(adhd, MAX_POSTS_PER_POS_AUTHOR)
    dep["group"], dep["label"] = "dep_ref", 1
    adhd["group"], adhd["label"] = "dep_adhd", 1

    # ---- controls --------------------------------------------------------
    log("\nScanning r/CasualConversation for clean controls ...")
    ctrl = build_group("casual", want_dep_selfreport=False)
    mh_authors = adhd_authors | set(dep["author"])
    n0 = len(ctrl)
    ctrl = ctrl[~ctrl["author"].isin(mh_authors)]
    log(f"  control: removed {n0 - len(ctrl)} posts by mental-health-subreddit authors")
    ctrl = cap_per_author(ctrl, 1)
    if len(ctrl) > CONTROL_POOL_SIZE:
        ctrl = ctrl.sample(n=CONTROL_POOL_SIZE, random_state=SEED)
    ctrl["group"], ctrl["label"] = "control", 0

    # ---- combine + save --------------------------------------------------
    full = pd.concat([dep, adhd, ctrl], ignore_index=True)
    out = ROOT / "v2_dataset.csv"
    full.to_csv(out, index=False)

    log("\n" + "=" * 70)
    log("DATASET SUMMARY")
    log("=" * 70)
    log(full.groupby("group").agg(
        posts=("id", "count"),
        authors=("author", "nunique"),
        median_words=("word_count", "median"),
    ).to_string())
    log("\nPositive tier breakdown:")
    log(full[full.label == 1].groupby(["group", "tier"]).size().to_string())
    log(f"\nSaved -> {out}")

    # ---- audit samples for manual precision check -------------------------
    audit = pd.concat([
        dep.sample(n=min(30, len(dep)), random_state=SEED),
        adhd.sample(n=min(30, len(adhd)), random_state=SEED),
    ])[["group", "tier", "id", "matched_sents"]]
    audit.to_csv(ROOT / "v2_audit_samples.csv", index=False)
    log("Saved -> v2_audit_samples.csv (label precision spot-check)")

    (ROOT / "v2_build_log.txt").write_text("\n".join(log_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
