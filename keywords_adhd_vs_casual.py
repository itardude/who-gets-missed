"""
Step 1 — ADHD-community vs. casual writers: which words differ?
================================================================
Ihsaan Tariq, SCC Honors Program — Advisor: Prof. James Town

Groups come from the SOURCE SUBREDDIT, never from the text (rule 2):

    adhd    a post in r/ADHD
    casual  a post in r/CasualConversation by someone who never posts in
            r/ADHD or r/depression  (the "neurotypical" proxy)

Casual posts are NOT filtered by what they say. Dropping casual posts that
mention ADHD/depression would push those very words into the ADHD keyword list
by construction. The exclusion is by author only, and the leftover
contamination (casual posts that still mention ADHD) is reported.

Non-English posts are dropped from both groups (same rule for each).

Author hygiene: one random post per author, then both groups downsampled to
the same size, so prolific posters don't dominate either vocabulary.

Keyword method: log-odds ratio with an informative Dirichlet prior
(Monroe, Colaresi & Quinn 2008, "Fightin' Words"). Each word gets a z-score:
large positive = characteristic of r/ADHD, large negative = of the casual group.
Rare words are shrunk toward zero, so the list isn't topped by typos.

Words are tagged as one of three kinds and ranked within each:
    condition  matched by the v2 mask (adhd, diagnos*, drug names ...),
               which never reach the depression classifier
    function   pronouns, articles, auxiliaries, hedges: writing STYLE
    content    everything else: TOPIC

"Classify" step: logistic regression telling adhd from casual on held-out
authors, using (a) all words, (b) masked words, (c) function words only.
(c) asks how far the groups differ in style alone, apart from topic.

Run:  python -u keywords_adhd_vs_casual.py
Out:  keyword_results/keywords.csv, keyword_results/classifier.csv,
      keyword_results/run_output.txt
"""
import re
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

import v2_build_dataset as B

SEED = 42
OUT = B.ROOT / "keyword_results"
MIN_POSTS = 50      # a word must appear in this many posts (both groups) to be ranked
MIN_ENGLISH = 0.25  # share of tokens that are English function words; normal English
                    # prose sits near 0.45. Catches the ~0.7% of r/CasualConversation
                    # posts written in Spanish etc.
TOP_K = 25

FUNCTION_WORDS = set("""
i me my mine myself we us our ours ourselves you your yours yourself they them
their theirs themselves he him his himself she her hers herself it its itself
a an the this that these those some any each every all both either neither no
another such
about above across after against along among around at before behind below
between beyond by down during except for from in inside into near of off on
onto out outside over past since through to toward towards under until up upon
with within without like
and but or nor so yet because although though while whereas if unless whether
than as
am is are was were be been being have has had having do does did doing will
would shall should can could may might must
not never just really very too also even still only already always often
sometimes again ever maybe perhaps probably actually basically literally pretty
quite rather much more most less least many few lot kinda sorta
what when where which who whom whose why how there here then now
i'm i've i'll i'd you're you've you'll you'd it's that's there's don't doesn't
didn't can't couldn't won't wouldn't isn't wasn't aren't haven't hasn't
""".split())

out_lines = []


def log(msg=""):
    print(msg, flush=True)
    out_lines.append(str(msg))


APOS = str.maketrans({"’": "'", "‘": "'"})


def tokens(text):
    """Lowercase words; curly apostrophes normalised; single letters except i/a dropped."""
    words = (w.strip("'") for w in B.WORD_RE.findall(text.lower().translate(APOS)))
    return [w for w in words if len(w) > 1 or w in ("i", "a")]


def english_share(text):
    w = tokens(text)
    return sum(t in FUNCTION_WORDS for t in w) / max(len(w), 1)


def authors_in(path):
    """Every author who appears anywhere in a dump (fast regex, no JSON parse)."""
    found = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = re.search(r'"author":"([^"]+)"', line)
            if m:
                found.add(m.group(1))
    return found


def load(key, exclude_authors):
    t0 = time.time()
    rows = [{"author": p["author"], "text": p["text"]}
            for p in B.stream_posts(B.FILES[key])
            if p["author"] not in exclude_authors]
    df = pd.DataFrame(rows)
    english = df.text.map(english_share) >= MIN_ENGLISH
    log(f"  {key}: dropped {(~english).sum():,} non-English posts")
    df = df[english]
    one = df.sample(frac=1.0, random_state=SEED).groupby("author").head(1)
    log(f"  {key}: {len(df):,} usable posts -> {len(one):,} after 1 post/author "
        f"({time.time() - t0:.0f}s)")
    return one.reset_index(drop=True)


def word_kind(w):
    if B.MASK_RE.fullmatch(w):
        return "condition"
    return "function" if w in FUNCTION_WORDS else "content"


def log_odds_z(count_a, count_b):
    """Monroe et al. (2008) z-scores, prior = pooled counts of both groups."""
    prior = count_a + count_b
    na, nb, a0 = count_a.sum(), count_b.sum(), prior.sum()
    la = np.log((count_a + prior) / (na + a0 - count_a - prior))
    lb = np.log((count_b + prior) / (nb + a0 - count_b - prior))
    var = 1.0 / (count_a + prior) + 1.0 / (count_b + prior)
    return (la - lb) / np.sqrt(var)


def show(df, title, k=TOP_K):
    log("\n" + "=" * 78)
    log(title)
    log("=" * 78)
    a, c = df.head(k).reset_index(drop=True), df.tail(k)[::-1].reset_index(drop=True)
    log(f"{'r/ADHD-leaning':<16}{'z':>6}{'ADHD':>7}{'cas':>7}    "
        f"{'casual-leaning':<16}{'z':>6}{'ADHD':>7}{'cas':>7}")
    for i in range(k):
        x, y = a.loc[i], c.loc[i]
        log(f"{x.word:<16}{x.z:>6.0f}{x.adhd_per1k:>7.2f}{x.casual_per1k:>7.2f}    "
            f"{y.word:<16}{y.z:>6.0f}{y.adhd_per1k:>7.2f}{y.casual_per1k:>7.2f}")


def main():
    OUT.mkdir(exist_ok=True)
    log("=" * 78)
    log("STEP 1 — top keywords, r/ADHD vs r/CasualConversation")
    log("=" * 78)

    # ---- groups --------------------------------------------------------------
    log("\nCollecting r/ADHD and r/depression author sets ...")
    mh_authors = authors_in(B.FILES["adhd"]) | authors_in(B.FILES["depression"])
    log(f"  authors to exclude from the casual group: {len(mh_authors):,}")

    log("\nLoading posts ...")
    adhd = load("adhd", set())
    casual = load("casual", mh_authors)
    n = min(len(adhd), len(casual))
    adhd = adhd.sample(n=n, random_state=SEED).reset_index(drop=True)
    casual = casual.sample(n=n, random_state=SEED).reset_index(drop=True)
    log(f"  balanced: {n:,} posts per group, each from a different author")

    adhd_len = adhd.text.map(lambda t: len(tokens(t)))
    cas_len = casual.text.map(lambda t: len(tokens(t)))
    mention = casual.text.str.lower().str.contains(B.ADHD_MENTION, regex=True)
    log(f"  median words/post: ADHD {adhd_len.median():.0f}, casual {cas_len.median():.0f}")
    log(f"  casual posts that still mention ADHD: {mention.sum():,} ({mention.mean():.2%})")

    # ---- counts --------------------------------------------------------------
    log("\nCounting words ...")
    cv = CountVectorizer(tokenizer=tokens, lowercase=False, token_pattern=None, min_df=5)
    X = cv.fit_transform(pd.concat([adhd.text, casual.text], ignore_index=True)).tocsr()
    y = np.r_[np.ones(n), np.zeros(n)]
    vocab = cv.get_feature_names_out()
    Xa, Xc = X[:n], X[n:]
    

    kw = pd.DataFrame({
        "word": vocab,
        "adhd_count": np.asarray(Xa.sum(0)).ravel(),
        "casual_count": np.asarray(Xc.sum(0)).ravel(),
        "adhd_posts": np.asarray((Xa > 0).sum(0)).ravel(),
        "casual_posts": np.asarray((Xc > 0).sum(0)).ravel(),
    })
    kw["z"] = log_odds_z(kw.adhd_count.to_numpy(float), kw.casual_count.to_numpy(float))
    # z is a per-word rate, so display rates too. % of posts would mislead:
    # longer posts contain more words of every kind, and r/ADHD posts are longer
    kw["adhd_per1k"] = 1000 * kw.adhd_count / kw.adhd_count.sum()
    kw["casual_per1k"] = 1000 * kw.casual_count / kw.casual_count.sum()
    kw["adhd_pct"] = 100 * kw.adhd_posts / n          # % of posts containing the word
    kw["casual_pct"] = 100 * kw.casual_posts / n
    kw["kind"] = kw.word.map(word_kind)
    kw = (kw[kw.adhd_posts + kw.casual_posts >= MIN_POSTS]
          .sort_values("z", ascending=False).reset_index(drop=True))
    kw.to_csv(OUT / "keywords.csv", index=False)
    log(f"  vocabulary ranked: {len(kw):,} words (in >= {MIN_POSTS} posts)")

    show(kw, "A. ALL WORDS  (ADHD / cas = uses per 1,000 words)")
    show(kw[kw.kind == "content"],
         "B. CONTENT WORDS ONLY — condition/drug terms and function words removed")
    show(kw[kw.kind == "function"], "C. FUNCTION WORDS ONLY — writing style", k=15)

    log("\nTop-100 ADHD-leaning words by kind:")
    log(kw.head(100).kind.value_counts().to_string())
    log("Top-100 casual-leaning words by kind:")
    log(kw.tail(100).kind.value_counts().to_string())

    # ---- classify ------------------------------------------------------------
    # one post per author, so a row split is already an author split (rule 4)
    log("\n" + "=" * 78)
    log("D. CLASSIFY  adhd vs casual — logistic regression, 30% held-out authors")
    log("=" * 78)
    tr, te = train_test_split(np.arange(2 * n), test_size=0.30,
                              stratify=y, random_state=SEED)
    kinds = np.array([word_kind(w) for w in vocab])
    variants = {
        "all words": np.ones(len(vocab), bool),
        "masked (v2 condition terms removed)": kinds != "condition",
        "function words only": kinds == "function",
    }
    rows = []
    for name, cols in variants.items():
        Xv = X[:, np.flatnonzero(cols)]
        tfidf = TfidfTransformer(sublinear_tf=True).fit(Xv[tr])
        clf = LogisticRegression(max_iter=2000, random_state=SEED)
        clf.fit(tfidf.transform(Xv[tr]), y[tr])
        p = clf.predict_proba(tfidf.transform(Xv[te]))[:, 1]
        rows.append({"features": name, "n_features": int(cols.sum()),
                     "accuracy": accuracy_score(y[te], p >= 0.5),
                     "auc": roc_auc_score(y[te], p)})
        log(f"  {name:<38}{cols.sum():>7,} features   "
            f"acc {rows[-1]['accuracy']:.3f}   AUC {rows[-1]['auc']:.3f}")
    pd.DataFrame(rows).to_csv(OUT / "classifier.csv", index=False)

    log(f"\nSaved -> {OUT / 'keywords.csv'}, {OUT / 'classifier.csv'}")
    (OUT / "run_output.txt").write_text("\n".join(out_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
