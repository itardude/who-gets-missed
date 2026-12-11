"""
Who Gets Missed? Linguistic Bias and Threshold Effects
in Mental Health Text Classification
- Ihsaan Tariq, SCC Honors Program
- Advisor: Professor James Town

Complete pipeline — run in VS Code
Update file paths in CONFIGURATION section below
"""
print("Script is starting...")
import sys
print(f"Python version: {sys.version}")

import json
import re
import os
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from scipy import stats
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION — UPDATE THESE PATHS
# ============================================================
ERISK_FOLDER = None  # no longer needed
ERISK_CSV    = r'C:\Users\tariq\OneDrive\Documents\ihsaan\Independent Research\eRisk26-datasets\erisk_depression.csv'
ERISK_FOLDER      = None              # Set to 'erisk_data/' if you have it
                                      # Set to None to skip
ARCTIC_DEPRESSION = 'r_depression_posts.jsonl'
ARCTIC_ADHD       = 'r_ADHD_posts.jsonl'
ARCTIC_CONTROL    = 'r_CasualConversation_posts.jsonl' #None              # Set to 'casualconversation.jsonl' if available
                                      # Set to None to skip

# ============================================================
# STEP 1 — DOWNLOAD NLTK RESOURCES
# ============================================================

print("=" * 60)
print("STEP 1 — Downloading NLTK resources")
print("=" * 60)

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
print("Done\n")

# ============================================================
# STEP 2 — LOAD ERISK DATA (OPTIONAL)
# ============================================================
# ============================================================
# STEP 2 — LOAD ERISK DATA
# ============================================================

print("=" * 60)
print("STEP 2 — Loading eRisk dataset")
print("=" * 60)

df_erisk = None

if ERISK_CSV:
    try:
        df_erisk = pd.read_csv(ERISK_CSV)
        df_erisk['source'] = 'erisk'
        print(f"eRisk loaded: {len(df_erisk)} subjects")
        print(df_erisk['label'].value_counts())
    except Exception as e:
        print(f"Could not load eRisk: {e}")
else:
    print("eRisk skipped")
print()


# ============================================================
# STEP 3 — LOAD r/depression + APPLY RSDD FILTER
# ============================================================

print("=" * 60)
print("STEP 3 — Loading r/depression + applying RSDD filter")
print("=" * 60)

DEPRESSION_TERMS = [
    'depression', 'depresion',
    'depressive disorder',
    'major depressive',
    'mild depressive'
]

DIAGNOSIS_PATTERNS = [
    r'i was diagnosed with.{0,80}(?:' + '|'.join(DEPRESSION_TERMS) + ')',
    r'i have been diagnosed with.{0,80}(?:' + '|'.join(DEPRESSION_TERMS) + ')',
    r'diagnosed me with.{0,80}(?:' + '|'.join(DEPRESSION_TERMS) + ')',
    r'i have (?:' + '|'.join(DEPRESSION_TERMS) + ')',
    r'my (?:' + '|'.join(DEPRESSION_TERMS) + ') diagnosis',
]

NEGATIVE_PATTERNS = [
    r'mother was diagnosed',
    r'father was diagnosed',
    r'sister was diagnosed',
    r'brother was diagnosed',
    r'friend was diagnosed',
    r'she was diagnosed',
    r'he was diagnosed',
    r'my (?:mom|dad|sister|brother|friend|husband|wife|partner)',
]

def is_diagnosed(text):
    t = text.lower()
    has_diagnosis = any(re.search(p, t) for p in DIAGNOSIS_PATTERNS)
    has_negative  = any(re.search(p, t) for p in NEGATIVE_PATTERNS)
    return has_diagnosis and not has_negative

def load_arctic(filepath, min_length=100):
    posts = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                post = json.loads(line)
                text = post.get('selftext', '')
                if (len(text) > min_length and
                        text not in ['[removed]', '[deleted]', '']):
                    posts.append({
                        'text': text,
                        'author': post.get('author', ''),
                        'id': post.get('id', ''),
                        'subreddit': post.get('subreddit', '')
                    })
            except:
                continue
    return posts

depression_raw = load_arctic(ARCTIC_DEPRESSION)
print(f"r/depression posts loaded: {len(depression_raw)}")

diagnosed = [p for p in depression_raw if is_diagnosed(p['text'])]
print(f"After RSDD filter — diagnosed: {len(diagnosed)}")

df_diagnosed = pd.DataFrame(diagnosed)
df_diagnosed['label']  = 1
df_diagnosed['source'] = 'arctic_rsdd'
print()
# === LOOSE FILTER TEST ===
LOOSE_PATTERNS = [
    r'i suffer from.{0,80}(?:depression|depressive disorder|major depressive)',
    r"i've had.{0,80}(?:depression|depressive disorder|major depressive)",
    r'living with.{0,80}(?:depression|depressive disorder|major depressive)',
    r'my depression.{0,80}(is|has|gets|makes)',
]

loose = [
    p for p in depression_raw
    if any(re.search(pat, p['text'].lower()) for pat in LOOSE_PATTERNS)
    and not is_diagnosed(p['text'])
]

print(f"Additional posts from looser filter: {len(loose)}")
print("\nSample posts:")
for p in loose[:3]:
    print(p['text'][:200])
    print("---")
# ============================================================
# STEP 4 — LOAD r/ADHD + BUILD LINGUISTIC PROFILE
# ============================================================

print("=" * 60)
print("STEP 4 — Loading r/ADHD + building linguistic profile")
print("=" * 60)

HEDGING = {
    'maybe','perhaps','kind','sort','guess','think',
    'suppose','idk','lol','probably','might','like',
    'just','basically','literally','whatever','anyway',
    'stuff','things','kinda','sorta'
}

def extract_features(text):
    try:
        tokens = word_tokenize(str(text).lower())
        words  = [t for t in tokens if t.isalpha()]
        sents  = sent_tokenize(str(text))
        if len(words) < 50 or len(sents) < 3:
            return None
        return {
            'ttr': len(set(words)) / len(words),
            'avg_sent_len': len(words) / len(sents),
            'hedging_rate': sum(
                1 for w in words if w in HEDGING
            ) / len(words),
            'parenthetical_rate': len(
                re.findall(r'\(.*?\)', str(text))
            ) / len(sents),
            'self_ref_rate': sum(
                1 for w in words
                if w in {'i', 'me', 'my', 'myself'}
            ) / len(words)
        }
    except:
        return None

adhd_raw = load_arctic(ARCTIC_ADHD)
print(f"r/ADHD posts loaded: {len(adhd_raw)}")

df_adhd = pd.DataFrame(adhd_raw)
print("Extracting ADHD features...")
df_adhd['features'] = df_adhd['text'].apply(extract_features)
df_adhd = df_adhd.dropna(subset=['features'])
adhd_features = pd.json_normalize(df_adhd['features'])

adhd_ttr     = adhd_features['ttr'].mean()
adhd_hedging = adhd_features['hedging_rate'].mean()
adhd_paren   = adhd_features['parenthetical_rate'].mean()

print("\nADHD Linguistic Profile:")
print(f"  TTR threshold:            {adhd_ttr:.4f}")
print(f"  Hedging rate threshold:   {adhd_hedging:.4f}")
print(f"  Parenthetical threshold:  {adhd_paren:.4f}")
print()

# ============================================================
# STEP 5 — OPTIONAL: LOAD r/CasualConversation CONTROL
# ============================================================

print("=" * 60)
print("STEP 5 — Loading control data")
print("=" * 60)

use_arctic_control = False
df_control = None

if ARCTIC_CONTROL:
    try:
        control_raw    = load_arctic(ARCTIC_CONTROL)
        df_control     = pd.DataFrame(control_raw)
        df_control['label']  = 0
        df_control['source'] = 'arctic_control'
        use_arctic_control   = True
        print(f"r/CasualConversation posts loaded: {len(df_control)}")
    except Exception as e:
        print(f"Could not load control file: {e}")
else:
    print("No external control file — will use unfiltered r/depression posts as control")
print()

# ============================================================
# STEP 6 — COMBINE ALL DATASETS
# ============================================================

print("=" * 60)
print("STEP 6 — Combining datasets")
print("=" * 60)

dfs = [df_diagnosed[['text','label','source']]]

if df_erisk is not None:
    dfs.append(df_erisk[['text','label','source']])
    print("Including eRisk data")

if use_arctic_control and df_control is not None:
    # Sample control to balance ratio
    sample_size = min(len(df_diagnosed) * 5, len(df_control))
    df_control = df_control.sample(n=sample_size, random_state=42)
    print(f"Control sampled to: {len(df_control)}")
    dfs.append(df_control[['text','label','source']])
    print("Including Arctic control data")
else:
    # Use unfiltered r/depression posts as control
    unfiltered_posts = [
        p for p in depression_raw if not is_diagnosed(p['text'])
    ]
    df_unfiltered = pd.DataFrame(unfiltered_posts)
    if len(df_unfiltered) > 0:
        sample_n = min(len(df_diagnosed) * 3, len(df_unfiltered))
        df_unfiltered = df_unfiltered.sample(
            n=sample_n, random_state=42
        )
        df_unfiltered['label']  = 0
        df_unfiltered['source'] = 'arctic_undiagnosed'
        dfs.append(df_unfiltered[['text','label','source']])
        print(f"Using unfiltered r/depression as control: {len(df_unfiltered)}")

df_combined = pd.concat(dfs, ignore_index=True)

print("\nCombined dataset:")
print(df_combined['label'].value_counts())
print(df_combined['source'].value_counts())
print()

# ============================================================
# STEP 7 — EXTRACT FEATURES + APPLY ADHD PROXY LABELS
# ============================================================

print("=" * 60)
print("STEP 7 — Extracting features + applying ADHD proxy labels")
print("=" * 60)

print("Extracting features from combined dataset (takes a few minutes)...")
df_combined['features'] = df_combined['text'].apply(extract_features)
df_combined = df_combined.dropna(subset=['features']).copy()
combined_features = pd.json_normalize(df_combined['features'])

def complexity_score(row):
    return (
        row['ttr'] * 0.3 +
        row['hedging_rate'] * 0.3 +
        row['parenthetical_rate'] * 0.2 +
        (row['avg_sent_len'] / 50) * 0.2
    )

df_combined['complexity'] = combined_features.apply(
    complexity_score, axis=1
)
df_combined['complexity_group'] = pd.qcut(
    df_combined['complexity'], q=4,
    labels=['low', 'medium', 'high', 'very_high']
)

def adhd_proxy(row):
    score = 0
    if row['ttr'] > adhd_ttr:     score += 1
    if row['hedging_rate'] > adhd_hedging: score += 1
    if row['parenthetical_rate'] > adhd_paren: score += 1
    return 1 if score >= 2 else 0

df_combined['adhd_style'] = combined_features.apply(adhd_proxy, axis=1)

print(f"ADHD-style posts:   {df_combined['adhd_style'].sum()}")
print(f"Neurotypical posts: {(df_combined['adhd_style']==0).sum()}")
print("\nCross-tab — ADHD style vs Depression label:")
print(pd.crosstab(
    df_combined['adhd_style'],
    df_combined['label'],
    rownames=['ADHD-style'],
    colnames=['Depression']
))
print()
# DEBUG — Check ADHD proxy distribution
print("\n=== DEBUG: ADHD PROXY LABELS ===")
print(f"Total posts: {len(df_combined)}")
print(f"ADHD-style labeled: {df_combined['adhd_style'].sum()}")
print(f"Neurotypical labeled: {(df_combined['adhd_style']==0).sum()}")
print(f"ADHD ratio: {df_combined['adhd_style'].mean():.3f}")

# Check by source
print("\nADHD-style by source:")
print(df_combined.groupby('source')['adhd_style'].mean().round(3))

# Check depression posts specifically
dep_posts = df_combined[df_combined['label']==1]
print(f"\nDepression posts total: {len(dep_posts)}")
print(f"Depression ADHD-style: {dep_posts['adhd_style'].sum()}")
print(f"Depression neurotypical: {(dep_posts['adhd_style']==0).sum()}")

# Check feature thresholds
print(f"\nADHD thresholds used:")
print(f"  TTR:     {adhd_ttr:.4f}")
print(f"  Hedging: {adhd_hedging:.4f}")
print(f"  Paren:   {adhd_paren:.4f}")

# Check actual feature values in depression posts
dep_features = pd.json_normalize(dep_posts['features'].dropna())
print(f"\nDepression post feature means:")
print(f"  TTR:     {dep_features['ttr'].mean():.4f}")
print(f"  Hedging: {dep_features['hedging_rate'].mean():.4f}")
print(f"  Paren:   {dep_features['parenthetical_rate'].mean():.4f}")
# ============================================================
# STEP 8 — PREPROCESS TEXT
# ============================================================

print("=" * 60)
print("STEP 8 — Preprocessing text")
print("=" * 60)

stop_words  = set(stopwords.words('english'))
lemmatizer  = WordNetLemmatizer()

def preprocess(text):
    tokens = word_tokenize(str(text).lower())
    return ' '.join([
        lemmatizer.lemmatize(t)
        for t in tokens
        if t.isalpha() and t not in stop_words
    ])

print("Preprocessing text (takes a few minutes)...")
df_combined['processed'] = df_combined['text'].apply(preprocess)
print("Done\n")

# ============================================================
# STEP 9 — TRAIN CLASSIFIER
# ============================================================

print("=" * 60)
print("STEP 9 — Training classifier")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    df_combined['processed'],
    df_combined['label'],
    test_size=0.2,
    random_state=42,
    stratify=df_combined['label']
)

test_df = df_combined.loc[X_test.index].copy()

vec  = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_tr = vec.fit_transform(X_train)
X_te = vec.transform(X_test)

clf = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',
    random_state=42
)
clf.fit(X_tr, y_train)

y_pred = clf.predict(X_te)
y_prob = clf.predict_proba(X_te)[:, 1]
test_df['pred'] = y_pred
test_df['prob'] = y_prob

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# DEBUG — Check ADHD proxy distribution
print("\n=== DEBUG: ADHD PROXY LABELS ===")
print(f"Total posts: {len(df_combined)}")
print(f"ADHD-style labeled: {df_combined['adhd_style'].sum()}")
print(f"Neurotypical labeled: {(df_combined['adhd_style']==0).sum()}")
print(f"ADHD ratio: {df_combined['adhd_style'].mean():.3f}")

# Check by source
print("\nADHD-style by source:")
print(df_combined.groupby('source')['adhd_style'].mean().round(3))

# Check depression posts specifically
dep_posts = df_combined[df_combined['label']==1]
print(f"\nDepression posts total: {len(dep_posts)}")
print(f"Depression ADHD-style: {dep_posts['adhd_style'].sum()}")
print(f"Depression neurotypical: {(dep_posts['adhd_style']==0).sum()}")

# Check feature thresholds
print(f"\nADHD thresholds used:")
print(f"  TTR:     {adhd_ttr:.4f}")
print(f"  Hedging: {adhd_hedging:.4f}")
print(f"  Paren:   {adhd_paren:.4f}")

# Check actual feature values in depression posts
dep_features = pd.json_normalize(dep_posts['features'].dropna())
print(f"\nDepression post feature means:")
print(f"  TTR:     {dep_features['ttr'].mean():.4f}")
print(f"  Hedging: {dep_features['hedging_rate'].mean():.4f}")
print(f"  Paren:   {dep_features['parenthetical_rate'].mean():.4f}")
# ============================================================
# STEP 10 — CORE FINDING: FNR COMPARISON
# ============================================================

print("=" * 60)
print("STEP 10 — Core Finding: False Negative Rate Comparison")
print("=" * 60)

def fnr(subdf):
    pos = subdf[subdf['label'] == 1]
    if len(pos) == 0:
        return None
    return len(pos[pos['pred'] == 0]) / len(pos)

adhd_test  = test_df[test_df['adhd_style'] == 1]
neuro_test = test_df[test_df['adhd_style'] == 0]

adhd_fnr  = fnr(adhd_test)
neuro_fnr = fnr(neuro_test)

n_adhd_dep  = len(adhd_test[adhd_test['label']==1])
n_neuro_dep = len(neuro_test[neuro_test['label']==1])

print(f"\nADHD-style depression posts in test:   {n_adhd_dep}")
print(f"Neurotypical depression posts in test:  {n_neuro_dep}")

if adhd_fnr is not None:
    print(f"\nADHD-style FNR:    {adhd_fnr:.3f}")
else:
    print("\nADHD-style FNR:    N/A (no subjects)")

if neuro_fnr is not None:
    print(f"Neurotypical FNR:  {neuro_fnr:.3f}")
else:
    print("Neurotypical FNR:  N/A")

if adhd_fnr is not None and neuro_fnr is not None:
    print(f"Disparity:         {adhd_fnr - neuro_fnr:.3f}")

print("\nFNR by complexity group:")
for group in ['low', 'medium', 'high', 'very_high']:
    subset = test_df[test_df['complexity_group'] == group]
    result = fnr(subset)
    if result is not None:
        print(f"  {group}: {result:.3f}")
    else:
        print(f"  {group}: N/A")


# After Step 10 add this:
print("\n=== DETAILED RESULTS ===")
print(f"Test set size: {len(test_df)}")
print(f"Depression in test: {(test_df['label']==1).sum()}")
print(f"Control in test: {(test_df['label']==0).sum()}")

adhd_dep  = test_df[(test_df['adhd_style']==1) & (test_df['label']==1)]
neuro_dep = test_df[(test_df['adhd_style']==0) & (test_df['label']==1)]

print(f"ADHD-style depression: {len(adhd_dep)}")
print(f"Neurotypical depression: {len(neuro_dep)}")
print(f"\nADHD-style FNR:    {adhd_fnr}")
print(f"Neurotypical FNR:  {neuro_fnr}")
if adhd_fnr and neuro_fnr:
    print(f"Disparity:         {adhd_fnr - neuro_fnr:.3f}")
print("\n=== DETAILED RESULTS ===")
print(f"Test set size: {len(test_df)}")
print(f"Depression in test: {(test_df['label']==1).sum()}")
print(f"Control in test: {(test_df['label']==0).sum()}")
#print(f"ADHD-style depression: {len(adhd_pos)}")
#print(f"Neurotypical depression: {len(neuro_pos)}")
print(f"\nADHD-style FNR: {adhd_fnr}")
print(f"Neurotypical FNR: {neuro_fnr}")
# ============================================================
# STEP 11 — STATISTICAL SIGNIFICANCE
# ============================================================

print("\n" + "=" * 60)
print("STEP 11 — Statistical Significance")
print("=" * 60)

adhd_pos  = test_df[(test_df['adhd_style']==1) & (test_df['label']==1)]
neuro_pos = test_df[(test_df['adhd_style']==0) & (test_df['label']==1)]

if len(adhd_pos) > 0 and len(neuro_pos) > 0:
    contingency = [
        [len(adhd_pos[adhd_pos['pred']==0]),
         len(adhd_pos[adhd_pos['pred']==1])],
        [len(neuro_pos[neuro_pos['pred']==0]),
         len(neuro_pos[neuro_pos['pred']==1])]
    ]
    chi2, p, _, _ = stats.chi2_contingency(contingency)
    print(f"\nChi-squared: {chi2:.4f}")
    print(f"p-value:     {p:.4f}")
    if p < 0.05:
        print("Result: STATISTICALLY SIGNIFICANT")
    else:
        print("Result: Not significant — need more data")
        print("Note: Expected with small sample — treat as pilot study")
else:
    print("Not enough subjects for significance test")

# ============================================================
# STEP 12 — THRESHOLD ANALYSIS + VISUALIZATION
# ============================================================

print("\n" + "=" * 60)
print("STEP 12 — Threshold Analysis + Visualization")
print("=" * 60)

thresholds = np.arange(0.1, 0.9, 0.05)
results = []

for t in thresholds:
    test_df['pred_t'] = (test_df['prob'] >= t).astype(int)
    a = fnr(test_df[test_df['adhd_style']==1].assign(pred=test_df['pred_t']))
    n = fnr(test_df[test_df['adhd_style']==0].assign(pred=test_df['pred_t']))
    if a is not None and n is not None:
        results.append({
            'threshold': t,
            'adhd_fnr':  a,
            'neuro_fnr': n,
            'gap':       a - n
        })

if results:
    res     = pd.DataFrame(results)
    optimal = res.loc[res['gap'].abs().idxmin()]

    plt.figure(figsize=(10, 6))
    plt.plot(res['threshold'], res['adhd_fnr'],
             label='ADHD-style', color='red', linewidth=2)
    plt.plot(res['threshold'], res['neuro_fnr'],
             label='Neurotypical', color='blue', linewidth=2)
    plt.axvline(x=optimal['threshold'],
                color='green', linestyle='--',
                label=f'Optimal threshold ({optimal["threshold"]:.2f})')
    plt.xlabel('Classification Threshold')
    plt.ylabel('False Negative Rate')
    plt.title('Who Gets Missed? FNR by Communication Style')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('threshold_analysis.png', dpi=150)
    plt.show()
    print(f"Chart saved: threshold_analysis.png")
    print(f"Optimal threshold: {optimal['threshold']:.2f}")
else:
    print("Not enough data for threshold analysis")

# ============================================================
# STEP 13 — SAVE RESULTS
# ============================================================

print("\n" + "=" * 60)
print("STEP 13 — Saving results")
print("=" * 60)

df_combined.to_csv('combined_dataset.csv', index=False)
test_df.to_csv('test_results.csv', index=False)
print("Saved: combined_dataset.csv")
print("Saved: test_results.csv")

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("PIPELINE COMPLETE — SUMMARY")
print("=" * 60)
print(f"Total subjects:          {len(df_combined)}")
print(f"Depression subjects:     {(df_combined['label']==1).sum()}")
print(f"Control subjects:        {(df_combined['label']==0).sum()}")
print(f"ADHD-style posts:        {df_combined['adhd_style'].sum()}")
if adhd_fnr is not None and neuro_fnr is not None:
    print(f"ADHD-style FNR:          {adhd_fnr:.3f}")
    print(f"Neurotypical FNR:        {neuro_fnr:.3f}")
    print(f"Disparity:               {adhd_fnr - neuro_fnr:.3f}")
print("\nNext step: Show results to Professor James Town")