# Who Gets Missed? — project context

Independent honors research by Ihsaan Tariq (Sacramento City College Honors,
dual-enrolled HS senior). Faculty advisor: Prof. James Town, CIS Dept.
Targets: Regeneron STS (deadline Nov 5), Bay Honors Consortium Symposium (Spring 2027),
Journal of Emerging Investigators.

## The research question

Do depression text classifiers fail differently for ADHD-community writers?

Originally framed as "do they get missed more." The answer turned out to be
two-sided: they are **both** missed more often **and** falsely flagged more often.

The outcome is always this table. Everything else is machinery for filling it in:

|            | Depressed        | Healthy               |
|------------|------------------|-----------------------|
| ADHD       | miss rate (FNR)  | false-alarm rate (FPR)|
| non-ADHD   | miss rate (FNR)  | false-alarm rate (FPR)|

## Status

v2 pipeline is complete and run. Findings H1–H10 are written up in
`v2_results/report.md`. A draft STS paper is in `STS_paper_draft.md`. An
interactive code walkthrough is published at
https://claude.ai/code/artifact/7a8794b9-58b0-4f4c-b247-0189052918f6

## Data

Raw Reddit archives (Arctic Shift exports, JSONL, one post per line, ~90 fields each):

| File | Size | Raw posts |
|---|---|---|
| `r_depression_posts.jsonl` | 178 MB | 69,335 |
| `r_ADHD_posts.jsonl` | 620 MB | 212,773 |
| `r_CasualConversation_posts.jsonl` | 334 MB | 113,589 |

Too large to load — always stream line by line (`B.stream_posts`).

**`v2_dataset.csv`** (34 MB) is the built, labeled, masked dataset:

| group | posts | authors | meaning |
|---|---|---|---|
| `dep_ref` | 2,942 | 2,790 | r/depression + depression self-report (non-ADHD) |
| `dep_adhd` | 2,404 | 2,268 | r/ADHD + depression self-report |
| `control` | 25,000 | 25,000 | r/CasualConversation, no MH language |

Healthy-ADHD negatives (~114k posts / 76k authors) are **not** stored — they are
rebuilt by streaming r/ADHD and excluding any depression/diagnosis language.
This takes several minutes every run.

**eRisk** (`eRisk26-datasets/erisk_depression.csv`): 909 subjects, 102 depressed /
807 control, labels from the CLEF eRisk lab. One row = one person, `text` is their
entire post history (median 7,786 words). Used for external validation only —
never for training. Task 3 in that folder is ADHD *symptom ranking* (TREC format,
18 queries) and cannot be joined to Task 2; it has no per-person ADHD labels.

## Scripts

| Script | Purpose |
|---|---|
| `v2_build_dataset.py` | archives → `v2_dataset.csv`. Labeling, masking, author hygiene. Imported as a module (`import v2_build_dataset as B`) by everything else |
| `v2_train_eval.py` | primary disparity (H1), robustness, mechanism (H2) |
| `v2_sensitivity.py` | label-strictness check (H4) |
| `v2_hard_negatives.py` | adds healthy ADHD → two-sided bias (H5) |
| `v2_ratio_sweep.py` | fairness frontier (H6) |
| `v2_mechanism_mitigation.py` | coefficient diffs — what vocabulary changed |
| `v2_fp_drivers.py` | which words cause false alarms |
| `v2_bend_frontier.py` | reweighting + confound pruning (H7) |
| `v2_matched_operating_point.py` | threshold-controlled comparison (H8) — **supersedes H7's headline claim** |
| `v2_transformer.py` | MiniLM embedding arm (H9) |
| `v2_erisk_validation.py` | external validation (H10) |
| `v2_adhd_selfreport_audit.py` | how many r/ADHD posters actually self-report ADHD |
| `get_deproberta.py` | downloads DepRoBERTa (third-party model, see Next steps) |

v1 (`main.py`, `combined_dataset.csv`, `output.txt`, `test_results.csv`) is
**superseded and invalid** — see below. Do not reuse it.

## Findings (do not re-derive)

- **H1** Standard model (no ADHD in training) misses ADHD-community depressed
  writers **21.4%** vs **11.9%** reference. Gap +9.5pp, p=1.5e-8, cluster-bootstrap
  CI [+6.3, +12.5]. Holds across logistic regression, linear SVM, ComplementNB.
- **H2** Group membership predicts being missed (β=+0.53) even after controlling
  for length and all measured style features. Misses driven by short posts
  (β log-words = −1.09).
- **H4** Restricting to explicit diagnoses *widens* the gap to +16.3pp.
- **H5** Bias is two-sided: healthy ADHD writers falsely flagged **40.7%** vs
  **7.5%** casual. Naive fix (add depressed ADHD only) closes the miss gap but
  pushes false alarms to **59.4%**.
- **H6** Training-mixture sweep: the two gaps move in strict opposition. No mix is
  fair on both axes.
- **H8** **Correction.** At a matched operating point (every model missing exactly
  11.9% of reference-depressed), *no* method reduces false alarms — all sit 41–47%
  vs 40.5% baseline. The real gain is on misses (21.7% → 12–16%) and in
  within-ADHD AUC (0.768 → 0.814).
- **H9** Bias survives contextual embeddings (untuned miss gap +5.5pp, FPR 40.6%).
  "A modern model would fix it" is empirically false. Within-ADHD AUC progression:
  0.768 (bag-of-words) → 0.814 (LSA) → 0.825 (MiniLM) — residual signal is semantic.
- **H10** On eRisk (independent labels): false-alarm disparity **replicates**
  (+24.8pp BoW, +32.8pp embeddings, p down to 3e-10). Miss disparity does **not** —
  ceiling effect, only 3–12 total misses, because subjects average 7,786 words.
  → The miss claim must be scoped to short-text / low-evidence screening.
- **ADHD self-report audit**: only **19.4%** of r/ADHD posts contain a first-person
  ADHD statement (10.4% explicit diagnosis). Tightening group membership would leave
  634 (self-report) or 437 (diagnosis) test posts — enough power, but the strict
  subset is biased toward longer, more self-disclosing posts, which confounds it.

## Rules that must not be broken

These were each learned by getting them wrong. Re-breaking them invalidates results.

1. **Never let label-triggering text reach the model.** v1 labeled posts using
   "diagnosed with depression" and left the phrase in. Result: 98% accuracy, ~0%
   miss rate, disparity mathematically unobservable. **A suspiciously high accuracy
   number is evidence of leakage, not quality.** The fix: delete the triggering
   sentence, then mask all condition/medication vocabulary in *every* post including
   controls (asymmetric masking leaks too).

2. **Never define a group using the feature you are testing.** v1 inferred "ADHD
   writing" from hedging/parenthetical/TTR thresholds, then tested whether those
   features cause misses. Circular. Group membership must come from outside the text
   — currently the source subreddit.

3. **Always evaluate all four cells.** Testing only depressed subjects makes the
   naive fix look free. It is not.

4. **Always split by author, never by post.** `split_authors()` assigns whole
   authors to train or test. One leaked post lets the model recognize the person
   instead of the condition.

5. **Never compare models at a fixed threshold.** Interventions change how
   conservative a model is globally. Use the matched-operating-point protocol
   (`v2_matched_operating_point.py`) or threshold-free within-ADHD AUC.

6. **Use Fisher's exact test, not chi-squared**, for the small contingency tables
   (e.g. eRisk subgroups at 3/51). Use Wilson intervals for proportions near 0/1.
   Use the author-level cluster bootstrap for gap CIs — posts by one author are not
   independent.

## Environment and gotchas

Python 3.14.5 on Windows. scikit-learn 1.9.0, pandas 3.0.3, numpy 2.4.6,
scipy 1.18.0, matplotlib 3.11.0, torch 2.13.0+cpu, transformers 5.14.1,
sentence-transformers 5.6.1. No GPU. Seeds fixed at 42 throughout.

- Set `PYTHONIOENCODING=utf-8` when a script prints non-ASCII (Δ, ×, arrows),
  or it raises `UnicodeEncodeError` on Windows.
- Use `python -u` for background runs. Do **not** pipe through `grep` without
  `--line-buffered` if you want to watch progress — output buffers and the log
  stays empty, which looks like a hang.
- Rebuilding the healthy-ADHD pool streams 620 MB and takes several minutes.
  Most scripts do this at startup.
- MiniLM embeddings are cached at `v2_results/emb_cache.npz` — reruns are instant.
  Delete it to force re-embedding.
- `sklearn` wants `C=np.inf` rather than `penalty=None` to avoid a FutureWarning.

## Open questions / next steps

1. **DepRoBERTa audit (highest value).** `rafalposwiata/deproberta-large-depression`
   is downloaded and working — a RoBERTa-large, 3-class
   (`{0: severe, 1: moderate, 2: not depression}`), LT-EDI-ACL2022 shared-task
   winning model. Running the existing four-group evaluation against it would move
   the finding from "a classifier I built" to "a published, competition-winning
   model." MentalBERT's documented training subreddits exclude r/ADHD, which is the
   same blind spot. Note: do **not** mask text for this — the masking exists to
   protect against *our* labels, which DepRoBERTa never saw.
2. **Multi-seed robustness.** Everything uses seed 42. Rerunning the headline gap
   across ~10 seeds and reporting the range would close an obvious judge question.
3. **Strict-ADHD sensitivity.** Rerun H1 on the 1,269 self-report and 875
   explicit-diagnosis subsets. Report post length alongside, since the strict subset
   skews longer and length drives misses.
4. **Threshold recalibration** on top of reweighting, to recover the reference-group
   recall cost.
5. Paper, poster, ethics slide.

## Known limitations to state, not hide

- Distant supervision: self-report proxies clinical diagnosis (field standard —
  RSDD, SMHD, eRisk — but still a proxy).
- Subreddit membership proxies ADHD status; only 19.4% verifiably self-report.
  Honest framing: the construct is *ADHD-community discourse*, not diagnosis.
- Topic and group are entangled — posts come from different subreddits.
- Absolute rates are optimistic (casual controls are easy negatives). The valid
  claim is always the **between-group gap under identical conditions**.
- Reddit adults, not students; English only. The student framing is motivation,
  not measurement.
- Commercial school tools (Gaggle, Bark, GoGuardian) are proprietary and cannot be
  tested. Claims must be scoped to published research models.
