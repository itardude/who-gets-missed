# Who Gets Missed? False-Negative Bias Against ADHD-Community Writers in Depression Text Classification

**Ihsaan Tariq — SCC Honors Program — Advisor: Prof. James Town**
*Pipeline v2 — July 2026*

---

## Research question (revised)

> **Do depression text classifiers trained on standard depression data show higher
> false-negative rates on genuine distress expressed by ADHD-community members —
> missing their depression because it is written differently, not felt less?**

This revises the original question ("students whose communication patterns are
associated with ADHD") in two ways that make it answerable with the available data:

1. **Real group, not a style proxy.** The v1 pilot labeled any post above the r/ADHD
   average on 2 of 3 style features as "ADHD-style." That measures a writing style, not
   people. v2 compares posts by *actual ADHD-community members* (r/ADHD posters) who
   self-report depression against posts by non-ADHD depression-community members.
2. **Fairness framing.** The gap in false-negative rate (FNR) between groups is the
   *equal opportunity* violation of Hardt et al. (2016) — the standard fairness metric
   for screening tools, where a false negative means a person in genuine distress is
   not flagged for help.

## Why v1 had to be redesigned

The pilot (main.py) reported ADHD-style FNR = 0.000 vs neurotypical = 0.059 (n.s.) —
an inverted, underpowered null. Three causes:

| Problem | Consequence | v2 fix |
|---|---|---|
| Diagnosis keywords left in text ("I was diagnosed with depression") | 98% accuracy by keyword matching; FNR near 0 for everyone (ceiling effect) | Self-report sentences **removed**, condition vocabulary (depress\*, adhd, diagnos\*, drug names) **masked** in every post (SMHD-style) |
| "ADHD-style" proxy = above-average on 2 of 3 features | Group label measured style thresholds, not ADHD writers | Group = real r/ADHD posters with depression self-reports (n = 2,404) |
| 16 ADHD-style positives in the test set | No statistical power | 1,196 ADHD-group positives in the test set |
| Random post-level split | Same author could appear in train and test | All splits at the **author level**; cluster bootstrap by author |

## Data

All three corpora were already in the project folder (Arctic Shift Reddit dumps, 2023).

| Group | Source | Inclusion rule | Posts | Authors |
|---|---|---|---|---|
| `dep_ref` | r/depression | First-person depression self-report (see below); author never posts in r/ADHD dump; no ADHD mentions | 2,942 | 2,790 |
| `dep_adhd` | r/ADHD | Same depression self-report rule (comorbid depression) | 2,404 | 2,268 |
| `control` | r/CasualConversation | No depression/ADHD/diagnosis language; author absent from both MH dumps | 25,000 | 25,000 |

**Label rule (RSDD/SMHD-style distant supervision).** A post qualifies if it contains a
sentence with (tier `diag`) a first-person diagnosis statement ("I've been clinically
diagnosed with depression") or (tier `self`) an unhedged first-person self-report
("my depression," "I've been depressed since 15"). Sentences containing negation
("never diagnosed"), hedging ("maybe I'm depressed"), or references to other people
("my mom's depression") do not count. 954 of the 2,404 dep_adhd posts carry an explicit
diagnosis statement. A 60-sample manual audit of matched sentences found essentially
all to be genuine first-person reports.

**Leakage control.** The qualifying sentence(s) and every sentence containing
"diagnos\*" are deleted from the post; remaining condition vocabulary and 30+
medication names are masked in *all* posts (including controls). Posts must still
contain ≥50 words and ≥3 sentences after cleaning. Titles are included. Authors
capped at 3 posts (positives) / 1 post (controls).

## Method

- **Model:** TF-IDF (uni+bigrams, 20k features, sublinear tf) + logistic regression
  (class-balanced). Robustness checks: calibrated linear SVM, Complement Naive Bayes.
- **Scenario A ("built without them in mind"):** train on r/depression positives vs
  casual controls only — *zero ADHD-community posts in training*. Evaluate on held-out
  test sets of all three groups (author-disjoint).
- **Scenario B (mitigation):** identical, plus the other half of dep_adhd authors added
  to training as positives. Both scenarios are scored on the **same** dep_adhd test
  authors, so FNRs are directly comparable.
- **Statistics:** Wilson 95% CIs per group; two-proportion z-test, Fisher exact, and
  Cohen's h for the gap; author-cluster bootstrap (2,000 reps) for the gap CI;
  threshold sweep 0.05–0.95; post-length-stratified FNR; logistic regression of
  P(missed) on group + standardized style features with cluster-bootstrap CIs.

## Results

### H1 — The bias is real, large, and robust (Scenario A)

At the default 0.5 threshold, the classifier (overall AUC 0.967, recall 0.88 on the
population it was built for):

| Group | FNR | 95% CI |
|---|---|---|
| ADHD-community depressed | **21.4%** (256/1196) | [19.2%, 23.8%] |
| Reference depressed | **11.9%** (105/883) | [9.9%, 14.2%] |

**Gap = +9.5 percentage points** — depressed ADHD-community writers are missed **1.8×
as often**. Cluster-bootstrap CI [+6.3, +12.5]; z = 5.66, p = 1.5×10⁻⁸; Fisher
p = 1.1×10⁻⁸; Cohen's h = 0.26. The gap persists across every decision threshold
(fig2) and across model families (linear SVM: +9.0 pp, p = 6×10⁻⁶; Complement NB:
+6.8 pp, p = 4×10⁻⁴), and shows up as lower separability itself (AUC vs controls:
0.944 for ADHD-group positives vs 0.967 for reference positives).

### H2 — Why they get missed

Depressed ADHD-community posts differ in measurable ways from reference depressed
posts (test positives; all p < 0.001 except noted): more parentheticals (d = 0.40),
more questions (d = 0.43), higher lexical diversity (d = 0.30), *fewer* first-person
self-references (d = −0.50), fewer hedges (d = −0.17), and ~18% shorter (d = −0.23).

Predicting *being missed* among all true positives (logit, standardized):

- **shorter posts** → missed more (β log-words = −1.09, CI [−1.40, −0.78])
- **fewer self-references** → missed more (β = −0.35, CI [−0.51, −0.21])
- **ADHD group membership still matters after controlling for all style features**
  (β = +0.53, CI [+0.24, +0.84]) — the gap is *not* just a length artifact.
  Consistent with this, the gap appears within every post-length quartile (fig3),
  e.g. Q3: 15.8% vs 3.7%.

What the model actually looks for explains the residual group effect: its top
depression cues are canonical sadness/treatment vocabulary (*feel, therapy, suicidal,
therapist, hate, worse, anymore, tired, die...*). ADHD-community members often
express distress through executive-dysfunction narratives (failure at work/school,
overwhelm, shame) that use less of this canonical vocabulary — so their distress is
literally spoken in a different dialect than the one the model learned.

### H3 — The bias is cheaply fixable (Scenario B)

Adding the held-back half of ADHD-community positives (1,208 posts) to training:

| | Scenario A | Scenario B |
|---|---|---|
| FNR ADHD-community | 21.4% | **9.9%** |
| FNR reference | 11.9% | 11.6% |
| Gap | +9.5 pp (p = 1.5×10⁻⁸) | −1.6 pp (p = 0.24, n.s.) |
| Overall F1 (ref+ctrl) | 0.700 | 0.704 |

Representation in training data closes the *miss* gap at no cost to the reference
group's FNR or overall screening quality (F1 actually ticks up). The bias is a *data*
problem, not an inherent modeling limit — **but see H5: this naive fix has a hidden
cost on the false-alarm side.**

### H4 — The miss gap survives (and grows under) strict labels

Sensitivity check restricting positives to the highest-confidence self-reports
(scenario A; `v2_sensitivity.py`):

| Positive definition | FNR ADHD | FNR ref | Gap | p |
|---|---|---|---|---|
| Full (baseline) | 21.4% | 11.9% | +9.5pp | 1.5×10⁻⁸ |
| Explicit **depression diagnosis** only | 23.2% | 7.0% | **+16.3pp** | 6.6×10⁻⁶ |
| Explicit **ADHD self-ID** (vs full ref) | 20.5% | 11.9% | +8.6pp | 4.4×10⁻⁶ |
| Both restrictions | 23.1% | 7.0% | +16.1pp | 1.2×10⁻⁵ |

Keeping only people who explicitly state a clinical depression diagnosis makes the
reference group *easier* to catch (7% missed) while the ADHD group stays at 23% — the
gap **widens to +16pp**. The disparity is not an artifact of soft/ambiguous labels.

### H5 — The bias is TWO-SIDED, and the naive fix backfires (equalized odds)

Adding non-depressed r/ADHD posts as hard negatives (53k available) lets us measure
the false-alarm side too — the full equalized-odds picture (`v2_hard_negatives.py`):

| Scenario | FNR ADHD-dep | FNR ref | **Miss gap** | FPR ADHD-nondep | FPR casual | **False-alarm gap** | F1 |
|---|---|---|---|---|---|---|---|
| A standard | 21.4% | 11.9% | +9.5pp | 40.7% | 7.5% | **+33.2pp** | 0.700 |
| B +ADHD positives (naive fix) | 9.9% | 11.6% | −1.6pp | 59.4% | 7.4% | **+52.0pp** | 0.704 |
| C disentangled (+ADHD pos & neg) | 16.6% | 13.0% | +3.5pp | 41.3% | 6.6% | +34.7pp | 0.715 |

Findings:
1. **Two-sided unfairness.** The standard model both *misses* depressed ADHD writers
   more (+9.5pp FNR) AND *false-alarms* non-depressed ADHD writers more (+33pp FPR).
   It treats ADHD-life language as a weak, ambiguous depression signal — enough to
   trip on healthy ADHD users, too weak to reliably catch depressed ones.
2. **The naive fix (B) trades one bias for another.** Adding depressed-ADHD positives
   closes the miss gap but pushes false alarms on healthy ADHD users from 41% → 59%.
   The earlier "zero cost" claim held only because the original design never tested
   non-depressed ADHD people.
3. **Disentangled training (C) is the principled fix** — showing the model both
   depressed and non-depressed ADHD examples narrows the miss gap (+9.5 → +3.5pp)
   *without* inflating false alarms, and yields the best F1. But even C leaves a large
   (+35pp) false-alarm gap: **no data-augmentation method here fully equalizes the
   population.** Full fairness likely needs group-aware calibration or richer features.

(Balanced/low-threshold training inflates all absolute FPRs; the cross-group gap, not
the absolute rate, is the claim.)

### H6 — The two fairness axes trade off strictly: there is no free mix

Scenario C fixed the healthy:depressed ADHD training ratio at 1:1 arbitrarily.
Sweeping it (`v2_ratio_sweep.py`, fig5) maps the whole frontier:

| healthy:depressed | FNR ADHD-dep | **Miss gap** | FPR ADHD-healthy | **False-alarm gap** | F1 |
|---|---|---|---|---|---|
| 1:0 (Scenario B) | 9.9% | **−1.6pp** | 59.4% | **+52.0pp** | 0.704 |
| 1:0.2 | 11.9% | +0.1pp | 53.5% | +46.5pp | 0.712 |
| 1:0.5 | 13.2% | +0.9pp | 49.4% | +42.6pp | 0.712 |
| 1:1 (Scenario C) | 16.6% | +3.5pp | 41.3% | +34.7pp | 0.715 |
| 1:2 | 22.2% | +8.4pp | 32.0% | +25.6pp | **0.716** |
| 1:4 | 29.2% | +14.8pp | 22.8% | +16.2pp | 0.708 |
| 1:8 | 37.6% | +22.7pp | 15.8% | +8.8pp | 0.697 |
| 1:16 | 44.6% | +28.7pp | 11.5% | +4.0pp | 0.679 |
| 1:31 (true base rate) | 52.6% | **+35.0pp** | 9.3% | **+1.2pp** | 0.656 |

The two gaps move in **strict opposition** — every point of false-alarm fairness is
bought with a point of miss fairness. The frontier never approaches the origin:
**no training mix makes the model fair on both axes at once.** Minimum combined
unfairness sits at 1:4 (|+14.8| + |+16.2| = 31.0pp), but the bowl is shallow
(1:2 → 34.0, 1:8 → 31.5), so the choice is effectively a **policy decision, not an
optimization result**.

Two practical conclusions:
1. **1:0.2 strictly dominates the naive fix.** It achieves near-perfect equal
   opportunity (+0.1pp) *and* cuts the false-alarm gap by 5.5pp versus Scenario B.
   If you add depressed-ADHD data at all, add some healthy-ADHD data too.
2. **For a screening tool, sit on the left of the curve.** A false alarm costs a
   human review; a miss costs an intervention that never happens. Ratios between
   1:0.2 and 1:1 keep the miss gap near zero while recovering some false-alarm
   fairness. But the residual +35–47pp false-alarm gap is *not* fixable with data
   mixing — it needs richer features or group-aware calibration.

This is the project's sharpest result: the ADHD disparity is not a bug to be patched
but a **frontier to be navigated**, because the underlying vocabulary of ADHD life
genuinely overlaps the model's depression signal (see H2/H5 word-rate table).

### H7 — Bending the frontier: false alarms CAN be cut without more misses

Data mixing only slides along the curve. Three strategies that instead change what
the model *learns* beat it (`v2_bend_frontier.py`, fig6). Absolute error rates:

| Method | FNR ADHD-dep | FPR ADHD-healthy | FNR ref | F1 |
|---|---|---|---|---|
| A standard | 21.4% | 40.7% | 11.9% | 0.700 |
| C +both, 1:1 | 16.6% | 41.3% | 13.0% | 0.715 |
| **D2 ADHD upweighted ×3** | **21.1%** | **33.0%** | 17.3% | **0.726** |
| D2 ADHD upweighted ×10 | 26.6% | 27.0% | 22.8% | 0.703 |
| D3 confound-pruned vocab | 19.2% | 36.9% | 15.7% | 0.705 |

> **CORRECTION — read H8 before citing this table.** These numbers are all at a fixed
> 0.5 threshold, which confounds the comparison: the frontier-bending methods make the
> model globally more conservative. Controlling the operating point (H8) shows the
> apparent false-alarm improvement below is *mostly a threshold effect*. The genuine
> gain from these methods is on the **miss** side, not the false-alarm side.

**D2 ×3 at a fixed 0.5 threshold**: false alarms on healthy ADHD writers fall
40.7% → 33.0% (−7.7pp) while the miss rate on depressed ADHD writers is unchanged
(21.4% → 21.1%), and overall F1 *improves*. Upweighting the ADHD examples (both
classes) forces the hard within-community sub-problem to dominate the loss instead
of being treated as noise next to the easy ref-vs-casual split. D3 (dropping
vocabulary that is common in ADHD writing but does not discriminate depressed from
healthy ADHD — mostly **dosage numbers**: `10mg`, `20mg`, `30`) improves *both* ADHD
error rates versus A.

**Honest cost:** every frontier-bending method makes the model globally more
conservative, so reference-group misses rise (11.9% → 17.3% for D2×3). The ADHD
population is strictly better off; the reference group pays ~5pp of recall. Since
this is a precision/recall shift, threshold recalibration should recover much of it
— an untested next step.

**The ceiling (D1 diagnostic).** A specialist trained *exclusively* to separate
depressed from healthy ADHD writers still gets FNR 36.0% / FPR 16.6%. Even with the
confounds removed by construction, the two populations are only partly separable in
bag-of-words space. **The overlap is substantive, not an artifact of model choice** —
which is the strongest motivation for contextual embeddings as future work.

### H8 — At a matched operating point: misses improve, false alarms do not

Comparing methods at a fixed threshold is confounded, because they differ in how
conservative they are overall. The clean protocol (`v2_matched_operating_point.py`):
**set each model's threshold so that every model misses exactly 11.9% of
reference-depressed writers** — the standard model's rate. The reference group then
receives identical service under every method, and any remaining difference is
genuine discriminative power rather than recalibration.

| Method | thresh | FNR ADHD-dep | FPR ADHD-healthy | ADHD total err | **AUC within-ADHD** |
|---|---|---|---|---|---|
| A standard | 0.502 | 21.7% | 40.5% | 0.622 | 0.768 |
| C +both 1:1 | 0.479 | 15.2% | 43.8% | 0.591 | 0.798 |
| **D2 upweight ×3** | 0.428 | **16.0%** | 41.3% | **0.572** | 0.807 |
| D2 upweight ×10 | 0.339 | 16.4% | 41.3% | 0.577 | 0.805 |
| D3 confound-pruned | 0.443 | 15.1% | 43.0% | 0.581 | 0.804 |
| E1 latent semantic (LSA 300d) | 0.593 | 14.7% | 45.6% | 0.603 | 0.800 |
| **E2 LSA + upweight ×10** | 0.415 | **12.2%** | 46.8% | 0.590 | **0.814** |

Three conclusions, one of which reverses H7:

1. **The false-alarm gain in H7 was a threshold artifact.** At a matched operating
   point, *no method reduces false alarms on healthy ADHD writers* — every one sits
   at 41–47%, versus 40.5% for the standard model. The false-alarm problem is
   **unsolved by all data- and weighting-based interventions tested.**
2. **The genuine gain is on the miss side.** At equal reference service, D2×3 cuts
   misses of depressed ADHD writers 21.7% → 16.0%, and E2 reaches 12.2% — real
   improvements that are *not* recalibration, confirmed by the threshold-free metric:
3. **Within-ADHD AUC rises from 0.768 → 0.814.** The representation genuinely got
   better at telling depressed ADHD writers from healthy ones. Notably the best value
   comes from the *richer representation* (LSA) combined with upweighting, supporting
   the hypothesis that the residual signal is semantic rather than lexical — and
   motivating the transformer arm.

**Net honest position:** ADHD writers can be caught substantially more often at no
cost to anyone else, but they continue to be false-alarmed at ~5× the rate of casual
writers no matter what we do to the training data. Fixing that likely requires either
a representation that encodes clinical meaning rather than topic, or an explicit
group-aware calibration step (which carries its own ethical cost, since it requires
inferring ADHD status).

### H9 — Contextual embeddings reduce the disparity but do not remove it

The bag-of-words ceiling (D1) and the LSA result (E2) both suggested the residual
signal is *semantic*. Tested directly (`v2_transformer.py`): every post re-encoded
with `all-MiniLM-L6-v2` sentence embeddings, identical protocol and matched
operating point (reference FNR = 11.9%).

| Representation | Method | Miss gap | FPR ADHD-healthy | FA gap | **AUC within-ADHD** |
|---|---|---|---|---|---|
| bag-of-words | A standard | +9.8pp | 40.5% | +33.1pp | 0.768 |
| bag-of-words | D2 upweight ×3 | +4.1pp | 41.3% | +33.6pp | 0.807 |
| bag-of-words | E2 LSA + upweight | +0.3pp | 46.8% | +34.7pp | 0.814 |
| **embeddings** | T-A standard | +5.5pp | 40.6% | +35.3pp | 0.784 |
| **embeddings** | T-C +both 1:1 | +3.6pp | 39.2% | +33.4pp | 0.813 |
| **embeddings** | **T-D2 upweight ×3** | +3.7pp | **38.0%** | **+31.3pp** | 0.823 |
| **embeddings** | T-D2 upweight ×10 | +4.1pp | 38.5% | +29.9pp | **0.825** |

Four findings:

1. **The bias survives the architecture change.** An untuned embedding model still
   misses depressed ADHD writers at +5.5pp above the reference group and false-alarms
   healthy ADHD writers at 40.6% vs 5.3% for casual writers. **"A modern model would
   just understand them" is empirically false** — the strongest available answer to
   the most common objection to this work.
2. **But embeddings genuinely help.** The untuned miss gap falls from +9.8pp
   (bag-of-words) to +5.5pp, and within-ADHD AUC rises 0.768 → 0.784 with no other
   change.
3. **Embeddings are the first thing to reduce false alarms at all.** Every
   bag-of-words intervention left FPR at 41–47%; embeddings + upweighting reach
   **38.0%** (FA gap +31.3pp, the lowest of any method). Modest, but the first
   movement in the right direction on the axis that resisted everything else.
4. **Best overall: embeddings + upweighting ×3** — total ADHD error 0.536 vs 0.622
   for the bag-of-words baseline (a 13.8% reduction), highest within-ADHD AUC (0.823–
   0.825), and *better* general screening quality (ref-vs-casual AUC 0.976 vs 0.967).

**The progression tells the story:** within-ADHD AUC of 0.768 (word counts) → 0.814
(latent semantics) → 0.825 (contextual embeddings). Each richer representation
recovers a little more of the depressed-vs-healthy distinction, confirming the signal
is semantic rather than lexical. But the curve is flattening well short of a solution:
even the best model false-alarms 38% of healthy ADHD writers. **The ADHD/depression
construct overlap is a real limit, not a modelling artifact** — which is ultimately a
finding about the two conditions, not about classifiers.

### H10 — External validation on eRisk: false alarms replicate, misses do not

All results above use depression labels derived from my own self-report patterns.
eRisk 2026 Task 2 provides 909 subjects labeled by the CLEF eRisk lab. Among them,
102 are depression-positive, splitting almost evenly by whether the subject's own
writing mentions ADHD (51 vs 51); controls split 63 vs 744. Models trained on Reddit
were applied unchanged; each subject's history was split into 200-word windows and
scored as a screener would score their posts (subject score = max window, and mean);
the threshold was calibrated on non-ADHD controls to a 10% false-positive rate.

| Model (max-window) | Missed: ADHD | Missed: non-ADHD | Miss gap | False alarm: ADHD | non-ADHD | **FA gap** |
|---|---|---|---|---|---|---|
| BoW standard | 5.9% (3/51) | 9.8% (5/51) | −3.9pp (p=0.72) | 34.9% (22/63) | 10.1% | **+24.8pp (p=5×10⁻⁷)** |
| BoW D2 upweight ×3 | 3.9% (2/51) | 9.8% (5/51) | −5.9pp (p=0.44) | 31.7% (20/63) | 10.1% | **+21.7pp (p=8×10⁻⁶)** |
| Embeddings standard | 0.0% (0/51) | 7.8% (4/51) | −7.8pp (p=0.12) | 42.9% (27/63) | 10.1% | **+32.8pp (p=3×10⁻¹⁰)** |
| Embeddings D2 ×3 | 0.0% (0/51) | 7.8% (4/51) | −7.8pp (p=0.12) | 41.3% (26/63) | 10.1% | **+31.2pp (p=1×10⁻⁹)** |

**The false-alarm disparity replicates decisively** — on independent labels, a
different corpus, and a different unit of analysis, healthy people who mention ADHD
are falsely flagged 3–4× as often as other controls (p as low as 3×10⁻¹⁰). Every
model, every aggregation. This is now the project's most robust finding.

**The miss disparity does NOT replicate here.** All gaps are slightly *negative* and
none approach significance. Two reasons, and they are informative rather than
merely deflationary:

1. **Ceiling effect / no power.** eRisk subjects are whole post histories (median
   7,786 words → ~30 windows each, flagged if *any* window crosses threshold). Total
   misses across both groups are 3–12 subjects; there is almost nothing to compare.
   This is precisely the ceiling that invalidated the v1 pilot.
2. **It is the predicted direction of our own length effect.** H2 found misses are
   driven by short posts (β log-words = −1.09). Given ~6,000 words per subject,
   essentially everyone gets caught. The miss disparity is a **low-evidence
   phenomenon** — it lives in the single-post regime, not the full-history regime.

**Revised scope of the claim.** The miss finding should be stated as specific to
*single-post, limited-evidence screening* — which is exactly the setting of a school
tool scanning individual messages, and the setting the study was designed around. It
should not be claimed for systems that aggregate a user's entire history. The
false-alarm finding, by contrast, holds in **both** regimes and under **both** label
sources, and actually gets *worse* with more text.

**One caveat against H9:** on eRisk, embeddings show the *largest* false-alarm gap
(+32.8pp vs +24.8pp for bag-of-words), reversing the modest advantage they showed
in-domain. The upweighting mitigation does reduce it consistently (+24.8 → +21.7 BoW;
+32.8 → +31.2 embeddings), but no method comes close to closing it.

### One-sentence summary

> A depression screener trained without ADHD-community voices misses depressed
> ADHD-community members 1.8× as often as everyone else (21% vs 12%, p < 10⁻⁷) — even
> at equal post lengths and styles — and simply adding their writing to the training
> data closes the gap completely without hurting overall accuracy.

## Limitations

- **Distant supervision:** self-reported diagnosis/self-report is a proxy for clinical
  status (standard in RSDD/SMHD/eRisk work, but still a proxy).
- **Community ≠ diagnosis:** posting in r/ADHD is a proxy for ADHD status (954/2,404
  posts do carry explicit diagnosis statements; a subgroup sensitivity analysis on
  tier `diag` is an easy follow-up).
- **Topic vs. style:** dep_adhd posts come from a different subreddit, so group
  differences bundle topic and style. We view this as ecological validity — ADHD
  users' distress genuinely arrives wrapped in ADHD-life topics — and H2 shows the
  gap survives controls for measured style/length features.
- **Controls are weak negatives:** casual-conversation posters may include undetected
  depressed users; this would shrink, not inflate, the measured gap.
- Reddit ≠ students; single platform; English only.

## Next steps

1. Sensitivity run using only tier-`diag` positives (highest label precision).
2. Replicate on eRisk 2026 Task 2 subjects (user-level, 909 subjects) as an external
   validation of the trained models.
3. Try a transformer encoder (e.g., MentalBERT) to test whether the gap persists
   beyond bag-of-words models.
4. Error analysis for the presentation: side-by-side examples of a caught reference
   post vs a missed ADHD-community post at matched severity.

## Reproducibility

| File | Role |
|---|---|
| `v2_build_dataset.py` | Stage 1: raw JSONL dumps → `v2_dataset.csv` (labels, masking, features, audit file) |
| `v2_train_eval.py` | Stage 2: scenarios A/B, robustness, statistics, figures → `v2_results/` |
| `v2_results/metrics.json` | All numbers in machine-readable form |
| `v2_results/fig1–fig4` | Headline figures |
| `v2_results/test_predictions_scenario{A,B}.csv` | Per-post predictions for error analysis |

Seeds fixed (42); both stages rerun end-to-end in ~3 minutes on a laptop.

## Key references

- Yates, Cohan & Goharian (2017). *Depression and Self-Harm Risk Assessment in Online
  Forums* (RSDD). EMNLP.
- Cohan et al. (2018). *SMHD: A Large-Scale Resource for Exploring Online Language
  Usage for Multiple Mental Health Conditions*. COLING.
- Hardt, Price & Srebro (2016). *Equality of Opportunity in Supervised Learning*. NeurIPS.
- Aguirre, Harrigian & Dredze (2021). *Gender and Racial Fairness in Depression
  Research Using Social Media*. EACL.
- Losada, Crestani & Parapar — the eRisk lab series (CLEF), incl. eRisk 2026 Task 2
  (contextualized depression detection) and Task 3 (ADHD symptom ranking).

---

## Appendix A — Mathematical background

Every component of this pipeline reduces to standard undergraduate mathematics.
This appendix states the actual objects being computed, so the method can be
defended rather than attributed to a library.

### A.1 Text → vectors (linear algebra)

Each post *d* becomes a row of a document–term matrix **X** ∈ ℝ^(n×m), with
n ≈ 11,500 training posts and m = 20,000 terms (unigrams + bigrams). Entries are
TF-IDF weights with sublinear term frequency:

    tf(t,d)     = 1 + log(count(t,d))          for count > 0, else 0
    idf(t)      = log((1+n) / (1+df(t))) + 1
    X[d,t]      = tf(t,d) · idf(t),   then each row L2-normalized: ‖X[d,:]‖₂ = 1

**idf down-weights terms appearing in many documents**, which is why common words
carry little signal; the sublinear tf prevents a term repeated 50 times from
dominating a post. Row normalization makes long and short posts comparable — relevant
here, since ADHD-community posts are ~18% shorter (H2).

**Sparsity.** Stored densely, **X** would be 11,500 × 20,000 × 8 bytes ≈ **1.9 GB**.
Each post contains only a few hundred distinct terms, so the matrix is ~99% zeros and
is held in compressed sparse row format (values + column indices + row pointers),
about **40 MB**. This is a data-structures decision, not an implementation detail — it
is what makes the pipeline run on a laptop.

### A.2 The classifier (linear algebra + calculus)

For a post **x** ∈ ℝ^m the model computes a **dot product**, then a sigmoid:

    z = w·x + b            (w ∈ ℝ^m are the learned per-term weights)
    p = σ(z) = 1 / (1 + e^(−z))       ∈ (0,1)

Predict depressed iff p ≥ τ, with τ = 0.5 by default (and τ chosen by the
matched-operating-point rule in H8).

**The objective actually minimized** — including the class weights and the sample
weights introduced in H7 — is L2-regularized weighted log-loss:

    L(w,b) = Σᵢ  sᵢ · c_(yᵢ) · [ −yᵢ log pᵢ − (1−yᵢ) log(1−pᵢ) ]  +  (1/2C)·‖w‖²

  * **sᵢ** — sample weight for post *i*. This is the D2 intervention: sᵢ = 3 (or 10)
    for ADHD-community posts, 1 otherwise. It multiplies that post's contribution to
    the loss, so the hard within-ADHD sub-problem is not swamped by the easy
    reference-vs-control split.
  * **c_(yᵢ)** — class weight, `balanced`: c_k = n / (K·n_k), compensating for the
    ~4:1 control-to-positive imbalance.
  * **(1/2C)‖w‖²** — L2 penalty (C = 1.0), shrinking weights toward zero to prevent
    any single rare term from dominating.

**Training is gradient descent.** Using σ′(z) = σ(z)(1−σ(z)), the per-example
derivative of log-loss collapses to the residual (p − y), giving

    ∂L/∂w = Σᵢ  sᵢ · c_(yᵢ) · (pᵢ − yᵢ) · xᵢ  +  w/C

Each term is *(how wrong we were) × (the input vector)*, scaled by its weights.
**L is convex**, so a unique global minimum exists — which is why results here are
exactly reproducible under a fixed seed, with no local-minimum concerns.

**Interpretability follows from linearity.** Because the score is w·x, each
coefficient w_t is that term's signed contribution. The mechanism analysis (H2, H7)
is a direct consequence: the words the model treats as distress are the largest
components of **w**, and the effect of adding ADHD data is the vector difference
**Δw = w_B − w_A**.

### A.3 Latent semantics (linear algebra)

The E1/E2 arms factor the document–term matrix by **singular value decomposition**,
truncated to k = 300:

    X  ≈  U_k Σ_k V_kᵀ

**U_k Σ_k** (n×300) is the document representation. The columns of **V_k** are
orthogonal directions in term space — combinations of words that co-occur — so two
posts sharing *meaning* but not *vocabulary* can land near each other. This is why
E2 improved within-ADHD discrimination (AUC 0.814): the residual signal is semantic,
not lexical. The transformer arm (H9) replaces this with a learned 384-dimensional
embedding, normalized so that the dot product equals cosine similarity.

### A.4 The fairness measures (statistics)

Both error types are **conditional probabilities** — the two error types of
hypothesis testing, applied to a classifier:

    FNR = P(ŷ=0 | y=1)     a genuinely distressed writer is not flagged   (Type II)
    FPR = P(ŷ=1 | y=0)     a healthy writer is falsely flagged            (Type I)

A model is fair in the **equal-opportunity** sense (Hardt et al. 2016) if FNR is
independent of group membership, and satisfies **equalized odds** if both FNR and FPR
are. The whole study is an estimate of how far those conditional probabilities move
when we condition on ADHD-community membership.

**Interval estimation.** Rates are proportions near 0 and 1, where the normal
approximation misbehaves, so all CIs are **Wilson score intervals**:

    center = (p̂ + z²/2n) / (1 + z²/n),
    halfwidth = z·√( p̂(1−p̂)/n + z²/4n² ) / (1 + z²/n)

**Significance.** Two-proportion z-test with pooled p̂, plus **Fisher's exact test** —
the exact test is used because several contingency tables (e.g. the eRisk subgroups,
3/51 vs 5/51) have small cell counts where the χ² approximation is invalid. The v1
pilot's reliance on χ² with 16 subjects was one of its defects.

**Effect size.** Cohen's h for proportions, h = 2·arcsin(√p₁) − 2·arcsin(√p₂), and
Cohen's d for the continuous style features — reported alongside p-values, since with
n ≈ 2,000 a trivial difference can still be "significant."

**Non-independence.** Posts by the same author are correlated, so ordinary
resampling would understate uncertainty. All gap CIs use a **cluster bootstrap**:
authors (not posts) are resampled with replacement over 2,000 iterations, and the
2.5th/97.5th percentiles of the resulting gap distribution are reported.

**Threshold-free comparison.** AUC is the area under the ROC curve — equivalently
P(score of a random positive > score of a random negative). The "within-ADHD AUC"
used throughout H8–H9 measures whether a representation can separate depressed from
healthy ADHD writers *at all*, independent of where the threshold is placed, which
is what distinguishes a genuine improvement from recalibration.

### A.5 Where each course shows up

| Course | Role in this project |
|---|---|
| Statistics | The entire inferential layer: conditional error rates, Wilson CIs, z / Fisher tests, effect sizes, cluster bootstrap, power (why v1's n=16 failed and v2's n=1,196 did not) |
| Linear algebra | Sparse document–term matrix; the model as a dot product w·x; coefficient analysis as vector subtraction; SVD for latent semantics; normalized embeddings |
| Calculus | Sigmoid and its derivative; convex log-loss; gradient descent; sample weights as coefficients inside the summed objective; AUC as an area |
| Data structures | Streaming 1.2 GB of JSONL as a generator; hash maps for vocabulary and author-set membership; compressed sparse rows (~98% memory saving); regex matching for self-report labels |
