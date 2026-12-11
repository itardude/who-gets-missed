# Who Gets Missed?

### Two-Sided Algorithmic Bias Against ADHD-Community Writers in Depression Text Classification

**Ihsaan Tariq**
Sacramento City College Honors Program
Faculty Advisor: Professor James Town, Department of Computer Science

*Draft for Regeneron Science Talent Search 2027*

---

## Abstract

Automated depression screening tools are increasingly deployed in schools, scanning
student writing for signs of distress. These systems are trained on text from people
who describe depression in conventional clinical language. I asked whether they fail
for students whose communication patterns differ — specifically, members of the ADHD
community, in whom depression is both common and expressed differently.

Using 30,346 Reddit posts labeled by self-reported diagnosis, I trained a depression
classifier the standard way — on general depression-community text versus ordinary
conversation, with no ADHD data — and measured its errors separately for ADHD-community
writers. The disparity is large and two-sided. Genuine distress from ADHD-community
writers went undetected 21.4% of the time versus 11.9% for other depressed writers
(+9.5 percentage points, p = 1.5×10⁻⁸), a gap that widened to +16.3 points when
restricted to writers stating an explicit clinical diagnosis. Simultaneously, healthy
ADHD-community writers were falsely flagged as depressed 40.7% of the time versus 7.5%
for other healthy writers (+33.2 points).

The two harms respond differently to intervention. Adding ADHD-community examples to
training eliminated the miss gap, but nearly doubled false alarms (40.7% → 59.4%).
Mapping the full trade-off curve showed the two error types move in strict opposition:
no training mixture is fair on both axes. Instance reweighting and contextual sentence
embeddings each improved detection of genuine distress — within-community
discrimination rose from AUC 0.768 to 0.825 — but no method meaningfully reduced false
alarms.

On an independent dataset (eRisk 2026, 909 subjects labeled by the CLEF eRisk lab), the
false-alarm disparity replicated decisively (up to +32.8 points, p = 3×10⁻¹⁰), while
the miss disparity did not, because subjects' full posting histories provide enough
evidence that misses largely disappear for everyone. This scopes the miss finding to
low-evidence settings — such as scanning individual messages — while establishing the
false-alarm finding as robust across corpora, labeling sources, and model architectures.

The mechanism explains both. The ordinary vocabulary of ADHD life — medication, focus,
concentration, struggle — overlaps the model's learned depression signal, while the
words that genuinely distinguish depression (*suicidal*, *worthless*, *hopeless*) are
comparatively rare in ADHD-community writing. The classifier reproduces, from text
alone, the clinical phenomenon of diagnostic overshadowing.

---

## 1. Introduction

Schools increasingly use automated systems that scan student emails, documents, and
chat messages for signs of mental health crisis. Commercial tools of this kind now
monitor millions of students. Their promise is early intervention; their premise is
that distress is legible in writing.

But legible to whom? A classifier learns what distress looks like from its training
data. If that data comes overwhelmingly from people who describe depression one way,
the system encodes that way of describing it as the definition. Anyone who expresses
the same suffering differently becomes, to the model, someone who is not suffering.

This paper asks whether that happens to students with ADHD. The question matters for
three reasons. First, prevalence: ADHD affects roughly 5–10% of school-age young
people. Second, comorbidity: depression is substantially more common in people with
ADHD than in the general population, so this is not a rare intersection but a
high-risk one. Third, communication: ADHD is associated with distinctive written
expression, and ADHD-related distress often surfaces as executive dysfunction, task
failure, and overwhelm rather than as classic verbalized hopelessness.

My original hypothesis was one-directional — that these students would be *missed*. The
finding is worse and more interesting than that. A standard screener mis-scores
ADHD-community writers at **both** ends of its decision threshold: it misses their
genuine distress, and it falsely flags them when they are fine. The two harms have
different causes, different severities, and — critically — only one of them can be
fixed with more data.

### 1.1 Contributions

1. **A measured two-sided disparity.** Depressed ADHD-community writers are missed at
   1.8× the rate of other depressed writers; healthy ADHD-community writers are falsely
   flagged at 5× the rate of other healthy writers.
2. **A demonstration that the obvious fix backfires.** Adding ADHD-community depression
   examples to training closes the miss gap but nearly doubles false alarms — a result
   invisible to any evaluation that tests only depressed subjects.
3. **A fairness frontier.** Sweeping the training composition shows the two error types
   trade off strictly; no mixture achieves fairness on both.
4. **Methods that partially bend that frontier**, and an honest accounting of what they
   do and do not achieve once the decision threshold is properly controlled.
5. **External validation on independently labeled data**, which replicates the
   false-alarm disparity and scopes the miss disparity to low-evidence settings.

---

## 2. Background and Related Work

**Distant supervision for mental health corpora.** Clinical labels for social media
text are rarely available, so the field uses self-reported diagnosis as a proxy. The
RSDD corpus (Yates, Cohan & Goharian, 2017) and SMHD corpus (Cohan et al., 2018)
established the standard: identify users by high-precision self-report patterns
("I was diagnosed with depression"), exclude third-party and negated mentions, and
critically, **remove the diagnosis language itself** so classifiers cannot trivially
match on it. The CLEF eRisk shared tasks (Losada, Crestani & Parapar) provide
lab-curated labeled datasets on the same premise. I follow this methodology directly.

**Algorithmic fairness.** Hardt, Price and Srebro (2016) formalize *equal opportunity*
— equal false negative rates across groups — and *equalized odds*, which additionally
requires equal false positive rates. For a screening tool these map onto concrete
harms: a false negative is a person in distress who is not offered help; a false
positive is a person who is fine but subjected to intervention. Prior work has
documented demographic disparities in mental health classifiers across gender and race
(Aguirre, Harrigian & Dredze, 2021). Neurodivergence has received far less attention,
despite being a group defined precisely by *different patterns of communication* — the
input these models consume.

**Diagnostic overshadowing.** In clinical practice, clinicians both under-diagnose
depression in ADHD patients (attributing low mood to ADHD) and over-attribute ordinary
ADHD difficulty to mood disorder. Several BDI-II depression items — concentration
difficulty, loss of energy, changes in sleep, indecisiveness — are also ADHD hallmarks.
This paper's central mechanistic finding is that a text classifier reproduces this
same two-sided confusion, for the same reason: genuine construct overlap.

---

## 3. Data

Three public Reddit corpora (Arctic Shift archives, 2023) provide the writing; group
membership is determined by the community a person posts in, and depression status by
first-person self-report.

| Group | Source | Definition | Posts | Authors |
|---|---|---|---|---|
| Reference depressed | r/depression | First-person depression self-report | 2,942 | 2,790 |
| ADHD-community depressed | r/ADHD | Same self-report rule (comorbid) | 2,404 | 2,268 |
| Control | r/CasualConversation | No depression/ADHD/diagnosis language | 25,000 | 25,000 |
| ADHD-community healthy | r/ADHD | No depression language (§5.3) | 53,314 | 53,314 |

### 3.1 Label construction

A post is labeled depressed if it contains a sentence matching either an explicit
first-person diagnosis ("I've been clinically diagnosed with depression") or an
unhedged first-person self-report ("my depression," "I've been depressed since 15").
Three guards reject candidates: **negation** (*never diagnosed*, *undiagnosed*),
**hedging** (*maybe*, *I think*, *could be*), and **third-party reference** (*my mom*,
*she was diagnosed*). Of the ADHD-community positives, 954 of 2,404 carry an explicit
diagnosis statement; a manual audit of 60 matched sentences found essentially all to be
genuine first-person reports.

### 3.2 Preventing label leakage

This is the single most important design decision, and the failure that invalidated my
own pilot study. If diagnosis language remains in the text, a classifier achieves near
perfect accuracy by keyword matching, producing a ceiling effect in which no group is
ever missed and no disparity can be measured.

Therefore: the sentence that triggered the label, and every sentence containing
*diagnos\**, are **deleted** from the post. All remaining condition vocabulary
(*depress\**, *adhd*, *attention deficit*) and thirty medication names are **masked in
every post, including controls**. Posts must still contain ≥50 words and ≥3 sentences
after cleaning. The classifier therefore never sees the words that determined the label
and must infer distress from surrounding language — the realistic screening task.

### 3.3 Group hygiene

Authors appearing anywhere in the r/ADHD archive are removed from the reference group,
so it is cleanly non-ADHD. Authors from either mental-health community are removed from
the control pool. Positive-group authors are capped at three posts, controls at one, to
prevent prolific writers from dominating. All train/test splits are **author-level**:
no author appears on both sides.

---

## 4. Methods

**Model.** TF-IDF features (unigrams and bigrams, 20,000 maximum, minimum document
frequency 3, sublinear term frequency, English stopwords removed) with L2-regularized
logistic regression (balanced class weights, C = 1.0). Robustness checks use a
calibrated linear SVM and Complement Naive Bayes. **The classifier is held constant
across all conditions**, so observed differences are attributable to data composition,
weighting, or representation — never to model selection. Appendix A states the
objective function and its gradient.

**Statistics.** Wilson score intervals for all rates (appropriate near 0 and 1, where
the normal approximation fails); two-proportion z-tests and Fisher's exact test (used
where cell counts are small and the χ² approximation is invalid); Cohen's h and d for
effect sizes. Because multiple posts by one author are not independent observations,
all gap confidence intervals use a **cluster bootstrap** resampling *authors* with
replacement over 2,000 iterations.

**Matched operating point.** Comparing models at a fixed threshold is confounded, since
interventions change how conservative a model is overall. For all mitigation
comparisons I therefore set each model's threshold so that **every model misses exactly
11.9% of reference-depressed writers** — the standard model's rate. The reference group
then receives identical service under every method, and remaining differences reflect
genuine discriminative power. I also report **within-community AUC** — the ability to
separate depressed from healthy ADHD writers — which is threshold-free.

---

## 5. Results

### 5.1 A standard screener misses ADHD-community writers

The primary model is trained on reference-depressed versus control posts, with **no
ADHD-community data**, representing a screener built without this population in mind.
It performs well on the population it was built for (AUC 0.967, recall 0.88).

| Group | False negative rate | 95% CI |
|---|---|---|
| ADHD-community depressed | **21.4%** (256/1196) | [19.2, 23.8] |
| Reference depressed | **11.9%** (105/883) | [9.9, 14.2] |

The gap of **+9.5 percentage points** (cluster-bootstrap CI [+6.3, +12.5], z = 5.66,
p = 1.5×10⁻⁸, Fisher p = 1.1×10⁻⁸, Cohen's h = 0.26) means genuine distress from
ADHD-community writers goes undetected **1.8× as often**. It persists across every
decision threshold and every model family (linear SVM +9.0 points, p = 6×10⁻⁶;
Complement Naive Bayes +6.8 points, p = 3.6×10⁻⁴), and appears as reduced separability
itself (AUC against controls 0.944 versus 0.967).

**Label-strictness sensitivity.** Restricting to the highest-confidence positives does
not weaken the result — it strengthens it. Among writers stating an explicit clinical
diagnosis, the reference group becomes easier to detect (7.0% missed) while the
ADHD-community group does not (23.2%), widening the gap to **+16.3 points**
(p = 6.6×10⁻⁶). The disparity is not an artifact of ambiguous labels.

### 5.2 Why they are missed

Depressed ADHD-community posts differ measurably from reference depressed posts: more
parenthetical asides (d = 0.40), more questions (d = 0.43), higher lexical diversity
(d = 0.30), **fewer first-person self-references** (d = −0.50), and roughly 18% shorter
(d = −0.23).

Modeling *which* true positives get missed (logistic regression on standardized
features, cluster-bootstrap CIs) isolates three effects:

| Predictor of being missed | β | 95% CI |
|---|---|---|
| Shorter posts (log words) | −1.09 | [−1.40, −0.78] |
| Fewer self-references | −0.35 | [−0.51, −0.21] |
| **ADHD-community membership** | **+0.53** | **[+0.24, +0.84]** |

Group membership predicts being missed **even after controlling for every measured
style feature and for length** — so the gap is not a length artifact. Consistent with
this, the disparity appears within every post-length quartile (e.g. third quartile:
15.8% versus 3.7%).

The mechanism is vocabulary. The model's strongest depression cues are canonical
clinical and affective terms — *feel, therapy, suicidal, therapist, meds, hate, worse,
anymore, die, tired*. ADHD-community writers express distress through
executive-dysfunction narratives that use less of this vocabulary. Their suffering is
written in a dialect the model never learned.

### 5.3 The bias is two-sided

Evaluating only depressed subjects measures only half the system's behavior. Adding
53,314 **healthy** ADHD-community posts as test negatives reveals the other half:

| Group | False positive rate |
|---|---|
| ADHD-community healthy | **40.7%** |
| Casual controls | **7.5%** |

Healthy ADHD-community writers are falsely flagged as depressed at **5× the rate** of
other healthy writers (+33.2 points). The classifier treats ADHD-life language as a
weak, ambiguous depression signal: strong enough to trip on people who are fine, too
weak to reliably catch people who are not.

The word frequencies make this concrete. Below, the rate at which each group actually
uses the model's depression-indicator terms:

| Term | Reference **depressed** | ADHD **healthy** |
|---|---|---|
| meds | 7.0% | **13.0%** |
| focus | 2.8% | **8.7%** |
| brain | 8.3% | **9.8%** |
| struggle | 4.6% | **6.5%** |
| *suicidal* | *6.9%* | *0.3%* |
| *worthless* | *2.3%* | *0.1%* |

Healthy ADHD-community writers use several of the model's depression cues **more often
than genuinely depressed people do**. Meanwhile the terms that would truly distinguish
depression are nearly absent from their writing. The discriminating signal exists but
is drowned in shared vocabulary.

### 5.4 The obvious fix backfires, and the trade-off is strict

Adding ADHD-community depression examples to training — the intuitive remedy —
eliminates the miss gap (21.4% → 9.9%, gap −1.6 points, not significant) with no cost
to reference-group performance. Evaluated only on depressed subjects, this looks like a
free fix.

It is not. The same intervention drives false alarms on healthy ADHD-community writers
from 40.7% to **59.4%**. Because every ADHD example added was both ADHD-community *and*
depressed, the model learned the shortcut *sounds like ADHD → depressed*.

Adding healthy ADHD examples as negatives prevents that shortcut. Sweeping their
quantity maps the full trade-off:

| healthy : depressed ADHD in training | Miss gap | False-alarm gap |
|---|---|---|
| 1 : 0 | −1.6 pts | +52.0 pts |
| 1 : 1 | +3.5 pts | +34.7 pts |
| 1 : 4 | +14.8 pts | +16.2 pts |
| 1 : 31 (true base rate) | +35.0 pts | +1.2 pts |

The two gaps move in **strict opposition**, and the frontier never approaches the
origin. **No training mixture is fair on both axes.** With a single linear decision
boundary, adding data slides the entire ADHD-community population across the threshold
together rather than separating it into two groups.

### 5.5 What genuinely helps, measured honestly

At a fixed threshold, instance reweighting appears to cut false alarms substantially.
At a **matched operating point**, that improvement largely disappears — it was the
model becoming globally more conservative. The properly controlled comparison:

| Method | Misses ADHD-dep | False alarms ADHD-healthy | Within-ADHD AUC |
|---|---|---|---|
| Standard | 21.7% | 40.5% | 0.768 |
| Instance reweighting ×3 | **16.0%** | 41.3% | 0.807 |
| Latent semantic (SVD) + reweighting | **12.2%** | 46.8% | 0.814 |
| Sentence embeddings + reweighting | 15.6% | **38.0%** | **0.823** |

Two honest conclusions. **The miss side genuinely improves**: at equal reference-group
service, misses fall from 21.7% to 12–16%, and threshold-free within-community AUC
rises from 0.768 to 0.825 — real gains in discrimination, not recalibration. **The
false-alarm side does not**: every method sits between 38% and 47%, against a 40.5%
baseline.

**Representation matters more than data.** Within-community AUC rises monotonically
with representational richness — 0.768 (word counts) → 0.814 (latent semantics) →
0.825 (contextual embeddings) — indicating that the residual signal is semantic rather
than lexical. But an untuned transformer still shows a +5.5-point miss gap and a 40.6%
false-positive rate. **A modern architecture does not solve this.**

A diagnostic bound: a model trained *exclusively* to separate depressed from healthy
ADHD-community writers, with shared confounds cancelling by construction, still reaches
only 36% misses and 17% false alarms. The overlap is substantive, not an artifact of
model choice.

### 5.6 External validation on independently labeled data

All results above rest on labels I derived. eRisk 2026 Task 2 provides 909 Reddit
subjects labeled by the CLEF eRisk lab. Among the 102 depression-positive subjects, 51
mention ADHD in their own writing and 51 do not; controls split 63 versus 744. Models
trained on Reddit were applied unchanged, with each subject's history split into
200-word windows and the threshold calibrated on non-ADHD controls to a 10% false
positive rate.

| Model | Missed: ADHD | Missed: non-ADHD | False alarm: ADHD | non-ADHD | FA gap |
|---|---|---|---|---|---|
| Bag-of-words | 5.9% | 9.8% | 34.9% | 10.1% | **+24.8 (p=5×10⁻⁷)** |
| Embeddings | 0.0% | 7.8% | 42.9% | 10.1% | **+32.8 (p=3×10⁻¹⁰)** |

**The false-alarm disparity replicates decisively** — independent labels, different
corpus, different unit of analysis, every model. Healthy people who mention ADHD are
falsely flagged 3–4× as often as other controls. In these data they constitute 7.8% of
controls but **22.7% of all false alarms**.

**The miss disparity does not replicate here**, and the reason is informative rather
than merely deflationary. eRisk subjects are complete posting histories (median 7,786
words, ~30 windows each, flagged if any window crosses threshold), leaving only 3–12
total misses across both groups — the same ceiling effect that invalidated my pilot. It
is also exactly what §5.2 predicts: misses are driven by short posts, so given
thousands of words, nearly everyone is caught.

**This scopes the claim.** The miss disparity is a *low-evidence* phenomenon, real when
screening individual messages — the setting of a school monitoring tool — but absent
when a system aggregates a full history. The false-alarm disparity holds in **both**
regimes and under **both** labeling sources, and grows with more text.

---

## 6. Discussion

**Two harms, unequal fixability.** The miss disparity responds to training data and
representation; the false-alarm disparity resists everything tested. Any deployment
that measures only recall on depressed subjects will conclude the problem is solved
while the larger harm is untouched — and will do so because of an evaluation design
flaw, not a modelling one.

**The false-alarm harm may be the more serious.** A missed student may still reach help
by other routes. A falsely flagged student is subjected to a surveillance apparatus
they did not trigger: counseling referral, a record entry, possible disclosure to
parents. Concentrating that burden on neurodivergent students — who already receive
disproportionate disciplinary attention — is a distinct injustice from under-detection,
and it scales with deployment.

**The finding is about the conditions, not the classifier.** The overlap that produces
both errors is genuine: several BDI-II depression items are also ADHD hallmarks, and
the vocabulary of ADHD daily life is the vocabulary of functional struggle. A screener
keyed to functional impairment cannot distinguish depressed from non-depressed
ADHD-community members, because functional impairment is their baseline. The dimension
that *does* separate them — hopelessness, worthlessness, suicidality — is precisely the
dimension they verbalize least. That symmetry is why the model fails in both
directions, and it mirrors diagnostic overshadowing in clinical practice.

**Practical implications.** (1) Evaluate screening tools on healthy members of every
affected subgroup, not only on positive cases. (2) Treat the training mixture as a
policy decision with an explicit ethical justification, since it selects a point on a
trade-off curve rather than an optimum. (3) In low-evidence settings, route short posts
with weak signals to human review rather than auto-clearing them. (4) Do not assume a
larger model resolves the disparity; it does not.

---

## 7. Limitations

- **Distant supervision.** Self-reported diagnosis proxies clinical status. This is the
  field standard (RSDD, SMHD, eRisk) but remains a proxy; 954 ADHD-community positives
  do state an explicit diagnosis, and the §5.1 sensitivity analysis addresses this.
- **Community membership proxies ADHD status.** Posting in r/ADHD is not a diagnosis.
  The eRisk validation uses a different operationalization (self-mention) and reaches
  the same false-alarm conclusion.
- **Topic and group are entangled.** Posts come from different subreddits, so
  differences bundle topic with style. §5.2 shows the effect survives controls for
  measured style and length, but not that it is style alone. This is arguably
  ecological validity: ADHD distress genuinely arrives wrapped in ADHD-life topics.
- **Absolute rates are optimistic.** Casual-conversation controls are topically easy
  negatives, inflating headline AUC. The valid claim throughout is the *between-group
  gap under identical conditions*, never the absolute rate.
- **Population.** Reddit adults, not students; English only; single platform. The
  student framing is motivation, not measurement.

---

## 8. Conclusion

A depression screener built the standard way does not merely miss ADHD-community
writers — it mis-scores them at both ends of its threshold. When evidence is thin,
their genuine distress goes undetected at 1.8× the rate of other depressed writers.
In every setting tested, healthy ADHD-community writers are falsely flagged 3–5× too
often. Adding their data to training fixes the first harm and worsens the second;
mapping the trade-off shows no training mixture fixes both; and contextual embeddings
improve detection without closing the false-alarm gap. The false-alarm disparity
replicates on independently labeled data at p = 3×10⁻¹⁰.

The cause is not carelessness in engineering. It is that the ordinary vocabulary of
ADHD life overlaps what these models learn to call depression, while the language that
would truly distinguish the two is what this population verbalizes least. Before such
systems are deployed where students cannot opt out, they should be evaluated on the
people they will most often be wrong about.

---

## References

Aguirre, C., Harrigian, K., & Dredze, M. (2021). Gender and racial fairness in
depression research using social media. *EACL*.

Cohan, A., Desmet, B., Yates, A., Soldaini, L., MacAvaney, S., & Goharian, N. (2018).
SMHD: A large-scale resource for exploring online language usage for multiple mental
health conditions. *COLING*.

Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised
learning. *NeurIPS*.

Losada, D. E., Crestani, F., & Parapar, J. eRisk shared task series, *CLEF*; eRisk 2026
Task 2 (contextualized depression detection).

Yates, A., Cohan, A., & Goharian, N. (2017). Depression and self-harm risk assessment
in online forums. *EMNLP*.

---

## Appendix A — Mathematical background

*(See `v2_results/report.md` Appendix A for the full derivation: TF-IDF construction and
sparse representation; the model as a dot product; the weighted regularized log-loss
objective*
L = Σᵢ sᵢ·c₍yᵢ₎·[−yᵢ log pᵢ − (1−yᵢ) log(1−pᵢ)] + (1/2C)‖w‖²
*and its gradient ∂L/∂w = Σᵢ sᵢ·c₍yᵢ₎·(pᵢ − yᵢ)·xᵢ + w/C; truncated SVD for latent
semantics; and the statistical estimators — Wilson intervals, Fisher's exact test,
Cohen's h, and the author-level cluster bootstrap.)*

## Appendix B — Reproducibility

All code, data-construction scripts, and result artifacts are archived. Seeds are fixed
(42); the full pipeline reruns end to end in minutes on a laptop.

| Script | Function |
|---|---|
| `v2_build_dataset.py` | Corpora → labeled, masked dataset |
| `v2_train_eval.py` | Primary disparity, robustness, mechanism |
| `v2_hard_negatives.py` | Equalized-odds experiment |
| `v2_ratio_sweep.py` | Fairness frontier |
| `v2_bend_frontier.py` | Reweighting and confound pruning |
| `v2_matched_operating_point.py` | Threshold-controlled comparison |
| `v2_transformer.py` | Sentence-embedding arm |
| `v2_erisk_validation.py` | External validation |
