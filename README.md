# Quantum Crisis-Scenario Simulation

Simulating financial crisis scenarios with a discrete-time quantum random walk
(DTQRW).

A crisis window is compressed into a **QRW signature**; a unitary coin
`C(θ, φ)` and a heavy-tailed activity count are fitted against the event's
realized return distribution; the fitted walk then generates scenario paths and
risk metrics. GARCH(1,1), RiskMetrics EWMA, GBM and a historical-simulation
baseline are run on the identical task, so every quantum number has a standard
risk model beside it.

Why the activity count is random: a constant-duration QRW has skew bounded near
±1 and kurtosis near 4, while real crisis returns here reach skew −2.1 and
kurtosis 7.7, so many events lie outside the joint region such a walk can reach
at all. Subordinating the walk to a heavy-tailed event count opens that region,
and it says something plausible about markets: activity is bursty, so most
sub-periods carry few price-moving events and a minority carry many.

The walk also exists as a **differentiable PyTorch layer**, so a neural encoder
can emit its parameters from pre-onset data and gradients flow back through the
unitary evolution. That turns "can a crisis shape be predicted?" into a question
with a proper ablation rather than a hand-crafted feature list.

---

## Status — read this before quoting any number

| Claim level | `EXPLORATORY_RESEARCH` |
|---|---|
| Predictive validation | **No** — no point forecast meets tolerance |
| Scenario holdout | 23 BTCUSDT events; spent, **0 of 6** within ±20% |
| Cross-asset check | 17 never-seen ETHUSDT events, **7 of 17**, median VaR gap 18.8% |
| Learned conditioning | 233 events, 7 assets; best rung **16.7%** within ±20% |
| Early warning | classical volatility beats the deep model, 0.066 vs 0.043 AP |
| **Calibrated interval** | **±79% at 82% coverage, against GARCH's ±705%** |
| **Walk vs GARCH, held out** | **closer on 50 of 57 unseen events at VaR95, Holm p<0.0001** |
| **Walk vs history, held out** | **closer on 33 of 57, Holm p=0.0006** |
| **Walk vs GARCH, tail levels** | wins at VaR99/95/90 under the proper rule; **validation only** |
| **VaR exceedance rate** | walk 5.5% at a 5% target; **GARCH 18.5%** |

**Nothing here forecasts a crisis, and the last rows are what survives.**
No point forecast meets the ±20% tolerance. What does hold up, on a holdout
spent once and never revisited: the subordinated quantum walk gives a closer
VaR95 than GARCH(1,1) on 50 of 57 unseen crises and than a historical lookup
table on 33 of 57, both surviving Holm correction, and its calibrated interval
is about ten times narrower than GARCH's. Conditioning that walk on pre-onset
data adds nothing, on both splits. The failures above are the rest of the
contribution -- each has a named, measured cause, and finding them is what the
evaluation machinery was built to do.

Two qualifications belong in the same breath as the headline. That holdout was
scored at **one tail level under a scoring rule that turned out to be improper**;
sweeping the level exposed the defect and, once corrected, widened the win over
GARCH rather than narrowing it — but only on validation. And the walk beats
GARCH far more clearly than it beats a **median of past crises**, which it does
not decisively beat at all. Both are worked through in
[Moving the measurement point](#moving-the-measurement-point-the-metric-was-wrong-and-it-was-hiding-a-win).

### Figures

`make figures` renders these from `reports/track_b/*.json` or recomputes them
from the model. No number in a figure is transcribed by hand, and
[`tests/test_figure_sources.py`](tests/test_figure_sources.py) fails if a report
field a figure reads is renamed or dropped.

| | figure | what it shows |
|---|---|---|
| 1 | [VaR exceedance](docs/figures/fig1_var_exceedance.png) | GARCH breaches its own 1% VaR on 13.9% of windows; the walk sits on target at every level |
| 2 | [Achievable moment region](docs/figures/fig2_moment_region.png) | a constant-duration walk reaches at most 69 of 233 real crises; subordination lifts the ceiling to 208 |
| 3 | [Interval width vs coverage](docs/figures/fig3_interval_width.png) | ±73% against GARCH's ±706% on the holdout — and climatology narrower than both |
| 4 | [Per-event holdout outcome](docs/figures/fig4_paired_wins.png) | the 50 of 57 drawn as 57 events, so the margin's shape is visible |
| 5 | [Severity drift](docs/figures/fig5_severity_drift.png) | the measured cause of split conformal promising 80% and delivering 35% |
| 6 | [The walk as a layer](docs/figures/fig6_dsqw_architecture.png) | where the gradient goes, and the three-number bottleneck it passes through |

Figures 1 and 2 carry choices made deliberately **against** the argument: the
coverage z-scores use ~255 independent observations rather than the 7,650
overlapping ones, and the moment regions are convex hulls with the coin phase
swept over its full period, which can only make the constant-duration walk look
more capable than it is.

This repository is an **engineering prototype with a working scientific core,
not a validated forecasting system**. The distinction is enforced in code:
[`src/governance/claim_policy.py`](src/governance/claim_policy.py) raises if any
checkpoint tries to promote itself to `VALIDATED_RESEARCH` without predictive
evidence.

**Scenario model.** A **subordinated QRW**: a unitary walk whose number of
effective market events is itself heavy-tailed, mixed over a truncated discrete
Pareto. Three shape parameters (θ, φ, tail index) plus a two-parameter affine
position-to-return map must reproduce a whole return distribution, so a bad fit
cannot be hidden by the map. VaR and ES are fitted from data, never set by
constants.

A constant-duration QRW cannot do this job: its skew saturates near ±1 and its
kurtosis near 4, while these crisis returns reach skew −2.1 and kurtosis 7.7.
Subordinating the walk opens that region, and says something plausible about
markets: activity is bursty, so most sub-periods carry few price-moving events
and a minority carry many.

**In-sample reproduction** across the 17 train and validation events, ±20% on
both VaR95 and ES95: **15 of 17**. The threshold was never relaxed; the earlier
10 of 17 was measured by reading percentiles off 500 sampled paths, and five
events were failing on sampling noise rather than on fit.

**Out-of-sample forecast.** The protocol is chosen by leave-one-out over the 13
training events (`make audit`), never on the validation set, then scored once on
the 4 validation events (`make validate`):

| variant | median VaR gap | median ES gap | within 20% (train LOO) | within 20% (validation) |
|---|---:|---:|---:|---:|
| raw | 76.6% | 79.0% | 2/13 | 0/4 |
| amplified | 60.9% | 65.0% | — | 0/4 |
| amplified_median | 19.9% | 28.4% | 0/13 | 2/4 |
| **unconditional** | **17.6%** | **4.7%** | **8/13** | **2/4** |

Validation gaps shown; the two rightmost columns are pass counts. On validation
the two variants tie on pass count and separate on the gaps; the selection was
made on the 13 training events, where they do not tie.

**The selected protocol reads nothing about the event it forecasts.** It is the
median training coin with the median training return scale, so it predicts the
same distribution for every crisis. That is a negative result, arrived at
against this project's own hypothesis, and it is what the evidence supports:

- Precursor magnitude does not predict crisis magnitude. Across the 13 training
  events the correlation between the precursor return scale and
  `log|crisis scale|` is **+0.07 (p = 0.81)**. The crisis-to-precursor
  amplification, which ranges 1.0 to 11.5, is therefore close to the reciprocal
  of the precursor scale and carries no independent signal — regressing
  `log|amplification|` on `log|precursor scale|` gives a coefficient of −0.89,
  where exactly −1 would mean no signal at all. Multiplying by it, as
  `amplified_median` does, injects noise: that variant scores **0/13** on the
  training leave-one-out, worse than not scaling at all.
- Analog matching is worse than no matching. Holding the return scale at its
  true value so only the coin varies, borrowing the matched analog's coin scores
  **0/13** while the unmatched median coin scores **7/13**; the matched analog
  wins on 4 of 13 events, Wilcoxon **p = 0.017**.
- The cause is a saturated metric. Precursor similarity spans only
  **0.945–0.990** across every pair, so the argmax is close to a random draw,
  and a single draw always loses to a median because the median is a shrinkage
  estimator. Whitening the features de-saturates the distance (0.78–6.42) and
  halves the error, but still scores 0/13.
- **A perfect lookup key would be worth almost nothing.** An oracle allowed to
  cheat, picking whichever training analog actually scores best, reaches
  **8/13** against the unmatched median's **7/13** — one event. Fixing the
  metric is therefore not the open problem it appeared to be; there is no prize
  behind it. Each event's own fitted coin scores 11/13, so the shortfall is not
  the QRW's either.
- Nothing observable before onset predicts the crisis coin. Fifteen pre-onset
  predictors against four targets, none survives Bonferroni correction
  (threshold 0.00083). The one recurring candidate, precursor volatility, fails
  a rank test, so its Pearson correlation is outlier leverage rather than a
  monotone relationship.

**Correction.** An earlier revision of this section reported the oracle at 9/13
against an own-coin 7/13 and concluded the library held a findable answer worth
chasing. Both figures came from reading VaR off 500 sampled paths, whose
standard deviation is about 8% of `|VaR|` against a 20% tolerance; an oracle
that minimises over twelve noisy draws is inflated by exactly that noise. VaR
and ES are now computed in closed form from the terminal law
([`terminal_risk`](src/models/crisis_simulator.py)), which is possible because
the Brownian bridge is pinned and the law is already known. The conclusion
reversed: own-coin now leads the oracle, and the oracle's margin over no
matching at all is one event.

Evidence: [`reports/track_b/analog_selection_audit.json`](reports/track_b/).

**What the unconditional protocol costs.** Predicting the same distribution
every time cannot size the largest events. Its two validation failures are
`crisis_2021_05_19`, the most severe event in that split — realized VaR95
−13.9% against a forecast of −7.5%, a 46% gap — and `crisis_2021_09_07` at 22.0%,
just past tolerance. An unconditional forecast is a floor to build on, not a
risk system.

---

## Held-out test — spent, and failed

The holdout was scored once, on 2026-07-29, with the variant chosen beforehand
on the 13 training events. The selection is recorded in
[`analog_selection_audit.json`](reports/track_b/) and was not revisited
afterwards. `scenario_validation.py` now refuses a second scoring without an
explicit override, because a holdout re-run after seeing the first answer is a
validation set.

**`unconditional` scored 0 of 6.** Median VaR95 gap 30.5%, median ES95 gap
42.0%.

| event | VaR95 gap | ES95 gap | contamination |
|---|---:|---:|---|
| crisis_2022_05_11 | 27.2% | 37.0% | seen in earlier in-sample runs |
| crisis_2022_11_08 | 55.9% | 67.4% | seen in earlier in-sample runs |
| crisis_2023_08_17 | 33.8% | 46.9% | seen in earlier in-sample runs |
| **crisis_2024_01_03** | **60.6%** | **58.5%** | **never touched** |
| crisis_2024_04_13 | 18.0% | 31.6% | seen in earlier in-sample runs |
| **crisis_2025_10_10** | **22.6%** | **20.7%** | **never touched** |

The two never-touched events are the cleanest evidence in the project, and they
are 0 of 2. Every other variant also scored 0 of 6, and their ordering matched
the training ordering exactly — `unconditional` 30.5%, `amplified_median` 48.8%,
`amplified` 71.0%, `raw` 82.6% — so the selection procedure was right about
which was best and wrong about whether any was good enough.

**Why it failed, measured.** Crisis severity is not stationary. Across all 23
events, realized VaR95 trends milder with time (Spearman **ρ = +0.44,
p = 0.036**), and the training and holdout eras differ significantly
(Mann-Whitney **p = 0.037**). Training crises have a median VaR95 of −7.07%
against the holdout era's −5.75%, so a constant fitted on training data misses
the later era's own level by **23%** — which exceeds the 20% tolerance before
anything else goes wrong. A chronological split places the constant in the wrong
era by construction. Evidence: `make drift`,
[`severity_drift.json`](reports/track_b/).

**The diagnosis is itself holdout-derived, and that matters.** The trend is
invisible without the six holdout events: on the 17 train and validation events
alone it is **ρ = +0.06, p = 0.82**, and on the 13 training events **ρ = +0.36,
p = 0.22**. Nothing available before the holdout was spent would have revealed
it. So this explains the failure but could not have prevented it, and any
recency-weighted model motivated by it is a hypothesis drawn from the test set.
Fitting such a model on the training events and reporting the result would be
circular; it needs data none of this analysis has touched.

**Early-warning replay.** Recall **0.391** (9/23), average lead 95 minutes,
control false-positive rate 0.0081, with leave-one-event-out matching. The
declared exploratory target (recall ≥ 0.75) is not met.

The regime model behind this is now fitted on **training events only** (13
crises and their 13 matched controls, 55,406 of 98,026 rows); the other 20
events are labelled by the causal forward filter, which is inference rather
than fitting. Baum-Welch is unsupervised, so fitting on everything was not
label leakage in the supervised sense — but the regime boundaries were being
drawn using the holdout events' dynamics, and every number here is computed
from those boundaries. Closing it moved recall from 0.435 to 0.391 and the
control false-positive rate from 0.0072 to 0.0081. Both moved the way
removing an optimism moves things.

---

## Learned conditioning: the quantum walk as a differentiable layer

The negative result above — that nothing observable before onset predicts the
crisis shape — rests on fifteen hand-crafted features and thirteen events. That
is a strong claim tested weakly, so it is retested properly.

[`src/models/qrw_torch.py`](src/models/qrw_torch.py) reimplements the
subordinated walk as a PyTorch layer. A network emits `(θ, φ, tail_index)` from
a pre-onset sequence, the walk turns them into a terminal return distribution,
and gradients flow back through the unitary evolution. It reproduces the numpy
reference to `1e-12` at **every intermediate step**, passes
`torch.autograd.gradcheck`, and reports boundary leakage rather than silently
evolving a non-unitary walk.

The point of putting a walk inside a network is the bottleneck. `dsqw` has
20,869 parameters but only **three** at the point where the distribution is
decided; at a couple of hundred crisis events, that is the difference between a
model that can be fitted and one that memorizes.

**The ladder.** Four models, one target, one loss, one optimizer, one stopping
rule, the same seeds — so a difference between them is not a difference in
tuning effort:

| rung | parameters | conditioned on | isolates |
|---|---:|---|---|
| `unconditional` | 5 | nothing | the floor |
| `linear` | 55 | 10 hand-crafted statistics | the published negative result |
| `dsqw` | 20,869 (**3 at the bottleneck**) | temporal CNN → walk | whether learned features help |
| `direct` | 24,103 | the same CNN → softmax, **no walk** | whether the walk earns its place |

**Data.** 233 crisis events across seven assets (BTC, ETH, BNB, XRP, ADA, LTC,
SOL), all discovered by the same scan and acceptance rule. Two decisions differ
from the fingerprint pipeline and both were defects there:

- **The target is strictly after onset.** `build_crisis_library` measures its
  crisis window from onset−3h to onset+1h, so three quarters of what it calls
  the crisis is data a forecaster would already have. Here the input is the 180
  minutes before onset and the target the 180 minutes after, sharing no bar.
- **Splits are by calendar date, never by (asset, event).** On the 18 dates BTC
  and ETH share, severities correlate at **r = 0.78**; splitting per event would
  leak most of the answer across the boundary while looking independent.

**Uncertainty.** [`src/models/conformal.py`](src/models/conformal.py) fits
distribution-free multiplicative intervals by split conformal, using the
finite-sample level `⌈(n+1)(1−α)⌉/n` rather than the plain empirical quantile.
The intervals are directly comparable to the 20% tolerance: an interval needing
a factor of 1.6 says the model is ±60% wide where the tolerance asks for ±20%.
Conformal assumes exchangeability, which this project has already measured to
fail (severity drift ρ = +0.44), so the residual drift is reported next to the
coverage rather than the guarantee being asserted.

### Results on 233 events, five seeds per cell

Validation, 51 events. Every rung trained on CRPS; the tail-weighted arm is
below.

| rung | val CRPS | median VaR gap | median ES gap | within 20% |
|---|---:|---:|---:|---:|
| `unconditional` | 0.01990 | 26.0% | 74.0% | 3.9% |
| `linear` | 0.02002 | 45.1% | 44.2% | 14.1% |
| **`dsqw`** | 0.01978 | **25.4%** | **32.3%** | **22.0%** |
| `direct` | **0.01970** | 40.9% | 33.3% | 14.1% |

**No rung meets tolerance.** The best, `dsqw`, places 22.0% of events inside
±20% on both VaR95 and ES95, which means 78% fail. Conditioning on a learned
representation of the pre-onset window does not solve the problem the
hand-crafted features could not.

### What this actually delivers: an interval that holds

Every arm fails the point-forecast test — the best is 11 of 51 within ±20%. That
was the right question to ask and the wrong one to stop on. A risk desk does not
need a point estimate trustworthy to a fifth; it needs a range, and it needs the
range to hold. Restated that way there **is** a deliverable (`make intervals`).

51 validation events in date order, target coverage 80%:

| arm | median point gap | coverage | interval | residual drift |
|---|---:|---:|---:|---:|
| `historical` | 78.3% | 71.8% | ±740% | ρ=+0.48, p<0.001 |
| `garch` | 77.5% | 76.9% | ±705% | ρ=+0.52, p<0.001 |
| `ewma_normal` | 67.8% | 76.9% | ±672% | ρ=+0.43, p=0.002 |
| `gbm` | 68.5% | 74.4% | ±538% | ρ=+0.62, p<0.001 |
| `climatology` | 40.9% | 82.1% | ±78.9% | ρ=−0.19, p=0.19 |
| **`unconditional`** | **26.0%** | **82.1%** | **±79.0%** | ρ=−0.19, p=0.17 |
| `dsqw` | 25.5% | 79.5% | ±104.3% | ρ=+0.02, p=0.87 |

**The standard risk models need a ±700% interval to be honest.** To cover 30-minute
crisis losses 80% of the time, GARCH must say "somewhere between −1% and −60%".
The fixed subordinated-QRW distribution says −4.2% to −13.4% and covers 82% of
the time — a **nine-fold narrower** interval at the same validated coverage.
That is the project's one operationally useful output.

**And the classical arms' guarantee is void, not merely wide.** Their residuals
drift significantly (ρ = +0.43 to +0.62, every p ≤ 0.002): the errors grow
through the validation period, so exchangeability fails and split conformal
promises 80% while delivering **35–42%**. The prior-carrying arms show no
significant drift (p ≥ 0.17) and their split intervals hold. A GARCH-plus-
conformal risk system on this data would be quietly broken, and only the drift
diagnostic reveals it.

**`unconditional` is the deliverable, and the walk earns it.** Against
`climatology` — the same prior, no walk — it gives the same interval width
(±79.0% against ±78.9%) with a far better centre (26.0% against 40.9% median
gap). Same range, better placed. `dsqw` centres marginally better still (25.5%)
but needs a ±104% interval to do it: conditioning on the event improves the
point and costs calibration, which is the honest trade rather than a free win.

### Four questions, fixed in source before the answers existed

Seven arms give 21 pairs. Testing all and reporting the winners is the
multiplicity failure this project keeps auditing for, so four comparisons were
written into [`calibrated_intervals.py`](scripts/calibrated_intervals.py) before
any pairwise number was computed, paired on the event and Holm-corrected across
exactly those four:

| question | result | events | Holm p |
|---|---|---:|---:|
| Does the walk beat the standard risk model? | **`unconditional` beats `garch`** | 43/51 | **<0.0001** |
| Does the walk alone beat a lookup table? | **`unconditional` beats `climatology`** | 39/51 | **<0.0001** |
| Does walk + learned encoder beat a lookup table? | `dsqw` beats `climatology` | 30/51 | 0.049 |
| Does conditioning on the event help at all? | **no difference detected** | 24/51 | 0.68 |

**The subordinated quantum walk is a better crisis model than GARCH and than
history, and conditioning it on pre-onset data adds nothing.** Those are the two
findings, and they are consistent with everything above: the walk's shape
constraint is what carries the result, while every attempt to make the forecast
event-specific has failed from the hand-crafted features onward.

The `dsqw` versus `climatology` margin sits at Holm p = 0.049 — it survives the
5% level by a hair and should be read as suggestive, not established. The two
strong results do not depend on it.

### The holdout, spent once: two claims replicate, the marginal one does not

The four comparisons were rerun on the 57-event test split — untouched data,
2023-11 to 2026-02, everything fixed beforehand and nothing adjusted afterwards
(`make holdout`). The script refuses a second scoring.

| question | validation | **holdout** | replicated |
|---|---|---|---|
| Walk beats GARCH? | 43/51, p<0.0001 | **50/57, Holm p<0.0001** | **yes** |
| Walk alone beats lookup table? | 39/51, p<0.0001 | **33/57, Holm p=0.0006** | **yes** |
| Walk + encoder beats lookup table? | 30/51, p=0.049 | 29/57, Holm p=0.52 | **no** |
| Conditioning helps? | 24/51, p=0.68 | 27/57, p=0.52 | no, both times |

**The two strong findings hold on data that had never been looked at.** The
fixed subordinated quantum walk gives a closer VaR95 than GARCH(1,1) on **50 of
57** held-out crises — a wider margin than on validation — and beats the
historical lookup table on 33 of 57. Both survive Holm correction across four
pre-specified tests.

**The marginal finding did not replicate, exactly as flagged.** `dsqw` beating
`climatology` sat at Holm p = 0.049 on validation and was reported as suggestive
rather than established; on the holdout it is p = 0.52. Had it been written up
as a result, the holdout would have overturned it. That is what the flag was for.

Interval widths on the holdout, target coverage 80%:

| arm | median gap | coverage | interval |
|---|---:|---:|---:|
| `garch` | 69.7% | 82% | ±706% |
| `historical` | 76.6% | 82% | ±676% |
| `ewma_normal` | 66.4% | 82% | ±623% |
| `gbm` | 69.4% | 82% | ±597% |
| `climatology` | 32.2% | 76% | ±60% |
| `unconditional` | 21.4% | 78% | ±73% |
| `dsqw` | **19.7%** | 78% | ±70% |

The walk-based arms are **roughly ten times narrower than GARCH** on held-out
data. Two honest qualifications: they land at 76–78% coverage against a nominal
80%, slightly under target where the classical arms reach 82%, so part of their
narrowness is bought by covering a little less. And `dsqw`'s median gap of 19.7%
sits just inside the 20% tolerance, but the paired tests place it
indistinguishable from `unconditional`, so that number should not be read as the
learned encoder having earned anything.

### Moving the measurement point: the metric was wrong, and it was hiding a win

The holdout claim was measured at exactly one place — the 95th percentile, under
one scoring rule. `make robustness` moves both, on validation only, with nothing
refitted: the walk is fitted by CRPS over a whole distribution, so its
parameters do not depend on the level, and the GARCH sample is drawn once and
every level read off the same draw.

**Swept by tail level under the original metric, the claim reverses at VaR99:**

| level | vs GARCH | vs lookup table | walk ÷ realized |
|---|---|---|---:|
| VaR99 | 16/51 — **GARCH wins** | 10/51 — **lookup wins** | 2.12× |
| VaR95 | 43/51 — walk wins | 39/51 — walk wins | 1.14× |
| VaR90 | 46/51 — walk wins | 27/51 — walk wins | 0.82× |

The signed ratios say what happened. At VaR99 the walk **overstates** the loss by
2.12×; GARCH wins there while **understating** it by 3.4× (ratio 0.29). That is
not a coincidence, it is the metric: `|f − r| / |r|` is capped at 1.0 for a model
that understates and unbounded for one that overstates, so it structurally
rewards predicting too little risk. An arm forecasting *no loss at all* scores
1.0 and beats an arm overstating threefold, which scores 2.0. For a risk model
that ranking is backwards, and
[`tests/test_pinball_loss.py`](tests/test_pinball_loss.py) pins it as an
executable fact rather than an argument.

Two further problems with what the old metric compares against. The "realized
VaR" label is formed from 150 **overlapping** 30-minute returns inside a
180-minute window — about five independent observations, so no quantile below
20% is estimable from it, and a block split-half puts the label's disagreement
with itself near **140% at every level**. The fitting rule (CRPS) is proper while
the evaluation rule was not.

**The pinball loss fixes all three.** It is the rule a quantile is *defined* by,
it scores against all the returns so the unmeasurable label is never formed, and
it penalises understatement (1−τ) against overstatement (τ) — at VaR99, 99 times
harder. Rescored, with Holm applied across the full family of 12 tests:

| level | vs GARCH | vs lookup table |
|---|---|---|
| VaR99 | **41/51, p<0.0001 — walk wins** | 13/51, p=0.039 — lookup wins |
| VaR95 | **44/51, p<0.0001 — walk wins** | 39/51, p=0.041 — walk wins |
| VaR90 | **45/51, p<0.0001 — walk wins** | 27/51, p=0.79 — no difference |

**Against GARCH the walk now wins at every level swept.** The VaR99 reversal was
an artifact of the metric, not a property of the model.

**This metric was chosen after seeing the failure, and that has to be stated.**
Three things keep it from being a rescue. The asymmetry defect is provable
without looking at any data. The proper rule was always the consistent choice,
since the model is *fitted* with one. And an independent criterion that nothing
was selected on — exceedance coverage, the standard VaR backtest — agrees:

| target | GARCH | lookup table | **walk** |
|---|---:|---:|---:|
| 1% | 13.9% (z = +20.7) | 2.1% (z = +1.8) | **0.3%** (z = −1.1) |
| 5% | 18.5% (z = +9.9) | 4.0% (z = −0.8) | **5.5%** (z = +0.3) |
| 10% | 22.0% (z = +6.4) | 6.8% (z = −1.7) | **13.3%** (z = +1.7) |

GARCH breaches its own 1% VaR on **13.9%** of windows — fourteen times its
nominal rate, and decisively rejected at every level. The walk and the lookup
table are both within about two standard errors of target everywhere (z computed
on ~255 independent observations, not the 7,650 overlapping ones). By the
criterion a regulator would actually apply, GARCH is not a competitive arm at all.

**What does not survive: the walk still does not clearly beat a lookup table.**
Under the proper rule that comparison wins at VaR95, loses at VaR99, and is a
coin flip at VaR90. The climatology control was built to deflate exactly this
claim and it continues to do its job. The honest summary is that the walk
decisively beats the standard risk model and does **not** decisively beat a
median of past crises.

**The holdout is not re-opened.** It was spent once, at VaR95, under the old
metric, and that result stands as scored. None of the pinball numbers above have
been taken to held-out data, so they are validation-grade evidence and are
labelled as such in
[`reports/track_b/robustness_sweep.json`](reports/track_b/robustness_sweep.json).

### Against the standard risk models

Until now this project could not answer the first question anyone asks — why a
quantum walk rather than GARCH. The classical baselines existed with unit tests
and had never been put on the forecasting task. They are now, on the same 51
validation events, the same 180-minute observable window, the same estimator and
the same tolerance (`make baselines`):

| arm | sees | median VaR gap | median ES gap | within 20% |
|---|---|---:|---:|---:|
| `historical` | pre-onset window | 78.3% | 78.3% | 1/51 |
| `garch` GARCH(1,1) | pre-onset window | 77.5% | 74.5% | 3/51 |
| `gbm` | pre-onset window | 68.5% | 70.5% | 1/51 |
| `ewma_normal` RiskMetrics | pre-onset window | 67.8% | 63.9% | 3/51 |
| **`climatology`** | **training crises only** | **40.9%** | **36.2%** | **5/51** |
| `unconditional` | training crises only | 26.0% | 74.0% | 2/51 |
| `direct` | both, no walk | 40.9% | 33.3% | 7/51 |
| **`dsqw`** | **both, through the walk** | **25.4%** | **32.3%** | **11/51** |

**Most of the quantum advantage over GARCH is not quantum.** `climatology` — the
median realized VaR95 and ES95 across the 125 training crises, a lookup table
with no model and no walk — roughly halves GARCH's error. The standard risk
models are conditioned only on a calm run-up and extrapolate it; simply knowing
how large crises usually are beats all of them. That control is what keeps the
comparison honest, and without it the table would support a claim it cannot.

**What the walk adds is what is left over, and it is real.** Against
`climatology`, which carries the identical prior, `dsqw` cuts the median VaR gap
from 40.9% to 25.4% and more than doubles the pass rate, 11 of 51 against 5.
`direct` — the same encoder and the same prior with the walk removed — lands on
climatology's VaR gap exactly (40.9%), so on this metric the encoder without the
walk recovers nothing beyond the lookup table.

Standard risk models are not built for this and it shows: GARCH fitted on 180
calm minutes cannot anticipate a crash, which is the honest reading rather than
a defect in the implementation.

### Does the quantum bottleneck earn its place? A powered answer

Five seeds was not enough to say, so `dsqw` and `direct` were rerun at **20
seeds** under identical settings ([`dsqw_vs_direct_powered.json`](reports/track_b/)).
The answer is specific, and it is not the flattering one:

| metric | `dsqw` | `direct` | Mann-Whitney p | verdict |
|---|---:|---:|---:|---|
| within 20% | 0.1667 | 0.1647 | 0.946 | **tied** |
| median VaR gap | **0.2788** | 0.4239 | **0.0098** | dsqw |
| median ES gap | 0.3772 | 0.3379 | 0.218 | tied |
| CRPS | 0.0198 | **0.0197** | **0.0060** | direct |

**The five-seed reading was wrong, and more seeds caught it.** At five seeds
`dsqw` appeared to lead on pass rate 22.0% to 14.1%. At twenty they are 16.7%
and 16.5% — the eight-point gap was seed noise, and a claim built on it would
have been false. The earlier numbers are left in the table above as the record
of what five seeds showed.

**What survives is sharper than a pass rate.** The bottleneck reduces variance
decisively: the standard deviation of the median VaR gap is **0.048 for `dsqw`
against 0.187 for `direct`, a 3.85× ratio, Levene p = 0.0001**. Paired by seed,
`dsqw` gives the smaller VaR gap on **14 of 20** runs (Wilcoxon p = 0.0064).
That is exactly what a three-parameter physical constraint is supposed to buy,
and it is the strongest architectural result here.

**The two models fail differently, and coherently.** The free decoder wins plain
CRPS (p = 0.0060) while losing median VaR gap (p = 0.0098): it fits the bulk of
the distribution better and places the tail worse. Constraining the shape to a
subordinated quantum walk trades bulk fit for a tail that stays sensible — which
is the trade a physics-informed prior is meant to make, stated as a measurement
rather than a hope.

Early stopping selected epochs 9 to 144 out of a 400 budget, so the budget was
not the binding constraint.

**Three selection criteria, three answers.** The tail-weighted score was
declared as the criterion before any result was seen, because VaR95 and ES95
live in the lowest five percent. It turns out unable to separate the rungs at
all — every cell falls in 0.00131–0.00133, inside the seed spread — at both 87
and 233 events, so the degeneracy is robust rather than a fluke. Plain CRPS
selects `direct` by 0.00008, less than one seed standard deviation. The risk
metrics favour `dsqw`. None of the three is decisive, and the disagreement is
reported rather than resolved by adopting whichever criterion is convenient.

**Training directly on the tail score is worse for everything, including the
tail.** Every rung degrades: `dsqw` goes from 22.0% to 1.2% within tolerance.
The bottom five percent of 150 target returns is about seven observations, which
is too little gradient signal to train on. That reproduces at both sample sizes.

**How wrong the forecast can be, without assuming a distribution.** Split
conformal on the validation residuals:

| coverage | interval | against a 20% tolerance |
|---|---|---|
| 80% | forecast ×/÷ 2.29 | ±129% |
| 90% | forecast ×/÷ 3.89 | ±289% |

An 80% interval six times wider than the tolerance is the sharpest single
statement of where this stands. And it is optimistic: conformal assumes
exchangeability, and the validation residuals drift (Spearman **ρ = +0.288,
p = 0.041**), the same non-stationarity that broke the scenario holdout.

**Disclosure on the learned-conditioning test split.** A four-epoch smoke run of
the training script was invoked with `--score-test`, so one number from an
essentially untrained model has been seen: 83.4% median VaR gap, 0 of 57. It
says nothing about a trained model, but it was seen, and the split is no longer
untouched. `train_dsqw.py` now refuses a second scoring without
`--rescore-spent-holdout`, the same guard the scenario holdout carries.

### Early warning, where the sample is not the limit

The scenario task is capped by the number of events; the per-minute task is not
— 452,603 supervised samples across the same 233 events, 1.5% positive. Four
arms on identical samples and splits. Average precision is the headline; at a
1.5% base rate, accuracy is meaningless and ROC-AUC is flattered by the negative
class.

| model | avg precision | lift over base | ROC-AUC | recall @ 1% alerts |
|---|---:|---:|---:|---:|
| `prevalence` | 0.0148 | 1.00 | 0.500 | 1.1% |
| **`volatility`** | **0.0664** | **4.50** | **0.762** | **11.7%** |
| `logistic` | 0.0502 | 3.40 | 0.710 | 5.2% |
| `temporal_cnn` | 0.0425 | 2.88 | 0.725 | 5.2% |

**A one-line classical statistic beats the 20,000-parameter network, and beats
it clearly.** Realized volatility over the last 30 minutes reaches 4.5× the base
rate; the temporal CNN reaches 2.88×, below even logistic regression on
hand-crafted features. On the sample size that was supposed to remove the
constraint, the deep model is the worst of the three signals.

**The network is not handicapped by its inputs.** Global standardization is an
affine map applied per feature, so within-window dispersion — exactly what the
volatility baseline measures — survives it up to a constant factor. The network
receives the winning statistic's information and does not recover it.

**Nor by its training budget.** Tripling it to 60 epochs moves average precision
from 0.0425 to 0.0436, inside the noise, and early stopping selected epochs
**0, 0 and 28** across three seeds. Two of three runs were at their best after a
single pass and never recovered: with 3,750 training positives against 20,000
parameters, whatever the encoder can extract it extracts immediately, and then
it fits the sampled negatives instead. Both candidate explanations for the loss
are now eliminated by measurement, so the finding stands as it is — on the one
task where sample size stopped being the constraint, a one-line classical
statistic beats the network.

**Every honest expansion has moved the numbers down.** Each time the sample grew,
the earlier figure proved optimistic:

| | 4 events | 12 events | 23 events |
|---|---:|---:|---:|
| in-sample within 20% | 3/4 | 7/12 | 10/17 |
| early-warning recall | 0.25 | 0.583 | 0.435 |
| out-of-sample median VaR gap | — | 15.4% (n=2) | 19.6% (n=4) |
| out-of-sample median ES gap | — | 5.9% (n=2) | 36.0% (n=4) |

The out-of-sample rows track `amplified_median`, the protocol selected at the
time. At two validation events its 5.9% ES gap looked close to tolerance; at
four it was 36.0%. That reversal is why the current protocol is selected on 13
training events rather than on the validation set at all.

Every figure in this table was measured with the sampled risk estimator and is
kept as the historical record. The current estimator is closed-form, and it
moved in-sample reproduction to 15/17 without any change to the model.

**What does not work yet.**

1. **There is no demonstrated event-specific forecasting skill.** The protocol
   that survives selection ignores the target event entirely. Everything that
   used the target — precursor magnitude, analog matching — measurably made the
   forecast worse.
2. **Analog matching has no headroom left to recover.** A cheating oracle beats
   no matching at all by one event out of thirteen, so a better similarity
   metric is not the open problem. What would have to improve is the ability to
   predict a crisis coin at all, and nothing pre-onset does that here.
3. **The early-warning replay does not reach its target.** Recall 0.391 against
   a declared 0.75. The regime-label leak that inflated it is closed; what is
   left is a genuine shortfall, not an artefact.
4. **The held-out test failed, 0 of 6.** Including 0 of 2 on the events that had
   never been touched. The holdout is spent and cannot answer another question.

Full findings: [`AUDIT_REPORT.md`](AUDIT_REPORT.md). Plan:
[`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md).

---

## Quick start

```bash
pip install -r requirements.txt
make all          # import -> ... -> backtest -> finalize -> audit -> validate
make scan         # discover crisis events on all seven assets
make learned      # ladder, baselines, calibrated intervals, early warning
make dashboard    # Streamlit crisis monitor (or: start.bat on Windows)
make test
```

`make all` downloads its own data from Binance Vision. Nothing under `data/` or
`results/` is tracked in git.

---

## Pipeline

| Stage | Script | Produces |
|---|---|---|
| `import` | `track_b_import_data.py` | crisis-window 1-minute bars + import manifest |
| `regimes` | `track_b_phase1.py` | QRW features per minute, HMM regime labels (causal forward filter) |
| `fingerprints` | `build_crisis_library.py` | one QRW signature per crisis event |
| `calibrate` | `calibrate_crisis_library.py` | scenario coin `(θ, φ)` per fingerprint |
| `backtest` | `backtest_early_warning.py` | early-warning replay + control false-positive rate |
| `finalize` | `track_b_finalize.py` | gate audit, demo state, final checkpoint |
| `audit` | `analog_selection_audit.py` | leave-one-out protocol selection, training events only |
| `validate` | `scenario_validation.py` | out-of-sample score of the selected protocol |

Every stage writes a checkpoint under `reports/track_b/` carrying an explicit
`claim_level` and `validation_scope`. A failed gate exits non-zero.

---

## Layout

```
src/models/
  qrw_core.py            statevector + density-matrix DTQRW (verified unitary)
  coin_operators.py      coin operators; phase encoding and dephasing channel
  crisis_simulator.py    subordinated QRW, joint calibration, scenario paths
  crisis_fingerprinter.py QRW signature extraction from a crisis window
  regime_classifier.py   QRW features -> HMM regimes (causal filter)
  gaussian_hmm.py        in-repo diagonal-Gaussian HMM (Baum-Welch, Viterbi)
  event_split.py         purged matched controls, chronological event split
  classical_rw.py garch_model.py gbm_model.py   baselines
src/governance/          claim-level policy enforced at runtime
src/data/                artifact provenance (content-addressed feature cache)
src/dashboard/           Streamlit crisis monitor
notebooks/               numerical verification of the DTQRW formalism
docs/theory/             formalism, variance scaling, market mapping,
                         and the differentiable-walk derivation
```

Learned conditioning lives alongside, not inside, the classical pipeline:

```
src/models/
  qrw_torch.py           the walk as a PyTorch layer; matches numpy to 1e-12
  dsqw.py                encoder, the four ablation rungs, proper scores
  conformal.py           distribution-free intervals + exchangeability check
scripts/
  discover_crisis_events.py   scan any symbol for crises
  build_ml_dataset.py         per-event windows, split by date
  build_ews_dataset.py        per-minute windows for early warning
  train_dsqw.py               the ladder, conformal, guarded test scoring
  train_ews.py                deep early warning vs classical baselines
```

## Data

1-minute klines from [Binance Vision](https://data.binance.vision) (public, no
licence constraint). The scenario pipeline runs on BTCUSDT: 99,360 bars across
23 crisis windows spanning 2017-08 to 2025-10, complete coverage with no
zero-volume bars. The learned-conditioning lane adds six more assets.

| asset | events | first traded |
|---|---:|---|
| BTCUSDT | 23 | 2017-08 |
| ETHUSDT | 35 | 2017-08 |
| BNBUSDT | 29 | 2017-11 |
| XRPUSDT | 41 | 2018-05 |
| ADAUSDT | 38 | 2018-04 |
| LTCUSDT | 41 | 2017-12 |
| SOLUSDT | 26 | 2020-08 |
| **total** | **233** | 99 distinct dates |

**Events are discovered, not remembered.** `scripts/discover_crisis_events.py`
screens every day an asset has traded on daily bars, then measures each
resulting cluster on one-minute bars using worst forward-30m, the same statistic
`detect_crisis_onset` uses. A cluster is accepted at or below -7.76 percent, the
weakest of the four events this project started with. Windows are a uniform
three days centred on the worst 30-minute move. The same rule and threshold
apply to every asset.

**233 events are not 233 independent observations.** Crises are largely
market-wide: 233 events fall on only 99 distinct dates, and on the 18 dates
BTCUSDT and ETHUSDT share, severities correlate at r = 0.78. Every split in the
learned-conditioning lane is therefore by date, not by (asset, event). Counting
asset-event pairs as independent is the easiest way to overstate a sample here,
and this project does not.

The scan rediscovered all twelve hand-picked events with matching measurements,
and found eleven more that were not on the list, including one in 2025 the
author had no knowledge of. Two hand-written entries had already turned out not
to be crashes at all. A remembered name is not evidence.

| split | n | span |
|---|---:|---|
| train | 13 | 2017-08 to 2021-02 |
| validation | 4 | 2021-04 to 2021-12 |
| final test | 6 | 2022-05 to 2025-10 |

**The split is frozen and hash-verified.** `load_frozen_split` checks the
manifest against its own hash on every read, so an edited manifest cannot move
an event out of the holdout. At 23 events the manifest reports
`claim_level: VALIDATION_ELIGIBLE` and
`reporting_mode: aggregate_metrics_with_event_intervals`. Both are permissions,
not results.

**Holdout hygiene.** Four of the six final-test events were computed and seen
during earlier in-sample runs, before the split filter existed; two
(`crisis_2024_01_03`, `crisis_2025_10_10`) have never been touched. The split
was not adjusted to avoid this, since choosing a holdout to suit the author is
what freezing exists to prevent. Any final-test report must separate the two
clean events.

Each event also yields a negative control: the lowest-volatility non-onset day
inside its window. These are adjacent days rather than embargo-separated
periods, so the control false-positive rate is optimistic.

## History

Two branches were removed on 2026-07-27 and preserved under the git tag
`legacy-tick-and-vn`: a Vietnam market data lane (reached `decision: NO_GO` on
licensing) and a tick-direction prediction lane. Recover with
`git show legacy-tick-and-vn:<path>`.
