# 🧪 Experiments

All results below are produced by `scripts/exp_medal.py`, `scripts/exp_country.py`, `scripts/exp_sport.py`
and `scripts/train.py`. Raw numbers: `artifacts/reports/*.json`. Every experiment is also a W&B run
(groups `medal-experiments`, `country-experiments`, `sport-experiments`, `pipeline`).

**Shared protocol (unless stated):** pre-Games features only · 80/20 **group** hold-out · 5-fold
StratifiedGroupKFold on the 80 % (8,887 athletes), groups = NOC × discipline · positive rate 18.1 % ·
seed 42. Metrics: ROC-AUC, PR-AUC (baseline = 0.181), log-loss, Brier, ECE (10 bins).

---

## Summary of findings

| # | Experiment | Key result |
|---|---|---|
| E1 | Baselines | country prior alone: AUC 0.594; full logistic regression: 0.684 |
| E2 | **Split leakage** | random CV AUC **0.876** vs grouped CV **0.681**: teammates leak labels (+0.195 optimism) |
| E3 | Model zoo (8 models) | XGBoost 0.689 / ExtraTrees 0.696 best single models; MLP worst (0.631) |
| E4 | Feature ablation | removing target encoding *improves* AUC (0.681 → 0.701), which exposed the encoder leak |
| E4b | **Leakage-aware target encoding** | GroupTargetEncoder: best PR-AUC/log-loss/Brier for all models; XGBoost AUC 0.691 → **0.712** |
| E5 | Optuna HPO (60 trials) | tuned LightGBM CV AUC **0.715**, log-loss 0.432 (from 0.698 / 0.481) |
| E6 | Class imbalance | re-weighting doesn't help ranking and hurts calibration → no re-weighting |
| E7 | Stacking & calibration | stack ≈ best single on AUC, best log-loss (0.430) & ECE (0.015); isotonic *hurts* |
| E8 | Hold-out + slices | PodiumNet AUC 0.710, PR-AUC 0.383, precision@100 = 0.57 (3.2× base rate); weak on Africa / team sports |
| E9 | SHAP | team membership, squad depth, field size, discipline rate dominate; bio-text topics contribute |
| C1 | Country forecaster | exposure-offset blend: MAE **2.54**, Poisson dev. **2.31** (beats all GBM/GLM/hurdle variants and baselines) |
| C2 | Conformal intervals | empirical coverage 78.6 % / 88.8 % for 80 % / 90 % targets |
| S1 | SportMatch | balanced LR + continent: balanced acc. **0.250** (3.5× chance), macro top-3 recall **0.563** |
| K1 | Clustering | k = 5 selected: best bootstrap stability (ARI 0.52) and DB-index elbow |
| M1 | Live drift monitoring | PSI caught a real training/serving skew in the API (bio_completeness PSI 3.78 → 0.04 after fix) |

---

## E1 · Baselines

| Model | ROC-AUC | PR-AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|
| Constant prior | 0.500 | 0.181 | 0.473 | 0.148 |
| Discipline medal rate | 0.546 | 0.189 | 0.485 | — |
| Smoothed country medal rate | 0.594 | 0.241 | 0.476 | — |
| Logistic regression, all features | **0.684** | **0.293** | **0.458** | **0.144** |

**Takeaway.** The country an athlete represents carries real signal, but most of the predictable
variation needs the full feature set. Pre-Games medal prediction without historical results is hard:
AUC ≈ 0.70 is a realistic ceiling for this data.

## E2 · Validation leakage: random vs grouped CV (LightGBM)

| CV scheme | ROC-AUC | PR-AUC | Log-loss |
|---|---:|---:|---:|
| StratifiedKFold (random) | 0.876 | 0.693 | 0.308 |
| StratifiedGroupKFold (NOC × discipline) | 0.681 | 0.304 | 0.510 |
| **Optimism** | **+0.195** | | |

**Takeaway.** In team events every member of a squad shares the label. With random folds the model memorises
"USA water polo = medal" from teammates. All subsequent experiments use grouped CV.

## E3 · Model zoo (grouped 5-fold CV, naive target encoding)

| Model | ROC-AUC | PR-AUC | Log-loss | Brier | Fit (s) |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.684 | 0.293 | 0.458 | 0.144 | 10.7 |
| Random forest | 0.680 | 0.293 | 0.448 | — | 8.4 |
| **Extra trees** | **0.696** | 0.301 | **0.441** | — | 8.8 |
| HistGradientBoosting | 0.671 | 0.291 | 0.546 | — | 17.7 |
| LightGBM (default) | 0.681 | 0.304 | 0.510 | 0.149 | 16.6 |
| **XGBoost** | 0.689 | **0.316** | 0.484 | — | 22.4 |
| CatBoost | 0.667 | 0.295 | 0.519 | — | 15.8 |
| MLP (128-64) | 0.631 | 0.266 | 0.736 | — | 22.5 |
| Soft vote (all 8) | 0.695 | 0.312 | 0.456 | — | — |

Default boosters over-fit (log-loss > 0.5). The MLP is the weakest on 9k tabular rows, as expected.

## E4 · Feature-group ablation (LightGBM, Δ vs full)

| Variant | ROC-AUC | Δ AUC | PR-AUC |
|---|---:|---:|---:|
| Full | 0.681 | — | 0.304 |
| − target encoding | **0.701** | **+0.020** | 0.315 |
| − text (bio NLP) | 0.674 | −0.007 | 0.293 |
| − physical (age, height, z-scores, gender) | 0.681 | −0.000 | 0.309 |
| − delegation | 0.682 | +0.002 | 0.301 |
| − discipline structure | 0.673 | −0.008 | 0.290 |
| − profile | 0.680 | −0.001 | 0.305 |
| − participation (events, team, alternate) | **0.664** | **−0.017** | 0.285 |
| text only (+ categorical) | 0.602 | −0.079 | 0.232 |
| SVD dim 8 / 32 / 64 (vs 16) | 0.678 / 0.678 / 0.675 | ≈ −0.003 | — |

**Takeaways.** Participation and discipline structure matter most. The bio text adds a little, and on
its own it is weakly predictive (AUC 0.60): a fuller biography goes with more established athletes.
Physical attributes add almost nothing *on top of* the other features. The surprising **+0.020 from
removing target encoding** led to E4b.

## E4b · Leakage-aware target encoding

`TargetEncoder` (sklearn) cross-fits with plain KFold, so the encoding of an athlete is built from
teammates in other folds who share their label. The model learns to over-trust it, and that fails
on unseen squads. `GroupTargetEncoder` cross-fits with GroupKFold on NOC × discipline.

| Model | Encoding | ROC-AUC | PR-AUC | Log-loss | Brier |
|---|---|---:|---:|---:|---:|
| LightGBM | naive | 0.687 | 0.306 | 0.508 | 0.149 |
| LightGBM | none | **0.701** | 0.315 | 0.482 | 0.147 |
| LightGBM | **group-aware** | 0.698 | **0.324** | **0.481** | **0.145** |
| LogReg | naive | **0.684** | 0.293 | 0.458 | 0.144 |
| LogReg | none | 0.673 | 0.279 | 0.458 | 0.145 |
| LogReg | **group-aware** | 0.675 | 0.290 | **0.453** | **0.143** |
| XGBoost | naive | 0.691 | 0.309 | 0.484 | 0.147 |
| XGBoost | none | 0.704 | 0.324 | 0.461 | 0.144 |
| XGBoost | **group-aware** | **0.712** | **0.334** | **0.453** | **0.141** |

The group-aware encoder is the default from here on. A unit test
(`test_group_target_encoder_never_sees_own_group`) guards the property.

## E5 · Hyper-parameter optimisation (Optuna TPE → W&B)

* 60 trials, 3-fold grouped CV with **cached preprocessing** (the HPO only touches the booster), each trial
  logged to the W&B run `E5-lightgbm-hpo`. The same space is available as a native W&B Bayesian sweep
  (`configs/sweep_lightgbm.yaml`).
* Best-so-far 3-fold AUC by trial: 0.650 (t0) → 0.670 (t6) → 0.671 (t12) → **0.674** (t30, no further gain).
* Best: `n_estimators=300, learning_rate=0.022, num_leaves=12, min_child_samples=54, subsample=0.65,
  colsample_bytree=0.35, reg_lambda=0.14, reg_alpha=0.09`. Strong row/column sub-sampling and few
  leaves: the model needed **more regularisation**.
* Parameter importance (fANOVA): reg_lambda 0.25 · learning_rate 0.18 · min_child_samples 0.15 ·
  n_estimators 0.15 · subsample 0.09 · colsample 0.08 · reg_alpha 0.07 · num_leaves 0.03.

| LightGBM | ROC-AUC | PR-AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|
| default (group TE) | 0.698 | 0.324 | 0.481 | 0.145 |
| **tuned** (5-fold) | **0.715** | **0.337** | **0.432** | **0.137** |

## E6 · Class imbalance (18 % positives)

| Strategy | ROC-AUC | PR-AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|
| none | 0.698 | 0.324 | 0.481 | **0.145** |
| class_weight = balanced | 0.698 | 0.328 | 0.486 | 0.156 |
| scale_pos_weight = √(neg/pos) | **0.702** | **0.329** | **0.469** | 0.145 |

Re-weighting barely changes ranking and distorts probabilities (balanced: Brier 0.156). The product
shows probabilities, so we keep unweighted training and pick decision thresholds afterwards (E8).

## E7 · Ensembles and calibration (grouped 5-fold CV, nested)

| Method | ROC-AUC | Log-loss | ECE |
|---|---:|---:|---:|
| tuned LightGBM alone (uncalibrated) | **0.715** | 0.432 | 0.027 |
| soft vote of 6 bases | 0.708 | 0.438 | 0.034 |
| stack: LR on 6 bases | 0.713 | 0.430 | 0.015 |
| stack: LightGBM + ExtraTrees | 0.714 | **0.429** | 0.014 |
| **stack: LightGBM + XGBoost + ExtraTrees + LogReg** (production) | 0.712 | 0.430 | 0.015 |
| stack: LightGBM + LogReg | 0.711 | 0.431 | **0.011** |
| stack: LightGBM + CatBoost + LogReg + MLP | 0.707 | 0.433 | 0.017 |

Calibration applied after the stack (nested CV):

| Calibrator | ROC-AUC | Log-loss | ECE |
|---|---:|---:|---:|
| **none** (LR meta-learner) | **0.713** | **0.430** | **0.015** |
| Platt | 0.709 | 0.433 | 0.016 |
| Isotonic | 0.700 | 0.471 | 0.017 |

**Takeaways.** Stacking does not raise AUC above the tuned LightGBM. It does halve the calibration
error (0.027 → 0.015), and it gives the UI a "model agreement" uncertainty signal. Extra calibration
on top of an LR meta-learner is redundant, and isotonic over-fits (its step function produces
extreme 0/1 probabilities, which log-loss punishes). Production: 4-base stack, no extra calibrator.
Learned meta-weights on the full data: LightGBM 0.63 · LogReg 0.14 · ExtraTrees 0.07 · XGBoost 0.06.

## E8 · Untouched 20 % hold-out (2,226 athletes, 2,056 groups never seen)

| Model | ROC-AUC | PR-AUC | Log-loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| **PodiumNet** (production stack) | 0.710 | 0.383 | 0.426 | 0.135 | 0.033 |
| PodiumNet + isotonic | 0.707 | 0.338 | 0.426 | 0.135 | **0.020** |
| PodiumNet + Platt | 0.710 | 0.383 | 0.426 | 0.135 | 0.032 |
| tuned LightGBM alone | **0.724** | **0.402** | **0.424** | **0.134** | 0.038 |
| XGBoost | 0.710 | 0.373 | 0.444 | 0.138 | 0.051 |
| ExtraTrees | 0.679 | 0.346 | 0.440 | 0.139 | 0.043 |
| LogReg | 0.699 | 0.336 | 0.437 | 0.139 | 0.036 |

* **Honest note.** On this single hold-out the tuned LightGBM is slightly better than the stack
  (+0.014 AUC). With about 400 positives the AUC standard error is roughly 0.013, so the gap is about
  1 SE. Over the 5 CV folds the two are tied. We keep the stack for its better calibration and its
  uncertainty output. Switching to a single LightGBM is one line (`PodiumNet(bases=("lightgbm",))`).
* **Decision usefulness.** Precision@100 = **0.57** and precision@500 = **0.32**, against an 18 % base
  rate (3.2× and 1.8× lift). The F1-optimal threshold chosen on training OOF is 0.18. On the hold-out
  it gives F1 = 0.38, against 0.10 at the default 0.5 threshold.
* **Reliability (hold-out):**

| Predicted bin | n | mean predicted | observed |
|---|---:|---:|---:|
| 0.0–0.1 | 622 | 0.061 | 0.043 |
| 0.1–0.2 | 899 | 0.148 | 0.189 |
| 0.2–0.3 | 417 | 0.242 | 0.233 |
| 0.3–0.4 | 192 | 0.342 | 0.286 |
| 0.4–0.5 | 74 | 0.447 | 0.459 |
| 0.5–0.6 | 21 | 0.541 | 0.952 |

The model is conservative at the top: its few > 50 % predictions almost always medal.

* **Slice analysis (fairness and failure modes):**

| Slice | n | AUC | base rate | mean prediction |
|---|---:|---:|---:|---:|
| Female | 1,096 | 0.687 | 0.195 | 0.176 |
| Male | 1,130 | 0.734 | 0.167 | 0.168 |
| Asia | 436 | 0.747 | 0.216 | 0.189 |
| North America | 357 | 0.763 | 0.269 | 0.196 |
| Europe | 920 | 0.639 | 0.177 | 0.168 |
| South America | 164 | 0.612 | 0.122 | 0.150 |
| Oceania | 133 | 0.572 | 0.211 | 0.216 |
| **Africa** | 209 | **0.406** | **0.010** | 0.104 |
| Individual athletes | 975 | **0.793** | 0.115 | 0.119 |
| Team-event athletes | 1,251 | 0.630 | 0.233 | 0.213 |

**Known limitations.** (1) African athletes in this hold-out almost never medalled (2 of 209), and the
model over-predicts them by 10 points. Their medals are concentrated in a few events, mostly distance
running, which delegation features cannot see. (2) Team-sport outcomes are decided squad by squad,
so whole groups are right or wrong together. (3) Women are slightly under-predicted (0.176 vs 0.195).
These are reported in the app's model card and in `features.md` → Responsible AI.

## E9 · Global explainability (mean |SHAP|, tuned LightGBM, hold-out)

| Rank | Feature | mean \|SHAP\| |
|---:|---|---:|
| 1 | team member | 0.310 |
| 2 | same-NOC teammates in discipline (squad depth) | 0.294 |
| 3 | athletes in discipline (field size) | 0.180 |
| 4 | discipline target encoding | 0.170 |
| 5 | delegation size (log) | 0.119 |
| 6 | athletes per medal event | 0.110 |
| 7 | bio-text topic #1 | 0.099 |
| 8 | delegation size | 0.092 |
| 9 | bio completeness | 0.083 |
| 10 | # disciplines entered by delegation | 0.082 |

SHAP summary plot: `artifacts/figures/shap_summary_medal.png` (also logged to W&B). Local SHAP
explanations are computed live for every prediction in the app.

---

## C1 · Country medal forecaster (206 NOCs, RepeatedKFold 5 × 3)

| Model | MAE | RMSE | Spearman ρ | Poisson dev. | MAE top-20 |
|---|---:|---:|---:|---:|---:|
| ∝ delegation size (ratio fit in-sample) | 2.634 | 7.270 | 0.817 | 2.551 | **13.27** |
| ∝ bottom-up Σp (ratio fit in-sample) | 2.621 | 7.162 | 0.825 | 2.472 | 16.83 |
| ∝ delegation size (CV) | 2.704 | 7.636 | 0.816 | 2.672 | 13.92 |
| ∝ bottom-up Σp (CV) | 2.726 | 7.621 | **0.826** | 2.572 | 17.87 |
| Poisson GLM | 3.343 | 10.690 | 0.800 | 3.339 | 23.08 |
| Random forest | 2.862 | 8.379 | 0.807 | 3.023 | 18.38 |
| LightGBM Poisson | 2.726 | 8.083 | 0.809 | 2.818 | 18.08 |
| LightGBM Tweedie (p = 1.3) | 2.773 | 8.314 | 0.796 | 3.364 | 18.52 |
| Hurdle (P(y>0) × E[y \| y>0]) | 2.804 | 8.091 | 0.794 | 3.046 | 18.49 |
| LightGBM Poisson + bottom-up feature | 2.853 | 8.424 | 0.812 | 2.949 | 18.68 |
| Ensemble GLM + LGBM + hurdle | 2.880 | 8.410 | 0.814 | 2.788 | 19.39 |
| ExposureGBM [delegation] | 2.601 | 7.344 | 0.815 | 2.431 | 16.16 |
| ExposureGBM [bottom-up] | 2.615 | 7.399 | 0.820 | 2.448 | 15.76 |
| **Blend ExposureGBM[deleg] + ExposureGBM[bottom-up]** (production) | **2.539** | **7.198** | 0.821 | **2.308** | 15.69 |

Gold medals: all exposure models land at MAE 1.05–1.08, against 1.10 for plain LightGBM Poisson and
1.50 for the GLM. The production blend scores MAE 1.078, ρ 0.711, deviance 1.317.

**Takeaways.**
1. With 206 rows, plain count GBMs and GLMs lose to "medals ∝ delegation size". The exponential link
   of the GLM explodes for the biggest teams.
2. **Exposure-offset Poisson GBMs** fix this. They inherit the strong proportional prior and learn
   only the rate correction, which gives the best MAE and deviance of all models.
3. The bottom-up signal (country-blind athlete model) is a second, partly independent exposure.
   Blending the two exposures gives the overall winner.
4. **Biggest residuals = real stories.** France (the host) is forecast at 88.6 against 64 actual: a
   host nation qualifies automatically in many events, so its delegation (601) is large without
   being proportionally strong. China wins 91 against 48 forecast and Great Britain 65 against 34.
   Both are highly "efficient" teams. All residuals are shown in the app's over/under-performer chart.

## C2 · Conformal prediction intervals

Normalised split-conformal: score = |y − ŷ| / √(ŷ + 1). Quantiles are computed out-of-fold, and
coverage is measured on a disjoint CV repeat.

| Target | q80 | q90 | Coverage @ 80 % | Coverage @ 90 % |
|---|---:|---:|---:|---:|
| Total | 1.13 | 2.07 | **78.6 %** | **88.8 %** |
| Gold | 0.78 | 1.15 | **80.6 %** | **87.9 %** |

Coverage is close to nominal. Example: USA total forecast 116.7, 90 % interval [94.2, 139.1],
actual 126.

---

## S1 · SportMatch (5,076 athletes with height, 14 disciplines with ≥ 40 athletes, 5-fold)

Prior baseline: top-1 0.392 (always "Athletics"), top-3 0.577, balanced accuracy 0.071, macro top-3 recall 0.214.

| Model | top-1 | top-3 | macro-F1 | balanced acc. | macro top-3 recall | log-loss |
|---|---:|---:|---:|---:|---:|---:|
| kNN (k=50) | 0.383 | 0.650 | 0.134 | 0.135 | 0.382 | 2.716 |
| LogReg multinomial | 0.408 | 0.677 | 0.087 | 0.111 | 0.379 | 1.858 |
| Random forest | 0.405 | 0.665 | 0.134 | 0.139 | 0.398 | 2.056 |
| LightGBM | 0.393 | 0.664 | 0.134 | 0.136 | 0.395 | 1.994 |
| MLP | 0.413 | 0.688 | 0.106 | 0.120 | 0.389 | 1.842 |
| LogReg + continent | 0.415 | **0.722** | 0.111 | 0.126 | 0.456 | **1.772** |
| LightGBM + continent | 0.408 | 0.706 | **0.178** | 0.169 | 0.444 | 1.900 |
| RF balanced + continent | 0.204 | 0.531 | 0.177 | 0.230 | 0.512 | 2.231 |
| LightGBM balanced + continent | 0.222 | 0.577 | 0.175 | 0.206 | 0.499 | 2.218 |
| **LogReg balanced + continent** (production) | 0.208 | 0.538 | 0.176 | **0.250** | **0.563** | 2.240 |

Extension: a KDE-Bayes classifier on age × gender alone over **all 45** disciplines reaches top-1 0.201
and top-3 0.358 (chance = 0.022).

**Takeaways.** Unweighted models mostly learn the majority class. A recommender should surface the
sports where a body type is *over-represented*, so the production model is class-balanced: 3.5× chance
balanced accuracy, and the correct sport is in its top 3 for 56 % of athletes on average across sports.
The UI also shows each sport's lift over the prior.

## K1 · Discipline archetypes (45 disciplines × 11 standardised features)

| k | K-Means silhouette | Davies-Bouldin | Ward silhouette | ARI (Ward vs K-Means) | GMM BIC | bootstrap ARI |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.163 | 2.02 | 0.133 | −0.03 | 1344 | — |
| 3 | 0.167 | 1.83 | 0.159 | 0.93 | 1290 | 0.44 |
| 4 | 0.178 | 1.42 | 0.178 | 0.74 | 1049 | 0.42 |
| **5** | 0.201 | **1.40** | 0.185 | 0.61 | 1077 | **0.52** |
| 6 | 0.214 | 1.12 | 0.211 | 0.66 | 1041 | 0.50 |
| 7 | 0.218 | 1.06 | 0.209 | 0.80 | 913 | — |
| 8–9 | 0.221–0.239 | 1.04–1.09 | ~0.21 | 0.61–0.67 | 977–1071 | — |

HDBSCAN (min cluster 3) finds 3 dense groups and labels 38 % of sports as noise, which confirms that
the structure is soft. **k = 5** is the most stable partition under bootstrap resampling, with a
clear Davies-Bouldin drop. Higher k only buys silhouette by splitting tiny groups. The automatically
named archetypes:

| Archetype | Disciplines |
|---|---|
| Team · Mass-field | 3×3 Basketball, Basketball, Cycling Track, Fencing, Football, Handball, Hockey, Rowing, Rugby Sevens, Volleyball, Water Polo |
| Open · Mass-field | Athletics, Badminton, Boxing, Canoe Sprint, Judo, Sailing, Swimming, Taekwondo, Weightlifting, Wrestling |
| Individual · Dominated · Niche | Archery, Breaking, BMX Freestyle/Racing, Mountain Bike, Cycling Road, Diving, Golf, Marathon Swimming, Modern Pentathlon, Skateboarding, Sport Climbing, Surfing, Trampoline, Triathlon |
| Veteran · Multi-event | Artistic Gymnastics, Beach Volleyball, Canoe Slalom, Equestrian, Shooting, Table Tennis, Tennis |
| Team · Youthful · Dominated | Artistic Swimming, Rhythmic Gymnastics |

PCA explains 21 % + 18 % of the variance in 2-D.

---

## M1 · Live monitoring: a real catch

During the post-deployment smoke test, 60 real athlete profiles were replayed through the public
`medal_probability` API. The PSI monitor flagged `bio_completeness` with **PSI 3.78 (major shift)**.
The API endpoint did not expose that input, so every API request used a constant 0.4: a genuine
training/serving skew. After adding the parameter, PSI fell to **0.042 (stable)**. The other inputs
stayed stable throughout (age 0.09, delegation size 0.03, n_events 0.00).

The `p_medal` PSI (0.26) is expected for that replay: the reference distribution is out-of-fold, while
the replayed athletes were in the training set of the deployed model, which is more confident on them.

---

## Reproduce

```bash
make experiments      # E1–E9, C1–C2, S1, K1  (≈ 25 min on 16 CPU cores)
make train            # production models + W&B artifacts/registry (≈ 70 s)
make sweep            # optional native W&B sweep (needs WANDB_API_KEY)
```
