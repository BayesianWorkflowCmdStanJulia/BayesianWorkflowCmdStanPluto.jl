# Todo

Parts of the book not (yet) covered by the notebooks, and results that deviate from the
book, by chapter. "Missing data" means the data are not in the book's repository
(`avehtari/Bayesian-Workflow`) or not otherwise at hand. Results from simulated data
naturally differ from the book's, because Julia's random numbers differ from R's;
these are only listed when the difference changes what the text says.

## Issues found in CmdStan.jl

* Fixed in CmdStan.jl 7.0.1: `reserve_run` now scans the directory once per model and
  method and then keeps a counter, so a reservation takes about 0.1 ms however many runs
  there are. The `cleanup` workaround below is no longer needed for speed, but still
  saves disk space. Original report:

  `reserve_run` (`src/run/stan.jl`) was slow when a model has many runs. For every new run
  it reads the whole `model.tmpdir` and then tries `k = 1, 2, ...`, checking each `k`
  against every file name. With `R` runs already in the directory (about 7 files each),
  one reservation costs about `R × 7R` string comparisons, so the total over many runs
  grows like `R³`. In the chapter 14 SBC notebooks (thousands of fits of one model) this
  turned a 20 s cell into one that did not finish in 20 minutes. Possible fix: scan the
  file names once, take the largest run number already used for that model and method,
  and use one more (or keep a counter in the `StanModel`). Workaround in the support
  package: `sbc_run(...; cleanup = true)` (the default) removes each run's files once
  its ranks are computed.

## Chapter 1: Bayesian theory and Bayesian practice

* Exercises: only 1.3(b) is worked.
* Deviation: the book's script `sexratio.R` passes `mu_a = 45.8`, while the text and the
  figure use 48.8; the notebook follows the text.

## Chapter 2: Statistical modeling and workflow

* Missing data: the chapter has no code or data in the book's repository. The notebook
  illustrates its ideas with simulated data (the election-forecast example is not reproduced).
* Exercises: only 2.4 is worked.

## Chapter 3: Computational tools

* Exercises: 3.1, 3.2 and 3.4 are worked; 3.3, 3.5 and 3.6 are not.

## Chapter 4: Introduction to workflow

* Exercises: only 4.2 is worked.
* Deviation: the simulated exam differs from the book's. Here the 90% intervals for
  sigma_alpha and sigma_beta lie above the true values (in the book all four contain them).
* Deviation: the flat-prior fits for items G/T fail in CmdStan ("Numerical overflow in metric
  adaptation"); the notebook uses `throw_on_error=false` and shows the last log line.
* Deviation: the fit of the IRT model to the real data has 4 divergent transitions.
* Deviation: in the book the chains of the last simulation do not mix (R-hat 1.15, ESS < 50);
  with this simulated dataset they do, so the problem the book shows is not reproduced.

## Chapter 5: Building and checking models (notebooks 05.01-05.11)

* Not reproduced: the 2022 Kilpisjärvi series; the repository has 1952-2013, which is used.
* Deviation (05.06): for y = 0 with a uniform prior on logit(theta), the book gives a 90%
  interval of about (-193, -72) for log10(theta); numerically it is (-198, -11), with
  median -71. The book's upper end is probably the median.
* Deviation (05.01): the 95% interval for mu in the 8 schools model is (-2, 19), the book
  has roughly (0, 16).
* Deviation (05.06): the mixture fits to the OSC replication and Cochrane z-values differ
  somewhat from the book's. One outcome per Cochrane study was chosen at random
  (`Xoshiro(123)`), while the book's selection is unknown.
* Exercises: 5.2, 5.8 and 5.13 are worked; the other ten are not.

## Chapter 6: Using simulation (notebooks 06.01-06.05)

* Deviation (06.04): the text says the exam scores have sd 10 around the true ability, but the
  code and the numbers in the text use sd 5; the notebook follows the code. The text's formula
  for treatment assignment lacks a minus sign.
* Deviation (06.04): nonlinear relation with unbalanced assignment: this simulated dataset
  gives 9.7 ± 1.0, the book's 7.3 ± 0.9. Over 1000 replications the least squares estimate
  averages 8.1, so the bias is real but the book's dataset is on the low side.
* Missing data: exercise 6.5 (Pew survey, Stata `.dta` file) is not worked; neither are the
  exercises other than 6.4, 6.6, 6.7 and 6.8.

## Chapter 7: Prediction, generalization, and causal inference (notebooks 07.01-07.05)

* Missing data: the school vouchers MRP example (Figures 7.2-7.6) uses survey data that are
  not in the repository; 07.01 uses a simulated MRP example instead.
* Not in the book's code, written from the text: the MRP example, the direct and indirect
  effects example, and all of Section 7.3 (sign probabilities, decision rule, ORBITA).
* Deviation (07.02): SATE -1.09 and PATE -0.71 for the linear model (book -0.96 and -0.60),
  the quadratic model -1.17 and -0.76 (book -1.01 and -0.61). The simulated data differ;
  the notebook shows the true values for its data.
* Deviation (07.02): in the logistic model b3 is about -13 (book -20); SATE and PATE agree
  with the book (-0.43 and -0.30 versus -0.42 and -0.29).
* Deviation (07.05, exercise 7.4): cash versus gift incentives comes out uncertain even in
  sign, while Gelman, Stevens and Chan (2003) found cash better.
* Missing data/not done: exercises 7.3 (MRP on real data) and 7.5 (Aché hunting data, in the
  repository but not used yet).

## Chapter 8: Visualizing and checking fitted models (notebooks 08.01-08.06)

* Missing data: Figures 8.1 and 8.2 (2016 gender gap, Ghitza and Gelman 2020) and Figure 8.12
  (toxicology static sensitivity; the book's repository says the code is lost).
* Missing data: Figure 8.7 and 8.8 (roach rootogram and PAV calibration plots) are not made
  here; the roaches data are now in BayesianWorkflow.jl (chapter 9), so this could be added.
  PAV-adjusted calibration plots are not implemented.
* Missing data: Figure 8.9 uses the Nabiximols data (Chapter 18); 08.03 uses simulated data
  of the same shape.
* Not implemented: the POT-uniformity test (Tesso and Vehtari 2026) and the Shapley-value
  emphasis of PIT-ECDF plots; the notebooks show a simultaneous 95% band (Säilynoja et al.
  2022) instead.
* Not implemented: the `priorsense` CJS-based sensitivity diagnostic; 08.05 uses a simpler
  measure (shift of the posterior mean between alpha = 0.8 and 1.25, in posterior sd).
* Deviation: Figure 8.10's caption attributes the poor predictions to model 2; with the models
  labelled as in the book's code it is model 1 (linear arsenic). The elpd difference matches
  (16.36 ± 4.43 versus 16.4 ± 4.4).
* Figure 8.13 shows only the prior R², not the posterior for the student grades data
  (Chapter 28).
* Exercise 8.6(b) needs NBA data from other seasons.
* Exercise 8.6(a) assumes 30 games played by 27 December 2023 (the data do not give it).

## Chapter 9: Comparing and improving models (notebooks 09.03-09.08)

* Missing data: Figure 9.2 (multiverse analysis of Niederlová et al. 2019; data on Zenodo,
  record 3243264) and Figure 9.3 are not reproduced; 09.03 shows a small multiverse for the
  Figure 9.1 example instead.
* Sections 9.1, 9.2 and 9.5 have no examples to reproduce.
* Not implemented: moment matching for PSIS-LOO; 09.04 refits exactly for all observations
  with Pareto k > 0.7 (like `reloo`), also where the book used moment matching.
* Not implemented: projection predictive variable selection (Section 9.6, Chapter 28).
* Deviation (09.04): the roaches spline model M4 is better than M3 by 6.9 ± 3.1 here, against
  2.4 ± 3.0 in the book. The book's `brms` thin-plate spline is replaced by a penalized cubic
  B-spline with three interior knots, so the models differ.
* Deviation (09.04): the M4 coefficient intervals for the milk data are reported on the
  standardized scale; the book's (1.1, 3.7) and (-0.12, -0.04) are on other scales that are
  not stated.
* Note (09.04): the other comparisons agree with the book within about 2 elpd units (milk,
  sleep study, roaches M1/M2); default `brms`/`rstanarm` priors are approximated.
* Missing data: exercise 9.1 (builds on exercise 6.5, Pew survey data in Stata format, and needs
  the 2004 election results) and exercises 9.3-9.4 (data of Lei, Gelman and Ghitza 2017) are
  not worked.

## Chapter 10: Statistical inference and scientific inference (notebooks 10.01-10.06)

* Sections 10.1-10.4 are conceptual and have no code. 10.01 adds two small simulations of
  the degenerate analyses Section 10.1 describes; they are not in the book.
* Not reproduced: Figures 10.1 and 10.2 (diagrams of the scientific workflow).
* Note (10.05): the hot hand results match the book (46%/54%, 57%/43%, 49%/51%, about equal
  at 0.5 ± 0.115); least squares gives y = 49.4 + 1.5 x as in Figure 10.5.
* Deviation (10.05): the book's `sexratio.R` uses `mu_a = 45.8` for the informative prior;
  the notebook uses 48.8, the value in the text (Section 1.3).
* Note (10.05): the significance test of the top attractiveness category against the rest is
  a two-proportion z-test; the original study's exact test is not given in the book.
* Exercises 10.1-10.3 are worked but have no answers in the book to check against. In 10.2 the
  threshold of 3 standard errors has no steady state.

## Chapter 11: Fitting statistical models (notebooks 11.01-11.09)

* Sections 11.2, 11.3, 11.5 and 11.7 have no examples to reproduce.
* R-hat, ESS and MCSE are implemented in BayesianWorkflow.jl following Vehtari et al. (2021)
  and the R package `posterior`; they are not checked against `posterior` itself (R's
  `posterior` is not installed). R* (Lambert and Vehtari 2022) and nested R-hat are not
  implemented.
* Note (11.06): the Kilpisjärvi slope is 1.95 (0.67, 3.28) per century against 1.97
  (0.673, 3.24) in the book; MCSEs 0.012, 0.032, 0.035 against 0.0127, 0.0363, 0.0325;
  P(slope > 0) = 0.996 against 0.993. The repeated runs vary like the book's.
* Deviation (11.08): in exercise 11.5(a), with 1000 draws per chain the rank-normalized
  R-hat exceeds 1.01 for the normal and t3 chains in only about 20% of replications.
* Deviation (11.09): the covariance matrix of exercise 11.7 is not symmetric as printed;
  its last two rows are swapped here. The trajectory length L* is computed as printed,
  2.25 max Sigma_ii / epsilon (= 398); if the formula is meant with the square root of
  Sigma_ii, L* would be 134.
* Exercise 11.3(b) asks for the log posterior density as an R function; it is a Julia
  function here, checked against Stan's lp__.

## Chapter 12: Diagnosing and fixing problems with fitting (notebooks 12.02-12.07)

* Missing data: the book does not give the data of most Section 12.3 examples (separation,
  constant column, mixture data, Poisson regression, unconstrained scale); they are simulated
  here, so the numbers differ from the book's, though the qualitative behavior matches.
* Figure 12.1 (ellipse fits), Figure 12.13 (debugging diagram) and the QR, logistic-curve and
  variance-simplex reparameterizations of Section 12.4 are not reproduced; stacking of chains
  (Yao, Vehtari and Gelman 2022) is not implemented.
* Note (12.02): `glm` is replaced by a Julia IWLS loop; it breaks down from the same starting
  values (70.4 for start -2, 1e19 for start 5, against 71.9 and 1.5e15 from R's `glm`).
* Deviation (12.03): the t4 model of the multimodality example has its scale fixed at 1 (the
  book's summary lists only mu); then R-hat 1.73, bulk-ESS 6, tail-ESS 132 as in the book.
* Deviation (12.03): the funnel example has 62 years of Kilpisjärvi data, not 71. The
  centered fit with default settings did not show divergent transitions in this run (book:
  10%), though its ESS is ten times lower than the noncentered fit's.
* Deviation (12.04): with normal(0, 1) priors the (0.1, 0.2) sum of exponentials still has 31
  divergent transitions; the book reports a stable fit. Exercise 12.3 finds normal(0, 0.5)
  priors give a clean fit.
* Note (12.03): on Linux (CI) CmdStan stops a chain of the improper-posterior fit (no priors,
  separated data) early. The notebook keeps the result (`throw_on_error = false`) and shows and
  plots the draws of the chains that finished; on macOS all chains finish.
* Note (12.04): `underdetermined.R` has a typo that sums four of its eight observations into
  one value; they are kept separate here.
* Exercise 12.4(d): no setting with mixing problems was found with the positivity
  constraints and normal(0, 1) priors.
* Exercises 12.7 and 12.8-12.10 use marginalized models (latent x, unit effects integrated
  out); the latent-variable version is shown failing for exercise 12.7 only.

## Chapter 13: Approximate algorithms and approximate models (notebooks 13.01-13.09)

* The chapter has no code or figures with data. Notebooks 13.01-13.05 are illustrations
  written for this project, not reproductions of the book.
* Not done: Section 13.3's neural density estimators and amortized inference (no Julia
  equivalent of BayesFlow is used here); only ABC rejection sampling is shown.
* Exercise 13.2(a): `lmer`/`display` is replaced by maximum likelihood on the model with the
  intercepts integrated out (MixedModels.jl is not a dependency). After dropping missing values
  the data have 1072 observations of 250 children; the book says 1075 and 254.
* Exercise 13.3: exercise 7.3 (real poststratification table and state-level predictors) was
  not done, so the population, poststratification table and survey are simulated.
* Exercise 13.6(a): the book's entropy formula `log |Σ| (2πe)^{d/2}` should be
  `½ log((2πe)^d |Σ|)`; the notebook uses the latter.
* Exercise 13.7: ADVI's variances are 5-20% above the theoretical mean-field optimum
  (stochastic optimization), still far below the marginal variances.

## Chapter 14: Simulation-based calibration checking (notebooks 14.01-14.07)

* Figures 14.3 and 14.4 use `SBC_example_results("visualizations")` of the R package SBC;
  here the six scenarios are simulated directly, so the shapes match but not the counts.
* The SBC helpers (`sbc_run`, `sbc_rank`, `sbc_gamma`, `sbc_gamma_threshold`,
  `sbc_ecdf_band`, `sbc_plot`) are in BayesianWorkflow.jl. The ECDF band uses the
  simulation-based gamma threshold, not the exact method of Säilynoja, Bürkner, and Vehtari.
* Number of simulations: 100-500 per setting (the book suggests up to 1000), to keep each
  notebook within the test time limit; small miscalibrations can go undetected.
* Section 14.1's point that a true value at the prior center gives overcoverage is shown
  with the exact formula for a known sigma; the N = 2 simulation is too close to nominal
  to show it.
* Exercises 14.3 and 14.4: some settings fail in one run and pass with other simulations
  (for example normal(0, 5) priors fail for `a` in 14.06, pass in 14.05); these coincide
  with divergent transitions in a fraction of the fits.
* Exercise 14.5: run with the chapter's hyperpriors and with tighter ones, 100 simulations
  each; only `mu_beta` with the tighter hyperpriors fails (one of 14 checks).

## Chapter 15: Statistical modeling as software development (notebooks 15.01-15.06)

* The chapter has no code. All notebooks are illustrations written for this project.
* Section 15.1 names its two off-label examples (a logarithm applied to negative data, a prior
  whose strength changes with the dimension) without working them out; the numbers in 15.01 are
  from simulations written for this project.
* Section 15.4 mentions targets and Snakemake; these R/Python pipeline tools are not used here.
* Exercises: 15.1-15.4 are worked.

## Chapter 16: Coding a series of models: simulated data of movie ratings (notebooks 16.01-16.03)

* `ratings_1.stan` in the book's repository has no prior on `sigma_y`; the notebook uses the
  normal(0, 2.5) prior of the program printed in the book.
* Deviation (16.03): in this simulation with genre-dependent rating, `sigma_a` is
  overestimated (0.70) and `sigma_b` underestimated (0.33), true values 0.5 (book: 0.55 and
  0.61). The model reduces the genre bias of the raw averages by about 40% but does not
  remove it, because rater severity and genre are partly confounded.
* Exercises not done yet. Suggested:
  * 16.3 + 16.4 (no overlap between rater groups, then adding overlapping raters one at a
    time): continue the confounding found in 16.03 and show it directly; simulations and a few
    dozen quick fits.
  * Skip: 16.1 (needs real ratings data, a download), 16.2 and 16.5 (larger new modelling
    tasks).

## Chapter 17: Prior specification for regression models: reanalysis of a sleep study (notebooks 17.01-17.04)

* All models use one Stan program in place of the `brms` formulas; prior sensitivity uses
  power-scaling with `importance_weights` and a simple mean-shift measure, not `priorsense`'s
  cumulative Jensen-Shannon distance.
* Deviation: the book's results for the narrow normal(0, 1) and t7(0, 1) slope priors (3.8 and
  9.2) and for the lognormal regression intercept (5.53) are reproduced only when these models
  are fitted to all ten days instead of days 2-9; the book apparently fitted them to the
  unfiltered data. The notebooks use the filtered data and explain the difference. With the
  filtered data the t7 posterior is still prior sensitive.
* Figure 17.12: the POT uniformity test (Tesso and Vehtari) is not implemented; only the
  simultaneous ECDF band is drawn.
* Not covered: the distributional lognormal and exgaussian models (fit6-fit9) of `sleep_study.R`,
  which are in the case-study code but not in the book text.
* Exercises 17.1-17.2 not done yet. Suggested to skip: many refits for a lesson that notebooks
  17.01-17.04 already show.

## Chapter 18: Predictive model checking and comparison: clinical trial (notebooks 18.01-18.04)

* The data are converted from the vectors in `nabiximols.R` to
  `data/nabiximols/nabiximols.csv` of BayesianWorkflow.jl.
* All models use one Stan program in place of the `brms` formulas (normal, binomial,
  beta-binomial; centered predictors as in `brms`).
* PSIS-LOO: observations with Pareto k > 0.7 are refitted without the observation (like
  `reloo`); the book uses moment matching. The binomial model's 112 high-k values are not
  refitted (as in the book, the difference is far too large to matter).
* Prior sensitivity uses the mean-shift measure of notebook 08.05, not `priorsense`'s CJS
  gradient. With the wider priors this measure still flags phi slightly; the book finds no
  conflict.
* Reliability diagrams: own PAV recalibration and a resampling consistency band, in place of the
  `reliabilitydiag` package.
* Predictions for a new participant draw the new varying intercept from the normal population
  distribution (`brms` resamples existing participants by default). The book's "90% probability
  of smaller cu" at week 12 corresponds to P(difference <= 0) = 0.90; strictly smaller is 0.55,
  because many differences are exactly 0. The notebook shows both.
* Figure 18.10 uses two KDE bandwidths and a histogram in place of ggplot2/ggdist; dot plots
  are not drawn.
* Deviations: fit_betabinomial2 vs 2b -30.0 (se 10.6), book -34.3 (9.9); fit_betabinomial2b vs
  3b -3.0 (2.8), book -0.9 (2.3).
* Not done: the Bayes factor with bridge sampling (Section 18.5).
* Exercises not done yet. Suggested:
  * 18.1 (efficiency of measuring at only one later week): a few refits of the final model.
  * Skip: 18.2 (latent weekly model, a larger new modelling task).

## Chapter 19: Building up to a hierarchical model: coronavirus testing (notebooks 19.01-19.04)

* The Stan programs are those of the book's repository (`coronavirus/*.stan`).
* Deviation (19.02): the shortest 95% interval for the prevalence with the weak hyperpriors is
  (0.000, 0.095), book (0.000, 0.160); the long tail is poorly determined (4 divergent
  transitions). The other entries of Figure 19.3 match.
* Figure 19.5 uses 10,000 warmup and 10,000 draws per chain instead of 50,000. Many fits have
  divergent transitions; for tau_sens = 0.01 and tau_spec 0.1-0.3 one chain is stuck (all
  10,000 transitions divergent). A non-centered parameterization of prior-sensitivity.stan
  could give a cleaner figure.
* The MRP model (19.04) is fitted to simulated data, as in the book; the simulated data differ
  from R's (other random numbers).
* Exercises not done yet. Suggested:
  * 19.1 + 19.2 (simulated prevalences from 0% to 40%): show why the low prevalence makes the
    problem hard; about 16 small fits.
  * Skip: 19.3 (sample size), less important.

## Chapter 20: Using a fitted model for decision analysis: time series competition (notebook 20.01)

* All results match the book (theta 0.54/0.24/0.22, sigma 0.40, 854 expected correct, sd 10.3,
  about 1 in 200,000 by the normal approximation). Added: the exact Poisson-binomial
  probability, about 1 in 380,000.
* Exercises not done yet. Suggested:
  * 20.1 (one joint model for slopes and mixture) as a first step to 20.2 (autocorrelation in
    each series): answers the book's open question whether better slope estimates could reach
    900 correct.
  * Skip: 20.3 (estimated means and scales, label switching), less important.

## Chapter 21: Posterior predictive checking: stochastic learning in dogs (notebooks 21.01-21.03)

* All six models are Stan programs with the `brms` priors of `dogs.R` (the book mixes `brms`
  and Stan). Likelihood over trials 2-25 as in `dogs.R`.
* Possible bug in the book's `dogs_5.stan`: `z * diag_pre_multiply(sigma, L)` gives the dog
  parameters the covariance L' diag(sigma^2) L instead of diag(sigma) L L' diag(sigma), so
  `sigma_logit_ab` and `Omega_logit_ab` are not exactly the scales and correlation. The
  notebooks transpose the product.
* Stan crashed (Eigen assertion) on `(L * L')[1, 2]` in generated quantities; `L[2, 1]` is used.
* Results match the book: LOO -12.0/-3.9/-3.0 vs -12.2/-4.4/-3.5. Leave-future-out: -0.6 (se
  3.5), book -2.2 (3.4).
* Deviation: in the single 30-dog simulation (Figure 21.13) a third of the 50% intervals
  contain the true values (book: about half).
* Prior sensitivity uses the mean-shift measure, not `priorsense`; calibration and PAV residual
  plots use own PAV code, not `reliabilitydiag`.
* Exercises 21.1-21.5: not done yet (to be decided).

## Chapter 22: Incremental development and testing: black cat adoptions (notebooks 22.01-22.02)

* Uses the book's Stan programs. Survival curves use own Kaplan-Meier code (no `survival`).
* Results match the book: simulated (0.10, 0.15) recovered; real data without censoring
  p = (0.023, 0.027) (book 0.02, 0.03); censoring ignored on simulated data gives (0.044, 0.045)
  (book 0.04, 0.05). Censored, imputation (both versions) and Poisson models agree
  (real data p about 0.0174 and 0.0206).
* Additions: imputation and Poisson models also fit to the real data (R fits them only to
  simulated data); Kaplan-Meier curves of the real data against model 2's predictive curves.
  These show that a constant daily adoption probability does not fit.
* The imputation model on the real data (11,005 imputed times) takes about 170 s.
* Not done: the varying-effects model (`adoptions_varying.stan`) at the end of the R script,
  which the book does not discuss.
* Exercises 22.1-22.2: not done yet (to be decided).

## Chapter 23: Debugging a model: World Cup football (notebooks 23.01-23.03)

* Uses the book's Stan programs. All results match the book: the first-try fit (b 0.45,
  sigma_a 0.17, sigma_y 0.42), the coverage problem (69% of games in the 95% intervals),
  discrete and continuous fits (b 1.07, sigma 1.49/1.52), LOO -32.9 (book -31.9), -0.6/-7.6/-8.1
  (book -0.5/-7.6/-8.4), and mean probabilities 0.125/0.136/0.140/0.142.
* `worldcup_fixed.stan` declares `log_lik` but does not compute it; the LOO comparison with
  the no-prior model computes the t log densities in Julia (book gives no numbers: -4.2, se 3.3).
* LOO-PIT uses own randomized discrete PIT (book: `ppc_loo_pit_ecdf`).
* Note (23.03): on Linux (CI) `integrate_1d` in the generated quantities of the discrete
  square-root model can throw, which stops that chain (345 of 1000 draws in one run). The
  notebook keeps the result and computes LOO from the chains that finished; on macOS all chains finish.
* Exercises 23.1-23.2: not done yet (to be decided).

## Chapter 24: Leave-one-out cross validation model checking and comparison: roaches (notebooks 24.01-24.03)

* One Stan program for the four models with `brms`-like priors (the intercept prior is
  student_t(3, 0, 2.5) for centered predictors; brms centers its location on the data).
* No moment matching in CmdStan: observations with Pareto k > 0.7 are refit exactly (reloo).
  The Poisson elpd is -5501 (book -5477 with moment matching); the comparisons match the book
  (Poisson subsets, NB vs Poisson -4619 (687), book -4595 (680)). Without refits -4576, which
  matches the book's -4574.
* The varying-intercept model has 198 high k (book 194), so it uses no refits. K-fold uses the
  integrated predictive density for left-out apartments: NB -4.8 (7.7) vs PSIS and -1.7 (7.1)
  vs K-fold (book -0.7 and -0.6). In 3 of 10 folds one draw had non-finite integrate_1d
  log_lik; such draws are dropped.
* Integrated LOO (-878.5), ZINB (-858.9, NB -23.2) and treatment relevance (-8.4, 4.6) match.
* Own implementations: discrete rootogram, KDE overlay, randomized PIT/LOO-PIT ECDF (no POT
  test), reliability diagrams; prior sensitivity uses the mean-shift measure, not priorsense.
  WAIC is not computed.
* Exercises 24.1-24.2: not done yet (to be decided).

## Chapter 25: Model building and expansion: golf putting (notebooks 25.01-25.02)

* Uses the book's Stan programs. For the multiplicative-error models, the integrated `log_lik`
  of `golf_log_lik.stan` is added to the generated quantities: standalone generated quantities
  with a different parameter set fail in CmdStan ("Mismatch between model and fitted_parameters").
* All reported numbers match the book (a 2.23, b -0.26, sigma 1.53 degrees; model 4: 1.02,
  0.08, 0.003; LOO -0.4 (0.3) and -12.9 (4.5), book -0.6 and -13.0; final model 0.872, 0.132,
  4.33, 1.05, 0.0006).
* Initialization: Pathfinder for models 3, 5, 10, 11 (without inits); model 7 starts at model
  6's means, and model 8's Pathfinder at model 7's means. Pathfinder for model 11 started from
  model 10's means ended in a poor mode (R-hat 1.29), unlike the book.
* Model 11 vs model 8 LOO: -30.3 (17.1), max k 1.5 for model 11 (book gives no numbers).
* Not done: Figures 25.3 and 25.6 (sketches of the geometry).
* Exercises 25.1-25.7: not done yet (to be decided); 25.2-25.5 use the PGA tour 2024 data in
  `exercises/chapter_25/pga-tour-2024.rds` of the book repository (an R data file, to convert).

## Chapter 26: Markov models for animal movement (notebooks 26.01-26.04)

* Data: the positions of `sharks.HMMtracks.df` in `whiteshark_trackdata.RData` are converted to
  `sharks/whiteshark_tracks.csv` (BayesianWorkflow.jl). Step lengths and turning angles are computed in
  the notebook (great-circle distance on a sphere of radius 6371 km and initial bearings) instead of
  with `moveHMM::prepData`; small differences from moveHMM's values are possible.
* Figure 26.1: the book's code selects the two tracks with `SharksexTrackNo == c("WSF1 T1", "WSF1 T10")`,
  which in R compares alternating rows (a possible bug), so the book shows about half of the points.
* The generated quantities of `step_turn_hmm.stan` are kept, but the forward and backward variables
  are local, and only `state1_prob`, `state_sequence`, `pseudo_residuals` and `llike` are saved
  (every 4th draw). Otherwise the output would be 8 vectors of length 4584 per draw.
* Figures 26.2-26.4 show densities by chain instead of histograms. The ordered model has 2 of 10
  chains stuck at mu[1] = mu[2] (lp__ -2680 vs -2237); with non-exchangeable priors 3 of 10 chains
  have mu[1] > mu[2]. The exchangeable model uses 4 chains (the book's code; the text says 10).
* The book's printed summary of the exchangeable fit has lp__ about -424, but its Figures 26.2-26.3
  show lp__ between -2700 and -2245, as here (-2236). The summary was perhaps made with a subset.
* Results: omega 0.96 (0.95, 0.97) and 0.04 (0.03, 0.05), as in the book; delta (0.50, 0.50) with
  interval (0.36, 0.65), wider than the book's (0.41, 0.55). The book says mean step lengths of 8 and
  22 m per 5 minutes; the estimates are 0.079 and 0.215 km.
* Figure 26.9 is an approximation (decoded and simulated state-1 proportions of track WSF1 T1, with
  a line for the observations without chum). Chum observations are decoded as state 1 in 99% of
  the draws.
* Covariate models: with the book's initial values, the 4 chains of the covariate model switched
  labels (R-hat 1.7) and one chain of the varying-intercept model got stuck in warmup. All chains are
  started at the relabeled means of the basic HMM. The varying-intercept model uses 4 chains instead
  of the book's 1; the centered version (divergences, according to the book) is not in the book's
  repository and not fitted. The book reports no coefficients.
* Figure 26.10: the panel for track WSF1 T1 with chum is not done.
* Run times: about 300-470, 90-135, 365 and 540 s.
* Exercises 26.1-26.3: not done yet (to be decided).

## Chapter 27: Time-series decomposition for birthdays (notebooks 27.01-27.04)

* The additive model of Section 27.2 (`stan_glmer`, not in the book's code) is written in Stan with
  sum-to-zero group effects; with an unconstrained intercept the chains mixed very poorly (R-hat 1.5).
* The Stan programs are the book's, with `gpbasisfun_functions.stan` inlined instead of `#include`d.
  Pathfinder runs use the settings of the book's later models (history size 50, no resampling) for
  all models; the Pathfinder Pareto k is computed from `lp__ - lp_approx__`.
* Model 1 matches the book (mode -0.06, 1.13, 0.18, 0.81; Laplace k 0.70, book 1.0; Pathfinder k 1.1,
  book 0.94; length scale 478 days, book about 485). In 4 seeds, no short run with default initial
  values got stuck in the minor mode of Figure 27.9. Dropping the intercept (model 1b) was not faster.
* Models 2-4 match the book (periodic length scale 90 days; 33% and 9% of variance, book 36% and 8%;
  day-of-week coefficients as in the book; 89% and 90% explained).
* Model 5 (regularized horseshoe, non-centered): all iterations hit the maximum treedepth, as in the
  book, but the short run is not usable (PSIS-LOO far below model 4), while the book says its
  predictions look reasonable.
* The short runs (100 + 100 iterations) of models 6-8 have R-hat up to 2.5 for the GP
  hyperparameters; the book uses them only for rough comparisons, as here.
* LOO (short runs): each component improves elpd by hundreds to thousands; Student-t best, regularized
  horseshoe -12.5 (se 3.9) behind (the book reports no numbers).
* Figures 27.15-27.16 show the floating days at their 1988 dates, as the book's code does (the
  captions say 1968). Figure 27.1 (from Levy et al.) and 27.7 (GP prior draws) are not reproduced.
* Final model (4 x 1000 draws, adapt_delta 0.95, 623 s): nu 0.71 (book about 0.6); Pr(negative
  effect) 0.94 for April 1st and 0.82 for Halloween (book 0.92 and 0.83). sigma_f4 and nu_f4 mix
  poorly (R-hat 1.34 and 1.22, bulk ESS about 10) and 62% of the iterations hit the maximum treedepth.
* Run times: about 1, 3.5, 9.5 and 14 minutes.
* Exercises 27.1-27.7: not done yet (to be decided).

## Chapter 28: Variable selection, student grades (notebooks 28.01-28.03)

* Data: `student/student-merged-all.csv` of the book's repository (382 math and 657 Portuguese students, as
  in the book). In this file the course-related predictors (traveltime to absences) appear to be those of
  the Portuguese course: failures correlates -0.17 with the median math grade (-0.37 in the original math
  data). The copy in ROS-Examples has math-specific values but gives 407 math students. This likely
  explains the differences for math below.
* The brms models are written in Stan (flat/normal, regularized horseshoe and R2D2 priors, brms' default
  priors for the intercept and sigma). The horseshoe model uses adapt_delta 0.95 (a few divergences at 0.8).
* Flat prior: Bayesian R2 0.28 and LOO-R2 0.14 (book 0.32 and 0.19).
* The implied priors on R2 are computed from independent prior draws instead of sampling the prior with
  Stan. LOO comparison as in the book: scaled normal -0.0 (1.2), horseshoe -1.1 (0.2), wide normal -3.9
  (2.6) (book -0.4 (1.6), -0.5 (0.5), -4.1 (2.6)); R2D2 better than wide normal with probability 0.93 (0.94).
* LOO-PIT: the simultaneous ECDF band is used instead of bayesplot's POT test.
* projpred is replaced by a Gaussian projection (least squares on each of 400 thinned draws), forward
  search on the posterior mean fit, and a validated search over all LOO folds (the book uses subsampling
  LOO with 50 folds and the difference estimator). Suggested size: smallest size within one SE of the
  reference model.
* Math: the search starts with Medu (book: failures) and 6 predictors are suggested (book: 4).
  Portuguese: R2 0.34 and LOO-R2 0.31 (book 0.31 and 0.27); 7 predictors as in the book, including
  failures, Medu and schoolsup.
* Not done: re-running MCMC with the selected predictors (Section 28.5, "Using the selected model").
* Exercises 28.1-28.2: not done yet (to be decided).

## Chapter 29: No vehicles in the park (notebooks 29.01-29.03)

* lme4's `glmer` is replaced by MixedModels.jl (added to the notebooks' project), which also uses the
  Laplace approximation. The fit with `n_skipped_full` reproduces the book exactly (-2.42 (0.45), 0.07,
  0.08, 0.03; sds 1.92 and 2.31). The fit with the uncentered `n_responses_full` ends at intercept -1.27
  and item sd 2.40 (book -1.50 and 2.31), probably an optimizer difference.
* Fake-data refit: -1.79 (0.57), item sd 2.89 (book, other simulated values, -1.88 (0.53), 2.65).
* MixedModels has no `condVar` for GLMMs; the conditional standard deviations of Figure 29.5 come from
  the Laplace approximation, diag(inv(Z'WZ + diag(1/sigma^2))).
* Stan, 200 + 200 iterations: model 1 a sd 0.50, R-hat 1.11, ESS 31 (book 0.43, 1.09, 49); model 2
  sigma_item R-hat 1.14, ESS 22 (book 1.14, 28); model 3 sigma_item ESS 1573 (book 1905).
  The book's summaries show a fourth coefficient b[4]; the book's code (and these notebooks) has 3 predictors.
* Final model: 188 s vs 116 s for the short run (+62%, book +50%), 12 times the MixedModels fit (book 20).
* Section 29.5 (choosing the parameterization from separate fits per group) is not illustrated.
* Exercises 29.1-29.3: not done yet (to be decided).

## Chapter 30: Planetary motion (notebooks 30.01-30.02)

* The run of the simplified model with default initial values (8 chains, 500 + 500 iterations, seed 123)
  is saved in BayesianWorkflow.jl (`data/planetary`) and read by notebook 30.01 (`rerun_default_init = true`
  runs it again): chain times 0.7 s to 2512 s (book: about 2 to 2000 s); 3 chains reach k = 1, the others
  stay at k 3.7 (2 chains, fast), 5.8, 6.2 and 10.1 (slow); R-hat of k 2.95.
* The likelihood by quadrature and the simulated orbits use a leapfrog integrator in Julia (as the book's
  tools.R). Observation 35 is 0.81 from the k = 2.16 orbit and 1.95 from the k = 1.6 orbit.
* Pathfinder, simplified model: 14 s, 6 of 40 paths failed (book 15 s, 10 of 40); MCMC from Pathfinder
  draws 1.4 s (book 1 s), R-hat 1.00.
* Full model: Pathfinder 4 s, 26 of 40 paths failed (book 3 s, 29 of 40); Pareto k 0.70 from a run without
  resampling (book: good); MCMC 24 s (book 25 s), R-hat <= 1.015, no divergences.
* Figure 30.5 shows per-chain posterior median predictions (as the book's ppc_plot2D).
* Exercises 30.1-30.2: not done yet (to be decided).

## Chapter 31: SBC in model development (notebooks 31.01-31.03)

* The simulators are written in Julia (the book uses R) and SBC uses `sbc_run`/`sbc_plot` of the support
  package with M = 100 thinned draws (the book's rank plots use 400). The log likelihood derived quantity
  is a generated quantity, computed with the correct linear predictor, instead of SBC's `derived_quantities`.
* Mixture submodel (N = 50 as in the book's code, the text says 30): with fixed `log_mix`, 6 of 10
  simulated datasets give R-hat > 1.5 (label switching); ordered version: 24 of 100 SBC fits had
  divergent transitions (book: roughly 1 in 4); the remaining ranks pass.
* Logistic submodel: with 10 simulations the first version fails for beta and log_lik, as in the book.
  For the merged-intercept version the book's 10 simulations flag beta[1]; these 10 do not, so 100
  simulations are added (beta[1] and log_lik then fail clearly).
* Combined model: 45 of 200 fits with divergent transitions, all with a Fano factor below 1.8; with
  rejection 2 of 500 fits diverge, all variables pass; 95% coverage for beta[1] 0.936 (95% interval
  0.91-0.95; book: consistent with 93-97%); the 90% interval of beta[2] excludes 0 in 48% (book about 50%).
* Figures 31.6 and 31.11 show mean ± 1.645 sd instead of the 90% central posterior intervals.
* Exercises 31.1-31.2: not done yet (to be decided).
