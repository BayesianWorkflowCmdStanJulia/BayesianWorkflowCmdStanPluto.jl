# BayesianWorkflowCmdStanPluto.jl

[![CI](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPluto.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPluto.jl/actions/workflows/CI.yml)

## Purpose

BayesianWorkflowCmdStanPluto is a Julia project that uses Pluto notebooks to work through the steps of a Bayesian workflow: building a model, checking priors by simulation, fitting, checking the computation, checking the model against the data, and comparing and expanding models.

The notebooks use Stan (the `cmdstan` executable) as the underlying mcmc implementation, through [CmdStan.jl](https://github.com/StanJulia/CmdStan.jl) v7. Support functions and datasets come from [BayesianWorkflowCmdStanPlutoSupport.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPlutoSupport.jl). Each notebook loads both (`using CmdStan` and `using BayesianWorkflowCmdStanPlutoSupport`); the support functions on CmdStan.jl results (`posterior_df`, `fit_summary`, `sbc_run`, …) are in the support package's `CmdStanExt` extension, which loads with CmdStan.jl. Plots use (Cairo)Makie.jl; model comparison (PSIS-LOO and WAIC) uses PSIS.jl.

The overview of all Bayesian Workflow projects is in [BayesianWorkflow.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflow.jl).

## Usage

The notebooks need:

* Julia 1.11 or later.
* A CmdStan installation (≥ 2.40). Point CmdStan.jl to it with `ENV["CMDSTAN"]` (or `ENV["JULIA_CMDSTAN_HOME"]`), e.g. in `~/.julia/config/startup.jl`; see the CmdStan.jl README for details.

1. Clone this project, BayesianWorkflowCmdStanPlutoSupport.jl and BayesianWorkflow.jl into `~/.julia/dev` and install the dependencies. `Project.toml` finds the support package next to this project, and the support package finds BayesianWorkflow.jl next to itself (both through `[sources]`, until the packages are registered), so use these folder names:

```
$ cd ~/.julia/dev
$ git clone https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflow.jl.git BayesianWorkflow
$ git clone https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPlutoSupport.jl.git BayesianWorkflowCmdStanPlutoSupport
$ git clone https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPluto.jl.git BayesianWorkflowCmdStanPluto
$ cd BayesianWorkflowCmdStanPluto
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

2. Start a Pluto notebook server from an environment that includes `Pluto`:

```
$ cd notebooks
$ julia

julia> using Pluto
julia> Pluto.run()
```

3. A Pluto page opens in your browser. Select a notebook in the `open a file` entry box, e.g. type `./`, then select a notebook collection and a notebook.

## Using Pluto's package management (or not!)

The notebooks start with `Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))`, so they run inside this project's environment instead of Pluto's built-in package manager. This requires the project to be cloned in `~/.julia/dev` as shown above. Switching between notebooks is also much faster this way.

## Notebooks

The notebooks follow *Bayesian Workflow* (Gelman, Vehtari, McElreath et al., CRC Press, 2026) and use the book's code and data from its [GitHub repository](https://github.com/avehtari/Bayesian-Workflow).

Covered so far, in 110 notebooks:

* Part 1, From Bayesian inference to Bayesian workflow (Chapters 1-4): one notebook per chapter, with the main examples and a few exercises.
* Part 2, Statistical workflow (Chapters 5-10), and Part 3, Computational workflow (Chapters 11-15): one notebook per section with code; Chapters 13 and 15 have no code in the book, and their notebooks illustrate the sections.
* Part 4, Case studies (Chapters 16-31): one notebook per main part of each case study, with the book's models and figures.
* Not covered: Appendices A and B, and most exercises of Chapters 5-31 (listed in [docs/Todo.md](docs/Todo.md) as not done yet).

* `notebooks/BW/00-A first pass through the workflow.jl`: simulated data, prior predictive check, fit, computational checks, posterior predictive check and PSIS-LOO for a linear regression.
* `notebooks/BW/01-Bayesian theory and Bayesian practice.jl`: chapter 1, the sex-ratio example of Section 1.3 (Figure 1.1), a simulation with no effect, and the prior-sensitivity exercise 1.3(b).
* `notebooks/BW/02-Statistical modeling and workflow.jl`: chapter 2, with simulated data: a joint distribution of predictions (Section 2.1), the four modeling scenarios (Section 2.3) and the cell cultures in dishes of exercise 2.4, including a hierarchical model.
* `notebooks/BW/03-Computational tools.jl`: chapter 3, the bioassay example of Section 3.5 (pedantic warnings, priors, Figures 3.1 and 3.2, the LD50, a centered version as brms fits it), a simulated-data check (exercise 3.4) and the random allocation game (exercises 3.1 and 3.2).
* `notebooks/BW/04-Introduction to workflow.jl`: chapter 4, the multiple-choice exam: logistic regressions per item, the answer-key errors, guessing, multilevel and bivariate models, item-response models with discrimination (Figures 4.2–4.16), the simulation experiment of Section 4.4, breaking the model, and exercise 4.2.
* Chapter 5, one notebook per section with code:
  * `notebooks/BW/05.01-Initial models and assumptions.jl`: Sections 5.1–5.5, the Kilpisjärvi linear model (Figure 5.1), the 8 schools model and an expansion, how `~` statements add to the target, censored data, binomial versus negative-binomial sampling.
  * `notebooks/BW/05.06-Prior distribution.jl`: flat priors on different scales, an informative prior, default priors from meta-analyses of z-scores (Figure 5.4), LKJ priors.
  * `notebooks/BW/05.09-Prior predictive checking.jl`: Figures 5.5, 5.7 and 5.8, and exercise 5.4.
  * `notebooks/BW/05.10-Tail behavior.jl`: Figures 5.9–5.13, normal, Cauchy and bias models.
  * `notebooks/BW/05.11-Exercises.jl`: exercises 5.2, 5.8 and 5.13.
* Chapter 6, one notebook per section with code:
  * `notebooks/BW/06.01-Simulation to express inference.jl`: propagating uncertainty with posterior draws (Figure 6.1), three kinds of replication for the 8 schools.
  * `notebooks/BW/06.02-Point estimates and uncertainties.jl`: the rats data with flat, weak and constrained priors, the curve at the posterior mean versus the posterior mean curve (Figure 6.2), univariate summaries.
  * `notebooks/BW/06.03-Measurement error experiment.jl`: Figure 6.3 and exercise 6.10(e).
  * `notebooks/BW/06.04-Simulating a process and inference.jl`: balanced and unbalanced treatment assignment with linear and nonlinear outcomes (Figures 6.4–6.6), with a 1000-replication check.
  * `notebooks/BW/06.05-Exercises.jl`: exercises 6.4, 6.6 and 6.7–6.8.
* Chapter 7, one notebook per section with code:
  * `notebooks/BW/07.01-Poststratification.jl`: average predictive comparisons (Figure 7.1) and a simulated example of multilevel regression and poststratification.
  * `notebooks/BW/07.02-Causal inference as generalization.jl`: SATE and PATE by regression and poststratification (Figures 7.7 and 7.8), linear, quadratic and logistic models, direct and indirect effects, exercise 7.1.
  * `notebooks/BW/07.03-From inference to decision.jl`: sign probabilities under different priors, a decision rule, and the ORBITA study with the Cochrane default prior.
  * `notebooks/BW/07.05-Exercises.jl`: exercises 7.2 (type S and M errors) and 7.4 (survey incentives).
* Chapter 8, one notebook per section with code:
  * `notebooks/BW/08.01-Displaying high-dimensional inference.jl`: exploring the 40,000 simulations of the Fivethirtyeight 2020 election forecast (Figures 8.3 and 8.4).
  * `notebooks/BW/08.02-Posterior predictive checking.jl`: simple graphical checks (Figure 8.5), PIT checks for the Kilpisjärvi model (Figure 8.6), and prior and posterior replications in a hierarchical model.
  * `notebooks/BW/08.03-Cross validation checking.jl`: posterior PIT against LOO-PIT for a flexible hierarchical count model (Figure 8.9), on simulated data.
  * `notebooks/BW/08.04-Influence of individual data points.jl`: pointwise LOO comparison for the arsenic wells data (Figure 8.10) and the influence of moving or removing a point.
  * `notebooks/BW/08.05-Influence of likelihood and prior information.jl`: power-scaling sensitivity for the sleep study (Figure 8.11), static sensitivity, the prior on R² (Figure 8.13).
  * `notebooks/BW/08.06-Exercises.jl`: exercises 8.1-8.6.
* Chapter 9, one notebook per section with code:
  * `notebooks/BW/09.03-Visualizing models in relation to each other.jl`: SATE and PATE across a series of models (Figure 9.1) and a small multiverse analysis.
  * `notebooks/BW/09.04-Model selection using predictive performance.jl`: LOO comparisons with the normal approximation for primate milk, the sleep study and the roaches.
  * `notebooks/BW/09.06-Stacking and predictive model averaging.jl`: stacking weights and the prior sensitivity of marginal likelihoods.
  * `notebooks/BW/09.07-Model expansion.jl`: building up a multilevel model, the t model as continuous expansion, and R2D2 priors.
  * `notebooks/BW/09.08-Exercises.jl`: exercises 9.2 and 9.5-9.7 (pharmacokinetic ODE models).
* Chapter 10: Statistical inference and scientific inference
  * `notebooks/BW/10.01-Degenerate analyses.jl`: simulations of two degenerate analyses (a post-treatment attention check, control coefficients reported as causal effects).
  * `notebooks/BW/10.05-Simulated-data experimentation.jl`: the hot hand simulations (Figures 10.3, 10.4) and simulated replications of the beauty-and-sex-ratio study (Figures 10.5, 10.6).
  * `notebooks/BW/10.06-Exercises.jl`: exercises 10.1-10.3 (signal-to-noise prior, the significance filter, the hot hand for different numbers of shots).
* Chapter 11: Fitting statistical models
  * `notebooks/BW/11.01-The typical set.jl`: the typical set of a 100-dimensional normal (Figure 11.1) and its change under a nonlinear transformation.
  * `notebooks/BW/11.04-How many chains and iterations.jl`: intervals from independent draws (Figure 11.2), R-hat, bulk and tail ESS and separate-chain coverage for the 8 schools models.
  * `notebooks/BW/11.06-How many digits to report.jl`: MCSE and ESS for the Kilpisjärvi slope, repeated runs, and Figure 11.3.
  * `notebooks/BW/11.08-Exercises.jl`: exercises 11.1, 11.2, 11.5 and 11.8.
  * `notebooks/BW/11.09-Exercises, Gaussian process and HMC.jl`: exercises 11.3-11.4 (a Gaussian process for the NAES 2004 data) and 11.6-11.7 (an HMC sampler in Julia).
* Chapter 12: Diagnosing and fixing problems with fitting
  * `notebooks/BW/12.02-Discovering computational challenges.jl`: dependence of optimization on starting values, IWLS against Stan's L-BFGS (Figures 12.2, 12.3).
  * `notebooks/BW/12.03-Failure modes and steps forward.jl`: improper posteriors, unused and competing parameters, correlations, multimodality, distant initial values, thick tails, the funnel, unconstrained scales (Figures 12.4-12.12).
  * `notebooks/BW/12.04-Using modeling ideas to address computing problems.jl`: the sum of declining exponentials with and without priors (Figure 12.14), and adding data in the Lotka-Volterra model (Figure 12.15).
  * `notebooks/BW/12.06-Exercises.jl`: exercises 12.1 and 12.4-12.7.
  * `notebooks/BW/12.07-Exercises, declining exponentials and treatment error models.jl`: exercises 12.2, 12.3 and 12.8-12.10.
* Chapter 13: Approximate algorithms and approximate models (the chapter has no code; the notebooks illustrate the sections)
  * `notebooks/BW/13.01-Approximations based on posterior modes.jl`: a Laplace approximation checked and corrected with PSIS, the degenerate joint mode of a hierarchical model, and integrating out its local parameters.
  * `notebooks/BW/13.02-Variational inference and Pathfinder.jl`: ADVI (mean-field and full-rank) and Pathfinder with Pareto-k checks, multi-path Pathfinder on a bimodal posterior, and Pathfinder initial values for MCMC.
  * `notebooks/BW/13.03-Simulation-based inference.jl`: ABC rejection sampling against the exact posterior.
  * `notebooks/BW/13.04-Divide-and-conquer algorithms.jl`: sequential updating with PSIS and a parallel consensus fit.
  * `notebooks/BW/13.05-Fitting simpler models.jl`: pinned and softly constrained group-level scales, and fitting a subset of the data.
  * `notebooks/BW/13.08-Exercises.jl`: exercises 13.1, 13.2 (CD4 data) and 13.4.
  * `notebooks/BW/13.09-Exercises, MRP and variational inference.jl`: exercises 13.3 and 13.5-13.7.
* Chapter 14: Simulation-based calibration checking
  * `notebooks/BW/14.01-The process of simulation-based calibration checking.jl`: Figure 14.1, SBC for a normal model, and why a single true value is not enough.
  * `notebooks/BW/14.02-Visual and numerical calibration diagnostics.jl`: rank histograms and ECDF difference plots for six (mis)calibration scenarios (Figures 14.3, 14.4), and the gamma statistic and its power.
  * `notebooks/BW/14.03-Incorporating calibration checking into workflow.jl`: wide priors and a rejection step, SBC catching a Stan program that uses a variance as a scale, and posterior SBC for NUTS and ADVI.
  * `notebooks/BW/14.05-Exercises.jl`: exercises 14.1 (reciprocal regression) and 14.2 (bioassay).
  * `notebooks/BW/14.06-Exercises, SBC for the bioassay model.jl`: exercises 14.3 and 14.4 (prior scales and designs).
  * `notebooks/BW/14.07-Exercises, SBC for the exam model.jl`: exercise 14.5.
* Chapter 15: Statistical modeling as software development (the chapter has no code; the notebooks illustrate the sections)
  * `notebooks/BW/15.01-Writing code for single or multiple uses.jl`: a single-use Stan program against one with the data size and prior as data, off-label use of a log transform, a prior whose strength grows with the number of predictors, and a notebook line turned into a checked, documented function.
  * `notebooks/BW/15.02-Version control.jl`: git in a temporary repository (commits, a tag for a report, diff, recovering an old version and fitting both versions), and a provenance record for the project's own repositories.
  * `notebooks/BW/15.03-Testing as you go.jl`: tests for a standardization function and for an Euler solver against an exact solution.
  * `notebooks/BW/15.04-Making it essentially reproducible.jl`: seeds and Monte Carlo error, floating-point summation order, self-contained scripts run in a fresh Julia process, and recording package, Julia and CmdStan versions.
  * `notebooks/BW/15.05-Making it readable and maintainable.jl`: self-documenting declarations and library functions, and a Stan functions block shared between models.
  * `notebooks/BW/15.06-Exercises.jl`: exercises 15.1-15.4.
* Chapter 16: Coding a series of models: simulated data of movie ratings
  * `notebooks/BW/16.01-Model for two movies.jl`: two movies with 2 and 100 ratings (`ratings_1.stan`), and a vectorized against a looped likelihood.
  * `notebooks/BW/16.02-Extending the model to J movies.jl`: 40 simulated movies, checking estimates against the true values (Figures 16.1, 16.2).
  * `notebooks/BW/16.03-Item-response model for raters and movies.jl`: movie and rater parameters with balanced and genre-dependent rating patterns, and raw averages against the model (Figures 16.3-16.5).
* Chapter 17: Prior specification for regression models: reanalysis of a sleep study
  * `notebooks/BW/17.01-Priors for linear models.jl`: the data (Figure 17.1), a prior predictive check (Figure 17.2), and prior sensitivity for weak, narrow normal and narrow t priors on the slope (Figures 17.3, 17.4).
  * `notebooks/BW/17.02-Priors for linear multilevel models.jl`: varying intercepts, then varying intercepts and slopes with an LKJ prior (Figures 17.5-17.7).
  * `notebooks/BW/17.03-Priors for generalized linear multilevel models.jl`: lognormal regression and multilevel models, priors on the log scale (Figures 17.8, 17.9).
  * `notebooks/BW/17.04-Model checking.jl`: PSIS-LOO with refits, predictive intervals, a Student t data model, LOO-PIT and a log-t model with a Jacobian correction (Figures 17.10-17.12).
* Chapter 18: Predictive model checking and comparison: clinical trial
  * `notebooks/BW/18.01-Initial models.jl`: the nabiximols trial data (Figure 18.1), normal and binomial models, and comparing discrete and continuous data models with LOO-CV (Figure 18.2).
  * `notebooks/BW/18.02-Model extension and sensitivity analysis.jl`: posterior predictive and LOO-PIT checks (Figures 18.3-18.5), the beta-binomial model, reliability diagrams (Figure 18.6) and prior sensitivity (Figure 18.7).
  * `notebooks/BW/18.03-Model refinement and treatment effect.jl`: the baseline as a predictor (Figure 18.8) and the treatment effect for a new participant (Figures 18.9-18.11).
  * `notebooks/BW/18.04-Sensitivity to the data model and predictive performance.jl`: normal against beta-binomial models for 4-week and 12-week counts (Figure 18.12), and the predictive value of the treatment variable.
* Chapter 19: Building up to a hierarchical model: coronavirus testing
  * `notebooks/BW/19.01-A test with uncertain sensitivity and specificity.jl`: the Santa Clara antibody study with pooled calibration data (Figures 19.1, 19.2), shortest posterior intervals.
  * `notebooks/BW/19.02-Hierarchical model for varying testing conditions.jl`: hierarchical specificity and sensitivity with weak and strong priors (Figures 19.3, 19.4).
  * `notebooks/BW/19.03-Prior sensitivity analysis.jl`: the prevalence against the hyperprior scales, 55 MCMC runs (Figure 19.5).
  * `notebooks/BW/19.04-Extensions of the model.jl`: multilevel regression and poststratification, fitted to simulated data.
* Chapter 20: Using a fitted model for decision analysis: mixture model for time series competition
  * `notebooks/BW/20.01-Mixture model for a time series competition.jl`: the data (Figures 20.1, 20.2), a mixture model for the least squares slopes, and the decision whether to enter the competition.
* Chapter 21: Posterior predictive checking: stochastic learning in dogs
  * `notebooks/BW/21.01-A series of models.jl`: logistic and logarithmic learning models, non-hierarchical and hierarchical, posterior predictive simulations (Figure 21.4) and PSIS-LOO.
  * `notebooks/BW/21.02-Further model checking.jl`: test statistic, predictions per dog, calibration, PAV-adjusted residuals, prior sensitivity and leave-future-out cross validation (Figures 21.5-21.9).
  * `notebooks/BW/21.03-Summarizing inferences and simulated-data experimentation.jl`: posterior simulations of the dog parameters and fits to simulated data (Figures 21.10-21.14).
* Chapter 22: Incremental development and testing: black cat adoptions
  * `notebooks/BW/22.01-Synthetic data and censoring.jl`: geometric waiting time models without and with censoring, tested on simulated cats, survival curves (Figures 22.1-22.3).
  * `notebooks/BW/22.02-Censoring as missing data and discrete outcomes.jl`: imputing the censored waiting times, and the Poisson version.
* Chapter 23: Debugging a model: World Cup football
  * `notebooks/BW/23.01-Finding the bug.jl`: team abilities from score differentials, the posterior predictive check that reveals the bug, and the corrected model (Figures 23.1-23.5).
  * `notebooks/BW/23.02-Prior rankings and a discrete-data model.jl`: the model without prior rankings (Figure 23.6), discrete models with latent or integrated continuous outcomes.
  * `notebooks/BW/23.03-Evaluating models based on predictive accuracy.jl`: LOO comparisons of continuous, discrete and square-root models, mean predictive probabilities, Poisson models, LOO-PIT.
* Chapter 24: Leave-one-out cross validation model checking and comparison: roaches
  * `notebooks/BW/24.01-Poisson and negative binomial models.jl`: posterior and LOO predictive checks (density overlay, discrete rootogram, PIT-ECDF, LOO-PIT, reliability diagram) and PSIS-LOO comparisons (Figures 24.1-24.11).
  * `notebooks/BW/24.02-Poisson model with varying intercepts.jl`: failing PSIS-LOO, K-fold cross validation and integrated LOO (Figures 24.12-24.17).
  * `notebooks/BW/24.03-Zero-inflated negative binomial model.jl`: calibration, treatment effect as a ratio of expected counts, prior sensitivity and the predictive relevance of the treatment (Figures 24.18-24.21).
* Chapter 25: Model building and expansion: golf putting
  * `notebooks/BW/25.01-Logistic regression and a model from first principles.jl`: logistic regression, the geometry-based model, and the check against the new data (Figures 25.1-25.5).
  * `notebooks/BW/25.02-Model expansion for the new data.jl`: angle and distance model, Pathfinder initialization, error terms, integrated PSIS-LOO and the constant-error model (Figures 25.7-25.10).
* Chapter 26: Model building with latent variables: Markov models for animal movement
  * `notebooks/BW/26.01-A hidden Markov model for white shark movements.jl`: shark tracks, step lengths and turning angles, the two-state HMM with the forward algorithm, ordered means, non-exchangeable priors and relabeling (Figures 26.1-26.5).
  * `notebooks/BW/26.02-State decoding and model checking.jl`: forward-backward state probabilities, forward-filtering backward-sampling, state-dependent distributions, pseudo-residuals and posterior predictive state sequences (Figures 26.6-26.9).
  * `notebooks/BW/26.03-Covariates in the transition probabilities.jl`: chum, sex and time of day in the transition probabilities.
  * `notebooks/BW/26.04-Varying intercepts by track.jl`: non-centered varying intercepts by track (Figure 26.10).
* Chapter 27: Model building: time-series decomposition for birthdays
  * `notebooks/BW/27.01-The data and additive decompositions.jl`: births per day 1969-1988, averages by day of week and day of year, and an additive multilevel model (Figures 27.2-27.6).
  * `notebooks/BW/27.02-Gaussian process models and the inference workflow.jl`: Hilbert space GP models 1-4 with optimization, Laplace, short MCMC and Pathfinder initialization (Figures 27.8-27.13).
  * `notebooks/BW/27.03-Special days and priors for the day-of-year effects.jl`: models 5-8 with day-of-year and floating special-day effects, normal, Student-t and regularized horseshoe priors, PSIS-LOO (Figures 27.14-27.15).
  * `notebooks/BW/27.04-The final model.jl`: the Student-t model with longer chains (Figure 27.16).
* Chapter 28: Models for regression coefficients and variable selection: Student grades
  * `notebooks/BW/28.01-Priors for regression coefficients.jl`: flat, wide normal, scaled normal, regularized horseshoe and R2D2 priors; implied priors on R², posterior and LOO-R², LOO comparison (Figures 28.1-28.3).
  * `notebooks/BW/28.02-Marginal posteriors and model checking.jl`: marginal posteriors with the R2D2 prior, nearly collinear coefficients, posterior predictive and LOO-PIT checks (Figures 28.4-28.6).
  * `notebooks/BW/28.03-Projection predictive variable selection.jl`: projection predictive variable selection for the math and Portuguese grades, implemented for the Gaussian model (Figures 28.8-28.14).
* Chapter 29: Sampling problems with latent variables: No vehicles in the park
  * `notebooks/BW/29.01-Fitting and understanding the model.jl`: the item-response model fitted with MixedModels.jl (as lme4 in the book), interpreting the estimates, a fake-data check, item and respondent intercepts (Figures 29.1-29.2).
  * `notebooks/BW/29.02-Non-centered parameterizations.jl`: the non-centered Stan models, without and with sum-to-zero constraints (Figures 29.3-29.4).
  * `notebooks/BW/29.03-Centered parameterization and comparison to lme4.jl`: centered parameterization, centered predictors, the final model and the comparison with the marginal maximum likelihood fit (Figure 29.5).
* Chapter 30: Challenge of multimodality: Differential equation for planetary motion
  * `notebooks/BW/30.01-The simplified model.jl`: simulated data, chains stuck in minor modes (the saved run with default initial values), the likelihood by quadrature, simulated orbits, and Pathfinder initialization (Figures 30.1-30.3, 30.5a).
  * `notebooks/BW/30.02-The full model.jl`: the conditional likelihood of the star's position, and the full model with Pathfinder initialization (Figures 30.4, 30.5b).
* Chapter 31: Simulation-based calibration checking in model development workflow
  * `notebooks/BW/31.01-Developing the mixture submodel.jl`: the `log_mix` bug, label switching, the ordered mixture and SBC without the fits that diverged (Figures 31.1-31.4).
  * `notebooks/BW/31.02-Developing the logistic regression submodel.jl`: a missing intercept and a duplicate prior found with SBC, simulated vs estimated values and the log likelihood as a derived quantity (Figures 31.5-31.8).
  * `notebooks/BW/31.03-Putting it together.jl`: the combined model, rejecting simulated datasets by their Fano factor, SBC with 500 simulations, coverage and simulated vs estimated values (Figures 31.9-31.11).

Parts of the book not covered yet, and results that deviate from the book, are listed by chapter in [docs/Todo.md](docs/Todo.md).

Any feedback is appreciated. Please open an issue if you have questions or suggestions.

## Testing

`test/runtests.jl` runs every notebook, each in its own Julia process, and records one test per notebook:

```
$ julia --project=. test/runtests.jl
```

`BWP_NOTEBOOKS` (run only notebooks whose path matches this regular expression, e.g. `BW/25.0` or `BW/1[0-2]`), `BWP_NTASKS` (notebooks run at once, default 4) and `BWP_TIMEOUT` (seconds per notebook, default 1200) control the run. The test checks that every cell runs; it does not check plots or interactive behaviour. On GitHub, CI runs all notebooks in 11 parallel chapter groups, with CmdStan 2.40.0 built and cached as in CmdStan.jl's CI.

## Acknowledgements

This project follows the structure of [StatisticalRethinkingCmdStanPluto.jl](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingCmdStanPluto.jl).
