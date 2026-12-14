### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 6c3a7ece-8033-4442-9252-cda87b76b99b
using Pkg

# ╔═╡ 97926e00-cccb-4009-b66c-b99500447c8a
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ ca275194-4bac-4c30-b949-fd5f7b0e5d06
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ d8110eb9-2163-4678-b6da-45c6064043c4
md" ## Chapter 17.4 - Prior specification for regression models, a sleep study: model checking."

# ╔═╡ f99e62b7-0277-4c79-9d68-e2a9b13732aa
md" ##### Set page layout for notebook."

# ╔═╡ e78fa3a5-018c-4ef5-b3a6-ef56eb183a39
notebook_layout()

# ╔═╡ 5d6002ca-b263-4a92-b8b3-41f25b4c3c99
md"""
Section 17.4 of the book: PSIS-LOO comparison of the normal and lognormal multilevel models (with refits for observations with high Pareto k), posterior and LOO predictive intervals (Figures 17.10, 17.11), a Student ``t`` data model, LOO-PIT (Figure 17.12), and a log-``t`` model compared with a Jacobian correction.
"""

# ╔═╡ 2cc77923-d629-4b8f-bf0a-9729ee3ba471
begin
	sleep = CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame)
	# days 0-1 were adaptation and training, day 2 the baseline: drop days 0-1, day 2 becomes day 0
	sleep = filter(:days => >=(2), sleep)
	sleep.days .-= 2
	subjects = unique(sleep.subj)
	sleep.j = indexin(sleep.subj, subjects)
	(N = nrow(sleep), people = length(subjects), days = extrema(sleep.days))
end

# ╔═╡ 92c4f99c-6ed1-4510-a87f-9a225ac336dc
md"
All models of the chapter are fitted with one Stan program, which plays the role of the `brms` formulas of the book: a normal, lognormal or Student ``t`` data model (`family`), no varying effects, varying intercepts, or varying intercepts and slopes per person (`K`), and the prior parameters as data. As in `brms`, the predictor is centered, `Intercept` is the intercept at the mean number of days, and `b0` the intercept at day 0. The log prior density `lprior` and the pointwise log likelihood `log_lik` are saved for power-scaling sensitivity analysis and cross validation; `w` can leave observations out of the likelihood.
"

# ╔═╡ 4262f153-b9b0-4812-a7cc-62e32a5f5e4a
stan_sleep = "
functions {
  // pointwise log likelihood: 1 normal, 2 lognormal, 3 Student t
  vector pointwise_ll(vector y, vector mu, real sigma, int family, real nu) {
    int N = rows(y);
    vector[N] ll;
    for (n in 1:N) {
      if (family == 1) ll[n] = normal_lpdf(y[n] | mu[n], sigma);
      else if (family == 2) ll[n] = lognormal_lpdf(y[n] | mu[n], sigma);
      else ll[n] = student_t_lpdf(y[n] | nu, mu[n], sigma);
    }
    return ll;
  }
}
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] x;                         // days of sleep deprivation
  vector[N] y;                         // reaction time (or its log)
  int<lower=1, upper=3> family;        // 1 normal, 2 lognormal, 3 Student t
  int<lower=0, upper=2> K;             // varying effects: none, intercept, intercept and slope
  real prior_int_mean;
  real<lower=0> prior_int_sd;
  real<lower=0> prior_b_sd;
  int<lower=0, upper=1> prior_b_t;     // 0: normal, 1: Student t with 7 degrees of freedom
  real<lower=0> prior_sigma_rate;
  vector<lower=0>[2] prior_sd_rate;
  int<lower=0, upper=1> prior_only;
  vector<lower=0, upper=1>[N] w;       // 0 leaves an observation out of the likelihood
}
transformed data {
  real xbar = mean(x);
  vector[N] xc = x - xbar;
}
parameters {
  real Intercept;                      // intercept at the mean of x
  real b;
  real<lower=0> sigma;
  array[family == 3 ? 1 : 0] real<lower=1> nu;
  vector<lower=0>[K] sd_subj;
  cholesky_factor_corr[K] L;
  matrix[K, J] z;
}
transformed parameters {
  matrix[J, K] r = (diag_pre_multiply(sd_subj, L) * z)';
  vector[N] mu = Intercept + b * xc;
  real lprior = normal_lpdf(Intercept | prior_int_mean, prior_int_sd)
                + (prior_b_t == 1 ? student_t_lpdf(b | 7, 0, prior_b_sd) : normal_lpdf(b | 0, prior_b_sd))
                + exponential_lpdf(sigma | prior_sigma_rate);
  if (K >= 1) {
    mu += r[subj, 1];
    lprior += exponential_lpdf(sd_subj | prior_sd_rate[1:K]);
  }
  if (K == 2) {
    mu += r[subj, 2] .* x;
    lprior += lkj_corr_cholesky_lpdf(L | 1);
  }
  if (family == 3) lprior += gamma_lpdf(nu[1] | 2, 0.1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  if (!prior_only) target += dot_product(w, pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1));
}
generated quantities {
  real b0 = Intercept - b * xbar;      // intercept at day 0
  real cor = K == 2 ? multiply_lower_tri_self_transpose(L)[1, 2] : 0;
  vector[N] log_lik = pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1);
  vector[N] y_rep;
  for (n in 1:N) {
    if (family == 1) y_rep[n] = normal_rng(mu[n], sigma);
    else if (family == 2) {
      real ly = normal_rng(mu[n], sigma);
      y_rep[n] = ly < 700 ? exp(ly) : positive_infinity();
    } else y_rep[n] = student_t_rng(nu[1], mu[n], sigma);
  }
}
";

# ╔═╡ 7868b9c0-3ced-49c0-8486-7bd830aa5277
begin
	sleep_model = StanModel("sleep", stan_sleep)
	# data for the Stan program; the defaults are the priors of the book's first model
	sleep_data(; y = Float64.(sleep.reaction), family = 1, K = 0, prior_int_mean = 250.0, prior_int_sd = 100.0, prior_b_sd = 20.0,
		prior_b_t = 0, prior_sigma_rate = 0.02, prior_sd_rate = [0.04, 0.04], prior_only = 0, w = ones(nrow(sleep))) =
		(N = nrow(sleep), J = length(subjects), subj = sleep.j, x = Float64.(sleep.days), y, family, K,
		 prior_int_mean, prior_int_sd, prior_b_sd, prior_b_t, prior_sigma_rate, prior_sd_rate, prior_only, w)
	fit_sleep(; seed = 1234, kwargs...) = stan(sleep_model, Sample(); data = sleep_data(; kwargs...), seed)
	draws_of(post, name, n) = Matrix(post[:, ["$name.$i" for i in 1:n]])
	# posterior summary in the style of brms
	function brms_summary(fit, vars)
		post = posterior_df(fit)
		DataFrame([(parameter = v, Estimate = mean(post[:, v]), Est_Error = std(post[:, v]),
			l_95 = quantile(post[:, v], 0.025), u_95 = quantile(post[:, v], 0.975)) for v in vars])
	end
end;

# ╔═╡ f5d63cda-ba8b-4634-94b6-1d064aa43470
begin
	ln_priors = (prior_int_mean = 5.0, prior_int_sd = 0.55, prior_b_sd = 0.2, prior_sigma_rate = 6.0, prior_sd_rate = [6.0, 10.0])
	lin_priors = (prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.1])
	settings = Dict(
		"fit3" => (; K = 1, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.04]),
		"fit4" => (; K = 2, lin_priors...),
		"fit5" => (; family = 2, K = 2, ln_priors...),
		"fit3t" => (; family = 3, K = 1, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.04]),
		"fit4t" => (; family = 3, K = 2, lin_priors...),
		# log-t: the t model for log reaction times, with the priors of fit4t as in the book's update()
		"fit4lt" => (; family = 3, K = 2, y = log.(Float64.(sleep.reaction)), lin_priors...))
	fits = Dict(name => posterior_df(fit_sleep(; s...)) for (name, s) in settings)
end;

# ╔═╡ cbd9ff5a-69dc-4d67-93f2-da8fa0de0752
md"
PSIS-LOO with refits: for observations with Pareto ``k > 0.7`` the model is refitted without the observation (``w_i = 0``), and its log predictive density is computed from the refit, like `reloo = TRUE` in `brms`.
"

# ╔═╡ 3e00ca41-cdcf-447e-aeec-c1dfdce34ebf
function loo_reloo(name; kmax = 0.7)
	post = fits[name]
	ll = draws_of(post, "log_lik", nrow(sleep))
	_, loos, ks = psisloo(ll)
	loos = copy(loos)
	for i in findall(>(kmax), ks)
		w = ones(nrow(sleep)); w[i] = 0
		refit = posterior_df(fit_sleep(; settings[name]..., w))
		lli = refit[:, "log_lik.$i"]
		loos[i] = maximum(lli) + log(mean(exp.(lli .- maximum(lli))))
	end
	(loos = loos, ks = ks, refits = count(>(kmax), ks))
end;

# ╔═╡ b3749f4c-763e-4aeb-bf7e-bd2335f6a1be
begin
	loo = Dict(name => loo_reloo(name) for name in ["fit3", "fit4", "fit5", "fit3t", "fit4t"])
	DataFrame([(model = n, elpd_loo = sum(loo[n].loos), refits = loo[n].refits) for n in ["fit3", "fit4", "fit5", "fit3t", "fit4t"]])
end

# ╔═╡ 12050b13-f3f7-4255-9483-d1bc02ba8537
loo_compare(["fit5" => loo["fit5"].loos, "fit4" => loo["fit4"].loos])

# ╔═╡ 43051c6d-2509-49cd-81bd-4b6ee51aedb8
md"
The book: fit4 ``-10.6`` (se 4.1) relative to the lognormal fit5. The lognormal model predicts better. The refits matter here: fit4 and fit5 each have 4 observations with ``k > 0.7``.

#### Figure 17.10: posterior predictive intervals (50% and 90%) and the observations, normal and lognormal multilevel models.
"

# ╔═╡ 21c8162d-fb83-4c0b-8421-b012137be926
function interval_plot!(ax, lo50, hi50, lo90, hi90, med)
	n = eachindex(sleep.reaction)
	rangebars!(ax, n, lo90, hi90; color = (:steelblue, 0.4), linewidth = 1)
	rangebars!(ax, n, lo50, hi50; color = :steelblue, linewidth = 2)
	scatter!(ax, n, med; color = :steelblue, markersize = 4)
	scatter!(ax, n, sleep.reaction; color = :black, markersize = 5)
	ax
end;

# ╔═╡ c3e5afdc-daa4-4833-b0fa-626dd5f8950e
let
	f = Figure(; size = (1100, 400))
	for (i, name) in enumerate(["fit4", "fit5"])
		yrep = draws_of(fits[name], "y_rep", nrow(sleep))
		q(p) = [quantile(c, p) for c in eachcol(yrep)]
		interval_plot!(Axis(f[1, i]; xlabel = "Data point (index)", ylabel = "Reaction time (ms)", title = name), q(0.25), q(0.75), q(0.05), q(0.95), q(0.5))
	end
	f
end

# ╔═╡ 30ff755f-517c-42c6-a43d-fd03aba57409
md" #### Figure 17.11: LOO predictive intervals for the normal multilevel model (PSIS-weighted quantiles)."

# ╔═╡ 992d0962-adf8-40a4-9652-40eaa5f84b77
let post = fits["fit4"]
	yrep = draws_of(post, "y_rep", nrow(sleep))
	w, _ = psis_weights(draws_of(post, "log_lik", nrow(sleep)))
	q(p) = [quantile(yrep[:, i], Weights(w[:, i]), p) for i in 1:nrow(sleep)]
	f = Figure(; size = (650, 400))
	interval_plot!(Axis(f[1, 1]; xlabel = "Data point (index)", ylabel = "Reaction time (ms)", title = "fit4, LOO predictive intervals"), q(0.25), q(0.75), q(0.05), q(0.95), q(0.5))
	f
end

# ╔═╡ f7c303f8-b5ab-4a93-bb84-5542a2464e30
md"
Some observations are far outside the intervals. A Student ``t`` data model (``\nu \sim \text{gamma}(2, 0.1)``, ``\nu > 1``, the `brms` default) allows for these outliers:
"

# ╔═╡ 819b4dde-f3d4-459c-94ad-1bf5f5a7f20d
DataFrame([(parameter = v, Estimate = mean(fits["fit4t"][:, v]), Est_Error = std(fits["fit4t"][:, v]),
	l_95 = quantile(fits["fit4t"][:, v], 0.025), u_95 = quantile(fits["fit4t"][:, v], 0.975))
	for v in ["sd_subj.1", "sd_subj.2", "cor", "b0", "b", "sigma", "nu.1"]])

# ╔═╡ 4a1b691a-ce38-4d08-a42b-b0073dfa2c38
md"
The book: ``\sigma`` 12.23 and ``\nu`` 2.63 (1.55, 4.40): much thicker tails than the normal.

#### Figure 17.12: LOO-PIT ECDF with 95% simultaneous band, normal and ``t`` multilevel models.
"

# ╔═╡ 08ee1a56-463f-4dc9-9cb4-909936a8a4dd
let
	f = Figure(; size = (1000, 420))
	z, lo, hi = pit_ecdf_band(nrow(sleep))
	for (i, name) in enumerate(["fit4", "fit4t"])
		post = fits[name]
		pit = loo_pit(draws_of(post, "y_rep", nrow(sleep)), Float64.(sleep.reaction), draws_of(post, "log_lik", nrow(sleep)))
		ax = Axis(f[1, i]; xlabel = "LOO-PIT", ylabel = "ECDF", title = name, aspect = 1)
		band!(ax, z, lo, hi; color = (:grey, 0.3))
		lines!(ax, [0, 1], [0, 1]; color = :grey)
		e = ecdf(pit)
		lines!(ax, z, e.(z); color = :black)
	end
	f
end

# ╔═╡ e0338826-f5c0-4c4f-bf39-4f8f839fed5e
md"
The normal model's ECDF is S-shaped: the LOO predictive distributions are too wide for most observations, because a few outliers inflate ``\sigma``. The ``t`` model is well calibrated. (The book also shows the POT uniformity test of Tesso and Vehtari; here only the simultaneous ECDF band is drawn.)
"

# ╔═╡ 7b318e6a-d36a-4a8f-b172-cc611337cf15
loo_compare(["fit4t" => loo["fit4t"].loos, "fit4" => loo["fit4"].loos])

# ╔═╡ ea0653de-881d-446c-9e59-379bf78bad2e
md"
The book: fit4 ``-38.7`` (se 12.5). Adding the varying slopes helps more with the ``t`` model, which separates outliers from differences between people (book: ``-15.3`` (9.0) for fit3 against fit4, ``-44.8`` (8.6) for fit3t against fit4t):
"

# ╔═╡ 9d93a803-7005-4f36-bbac-f149df88edc7
vcat(loo_compare(["fit4" => loo["fit4"].loos, "fit3" => loo["fit3"].loos]), loo_compare(["fit4t" => loo["fit4t"].loos, "fit3t" => loo["fit3t"].loos]))

# ╔═╡ 0c89fd8a-a63a-4964-886b-223e058f5565
md"
### The log-``t`` model

The log-``t`` model fits ``\log y``, so its log predictive densities are for ``\log y``. To compare them with the ``t`` model on ``y``, add the log Jacobian ``\log |d \log y / dy| = -\log y``.
"

# ╔═╡ fd42d399-5aec-4086-9dce-0969da663f1a
begin
	_, loos_4lt, ks_4lt = psisloo(draws_of(fits["fit4lt"], "log_lik", nrow(sleep)))
	(max_k_fit4lt = maximum(ks_4lt), comparison = loo_compare(["fit4lt" => loos_4lt .- log.(sleep.reaction), "fit4t" => loo["fit4t"].loos]))
end

# ╔═╡ b34c95d8-a49d-49ea-bec5-d77aad2a5899
md"
The book: fit4t ``-3.7`` (se 2.2) relative to fit4lt. With ``|\text{elpd\_diff}| < 4`` the standard error is likely underestimated and the normal approximation unreliable, but the difference is small anyway: no practical difference in predictive performance.
"

# ╔═╡ Cell order:
# ╠═6c3a7ece-8033-4442-9252-cda87b76b99b
# ╠═97926e00-cccb-4009-b66c-b99500447c8a
# ╠═ca275194-4bac-4c30-b949-fd5f7b0e5d06
# ╟─d8110eb9-2163-4678-b6da-45c6064043c4
# ╟─f99e62b7-0277-4c79-9d68-e2a9b13732aa
# ╠═e78fa3a5-018c-4ef5-b3a6-ef56eb183a39
# ╟─5d6002ca-b263-4a92-b8b3-41f25b4c3c99
# ╠═2cc77923-d629-4b8f-bf0a-9729ee3ba471
# ╟─92c4f99c-6ed1-4510-a87f-9a225ac336dc
# ╠═4262f153-b9b0-4812-a7cc-62e32a5f5e4a
# ╠═7868b9c0-3ced-49c0-8486-7bd830aa5277
# ╠═f5d63cda-ba8b-4634-94b6-1d064aa43470
# ╟─cbd9ff5a-69dc-4d67-93f2-da8fa0de0752
# ╠═3e00ca41-cdcf-447e-aeec-c1dfdce34ebf
# ╠═b3749f4c-763e-4aeb-bf7e-bd2335f6a1be
# ╠═12050b13-f3f7-4255-9483-d1bc02ba8537
# ╟─43051c6d-2509-49cd-81bd-4b6ee51aedb8
# ╠═21c8162d-fb83-4c0b-8421-b012137be926
# ╠═c3e5afdc-daa4-4833-b0fa-626dd5f8950e
# ╟─30ff755f-517c-42c6-a43d-fd03aba57409
# ╠═992d0962-adf8-40a4-9652-40eaa5f84b77
# ╟─f7c303f8-b5ab-4a93-bb84-5542a2464e30
# ╠═819b4dde-f3d4-459c-94ad-1bf5f5a7f20d
# ╟─4a1b691a-ce38-4d08-a42b-b0073dfa2c38
# ╠═08ee1a56-463f-4dc9-9cb4-909936a8a4dd
# ╟─e0338826-f5c0-4c4f-bf39-4f8f839fed5e
# ╠═7b318e6a-d36a-4a8f-b172-cc611337cf15
# ╟─ea0653de-881d-446c-9e59-379bf78bad2e
# ╠═9d93a803-7005-4f36-bbac-f149df88edc7
# ╟─0c89fd8a-a63a-4964-886b-223e058f5565
# ╠═fd42d399-5aec-4086-9dce-0969da663f1a
# ╟─b34c95d8-a49d-49ea-bec5-d77aad2a5899
