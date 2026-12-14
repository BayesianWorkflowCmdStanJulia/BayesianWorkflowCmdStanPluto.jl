### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 912bd17d-2910-43d4-84b3-37936cb4a186
using Pkg

# ╔═╡ 9cac216e-9701-465e-bc2e-c1e816724e70
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 59fc1021-bc0a-4e65-a0d9-59b8fdc2847d
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ c753343d-66fe-4c88-b8d0-d5545e638524
md" ## Chapter 9.4 - Comparing and improving models: model selection using predictive performance."

# ╔═╡ fad4f7fb-ca5f-4904-962a-26abca778506
md" ##### Set page layout for notebook."

# ╔═╡ 2b7b481c-7981-4b5d-8ef7-640da51d7129
notebook_layout()

# ╔═╡ f069a199-d40d-4ac8-bc97-5ae8bc154738
md"""
Section 9.4 of the book: comparing models by their expected log predictive density estimated with leave-one-out cross validation (PSIS-LOO), and the normal approximation for the uncertainty of the difference (equations 9.1-9.5), for three examples: primate milk, the sleep study and the roaches. The book fits the models with `rstanarm` and `brms`; here they are written in Stan. For observations with Pareto k > 0.7 the exact leave-one-out fit is computed by refitting, like `reloo` in `brms` (the book uses moment matching for some models instead).
"""

# ╔═╡ 29ba7b43-5e99-4d36-8eb5-33efbce40e2d
lse(x) = (m = maximum(x); m + log(sum(exp.(x .- m))));

# ╔═╡ 48b4ff11-b2dc-4d8a-8ef1-4a1ff26a44e6
function fit_loo(model, data; seed = 1, sampler = Sample())
	post = posterior_df(stan(model, sampler; data, seed))
	ll = Matrix(select(post, r"^log_lik\."))
	_, loos, ks = psisloo(ll)
	(post = post, loos = loos, ks = ks)
end;

# ╔═╡ 8b269913-2d02-400a-a388-77cc7dd9927a
# Exact leave-one-out refits (like `reloo` in brms) for the observations with Pareto k above 0.7:
# the left-out observation gets weight 0 in the likelihood, and its log predictive density is
# computed from the refit's log_lik draws.
function reloo(model, data, fit; threshold = 0.7, max_refits = 30, seed = 1)
	bad = findall(>(threshold), fit.ks)
	length(bad) > max_refits && return (loos = fit.loos, refits = 0, high_k = length(bad))
	loos = copy(fit.loos)
	for i in bad
		w = ones(data.N); w[i] = 0
		ll = Matrix(select(posterior_df(stan(model, Sample(); data = merge(data, (w = w,)), seed)), r"^log_lik\."))
		loos[i] = lse(ll[:, i]) - log(size(ll, 1))
	end
	(loos = loos, refits = length(bad), high_k = length(bad))
end;

# ╔═╡ 91625707-63be-46d0-8014-873bb62db105
md" ### Primate milk."

# ╔═╡ fe851117-de83-4b58-8923-55e2bca69f9c
md"
17 species with complete data; energy content of milk (kcal per g), neocortex percentage and log female body mass, all standardized. Priors normal(0, 1) on the intercept and coefficients, exponential(1) on ``\sigma``.
"

# ╔═╡ 4163db9b-5c40-4f5d-9d50-0e5284ccf666
begin
	milk = dropmissing(CSV.read(bw_datadir("milk", "milk.csv"), DataFrame; delim = ';', missingstring = "NA"), [:kcal_per_g, :neocortex_perc, :mass])
	std_(v) = (v .- mean(v)) ./ std(v)
	kcal, neocortex, logmass = std_(milk.kcal_per_g), std_(milk.neocortex_perc), std_(log.(milk.mass))
	nrow(milk)
end

# ╔═╡ 2c1516c3-4975-4704-a193-c0c67bd0a9ce
stan_lin_reg = "
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  vector[N] y;
  vector<lower=0, upper=1>[N] w;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  vector[N] mu = alpha + X * beta;
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  sigma ~ exponential(1);
  for (i in 1:N) target += w[i] * normal_lpdf(y[i] | mu[i], sigma);
}
generated quantities {
  vector[N] log_lik;
  {
    vector[N] mu = alpha + X * beta;
    for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu[i], sigma);
  }
}
";

# ╔═╡ fa3c8bd1-af5a-4f34-8869-df434213d6b1
begin
	m_lin = StanModel("lin_reg", stan_lin_reg)
	milk_X = Dict("M1" => zeros(17, 0), "M2" => hcat(neocortex), "M3" => hcat(logmass), "M4" => hcat(neocortex, logmass))
	milk_fits = Dict(k => fit_loo(m_lin, (N = 17, K = size(X, 2), X = X, y = kcal, w = ones(17))) for (k, X) in milk_X)
	[k => pk_qualify(milk_fits[k].ks) for k in sort(collect(keys(milk_fits)))]
end

# ╔═╡ 96076b62-ca53-47c9-8c75-1564f4a8b8f4
md"
Compared with the intercept-only model M1; `p_better` is ``\hat{p}(\text{elpd}(M_k, M_1 | y) > 0)`` from the normal approximation (9.4). The book gets ``-0.6 \pm 0.6`` (0.16), ``0.3 \pm 1.2`` (0.60) and ``4.2 \pm 2.4`` (0.96) for M2, M3 and M4.
"

# ╔═╡ 0558c70b-91d0-4df6-8bac-16ac3f6190b0
milk_cmp = loo_compare(["M$k" => milk_fits["M$k"].loos for k in 1:4]; reference = "M1")

# ╔═╡ 3bb400a7-5b9a-4624-ad96-0126d550d061
md"
With only 17 observations the standard error is likely underestimated. Doubling it, a conservative heuristic, still gives M4 a fairly high probability of predicting better:
"

# ╔═╡ c426aabe-02a0-46cd-b005-10271061c6de
(p_M4_better_doubled_se = cdf(Normal(), milk_cmp.elpd_diff[4] / (2 * milk_cmp.se_diff[4])),)

# ╔═╡ 9be6ab44-86d7-4cb3-a43c-44f20287b1c5
md"
Neither predictor alone helps, but together they do: neocortex and log mass are correlated, and the information is in their difference. The 95% posterior intervals of the coefficients in M4, on the standardized scale (the book's intervals, (1.1, 3.7) and (-0.12, -0.04), are on other scales):
"

# ╔═╡ 1a87683d-11af-4dcb-b095-6d89101056d9
let
	p = milk_fits["M4"].post
	(beta_neocortex = quantile(p[:, "beta.1"], [0.025, 0.975]), beta_logmass = quantile(p[:, "beta.2"], [0.025, 0.975]),
	 posterior_correlation = cor(p[:, "beta.1"], p[:, "beta.2"]))
end

# ╔═╡ 23ef29b2-3845-4ee9-9b0c-4989583106ba
md" ### Sleep study."

# ╔═╡ c99fe21b-34c9-49a1-8ae4-e00875b0ca0e
md"
Reaction times for 18 subjects on days 2-9 of sleep restriction (days counted from day 2), as in Chapter 17. Three models, each with a normal and a t data model: M1 a linear regression on days; M2 adding a varying intercept by subject; M3 a varying intercept and slope with correlation (LKJ(1) prior). Half-normal(0, 60) priors on the scales, normal(0, 50) on the slope, gamma(2, 0.1) on the degrees of freedom.
"

# ╔═╡ 02c3a786-f725-4f80-a054-0a83575a5a29
begin
	sleep = filter(:days => >=(2), CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame))
	subjects = unique(sleep.subj)
	sleep_data = (N = nrow(sleep), J = length(subjects), subj = indexin(sleep.subj, subjects),
		days = Float64.(sleep.days .- 2), y = Float64.(sleep.reaction), w = ones(nrow(sleep)))
	(observations = sleep_data.N, subjects = sleep_data.J)
end

# ╔═╡ fc47c2e4-8d40-4e91-abd3-2f701146e6b1
stan_sleep = "
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] days;
  vector[N] y;
  vector<lower=0, upper=1>[N] w;
  int<lower=0, upper=2> varying;    // 0: none, 1: intercept, 2: intercept and slope
  int<lower=0, upper=1> student;
}
parameters {
  real Intercept;
  real b;
  real<lower=0> sigma;
  array[student] real<lower=1> nu;
  vector<lower=0>[varying] sd_subj;
  matrix[varying, J] z;
  cholesky_factor_corr[2] L;
}
transformed parameters {
  vector[N] mu = Intercept + b * days;
  {
    matrix[J, varying] r;
    if (varying == 1) r = (sd_subj[1] * z)';
    if (varying == 2) r = (diag_pre_multiply(sd_subj, L) * z)';
    if (varying >= 1) mu += r[subj, 1];
    if (varying == 2) mu += r[subj, 2] .* days;
  }
}
model {
  Intercept ~ student_t(3, 290, 60);
  b ~ normal(0, 50);
  sigma ~ normal(0, 60);
  nu ~ gamma(2, 0.1);
  sd_subj ~ normal(0, 60);
  to_vector(z) ~ std_normal();
  L ~ lkj_corr_cholesky(1);
  for (i in 1:N) {
    if (student) target += w[i] * student_t_lpdf(y[i] | nu[1], mu[i], sigma);
    else target += w[i] * normal_lpdf(y[i] | mu[i], sigma);
  }
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N) {
    if (student) log_lik[i] = student_t_lpdf(y[i] | nu[1], mu[i], sigma);
    else log_lik[i] = normal_lpdf(y[i] | mu[i], sigma);
  }
}
";

# ╔═╡ 6583f9c0-3158-4730-9ba8-241c4e186007
begin
	m_sleep = StanModel("sleep", stan_sleep)
	sleep_loo = Dict(map(Iterators.product(0:2, 0:1)) do (v, t)
		data = merge(sleep_data, (varying = v, student = t))
		fit = fit_loo(m_sleep, data; sampler = Sample(; delta = 0.95))
		r = reloo(m_sleep, data, fit)
		"M$(v + 1)" * (t == 1 ? "t" : "") => (fit = fit, loos = r.loos, refits = r.refits)
	end)
	DataFrame([(model = k, high_pareto_k = count(>(0.7), sleep_loo[k].fit.ks), exact_refits = sleep_loo[k].refits)
		for k in ["M1", "M2", "M3", "M1t", "M2t", "M3t"]])
end

# ╔═╡ a0a31bc7-2890-4f6c-b16a-f27d0c639d1a
md"
Normal models compared with M3; the book gets ``-12.7 \pm 9.8`` for M2 and ``-77.8 \pm 20.9`` for M1, so that ``\Pr(\text{M3 better})`` is 0.90 and 0.9999:
"

# ╔═╡ e1e248ff-24a0-45e1-aba1-2100bc9be4d6
let
	c = loo_compare(["M3" => sleep_loo["M3"].loos, "M2" => sleep_loo["M2"].loos, "M1" => sleep_loo["M1"].loos]; reference = "M3")
	c.p_M3_better = 1 .- c.p_better
	c
end

# ╔═╡ 6d1152b4-a9c2-4fbb-b012-479e52cc7ee7
md"
Two observations are outliers for these models (Chapter 17), so the normal approximation may be poorly calibrated. The t models; the book gets ``-41.7 \pm 13.4`` for M3 against M3t, and ``-45.4 \pm 8.5`` and ``-119.1 \pm 15.9`` for M2t and M1t against M3t:
"

# ╔═╡ b2251efc-8a9b-4a3a-89d2-3fc2fd17f05e
loo_compare(["M3t" => sleep_loo["M3t"].loos, "M3" => sleep_loo["M3"].loos, "M2t" => sleep_loo["M2t"].loos,
	"M1t" => sleep_loo["M1t"].loos]; reference = "M3t")

# ╔═╡ dbc5039a-ea29-4f84-bf48-b85b66a99346
let
	s = [sleep_loo[k].fit.post for k in ("M3", "M3t")]
	DataFrame(model = ["M3", "M3t"], slope = [mean(p.b) for p in s], sd_intercepts = [mean(p[:, "sd_subj.1"]) for p in s],
		sd_slopes = [mean(p[:, "sd_subj.2"]) for p in s], sigma = [mean(p.sigma) for p in s],
		nu = [missing, mean(s[2][:, "nu.1"])])
end

# ╔═╡ 843a2fb1-aa58-44b8-9dc7-2b3d2f530464
md"
The effect of sleep restriction is clear under all models; the t model fits much better, and it estimates more variation between subjects than the normal model, whose ``\sigma`` is inflated by the outliers.
"

# ╔═╡ 5cf2ef4b-032e-462a-bd07-ea2cef55c09b
md" ### Roaches."

# ╔═╡ e6ac640a-58ad-45a4-b43d-6e5a1db17ad9
md"
The number of roaches caught in 262 apartments, with the square root of the pre-treatment count, a treatment indicator, an indicator for senior buildings, and the log of the trapping days as an offset. M1 Poisson, M2 negative binomial, M3 zero-inflated negative binomial (with the same predictors for the zero inflation), and M4 replacing the linear term in ``\sqrt{\text{roach1}}`` by a penalized cubic B-spline (linear term plus spline deviations with a hierarchical prior). Normal(0, 1) priors on the coefficients and inverse-gamma(0.4, 0.3) on the negative binomial shape.
"

# ╔═╡ 259bb193-b742-492a-9f4d-2aae1f5e56d0
begin
	roaches = CSV.read(bw_datadir("roaches", "roaches.csv"), DataFrame)
	roaches.sqrt_roach1 = sqrt.(roaches.roach1)
	(apartments = nrow(roaches), zeros = count(==(0), roaches.y), max = maximum(roaches.y))
end

# ╔═╡ 62ede65f-5902-49b2-a64f-b540a91da305
function bspline_basis(x, knots; degree = 3)
	lo, hi = extrema(x)
	t = vcat(fill(lo, degree + 1), knots, fill(hi, degree + 1))
	B = zeros(length(x), length(t) - degree - 1)
	for (r, xi) in enumerate(x)
		b = [(t[j] <= xi < t[j + 1]) || (xi == hi && t[j] < t[j + 1] == hi) ? 1.0 : 0.0 for j in 1:length(t) - 1]
		for d in 1:degree
			b = [(t[j + d] > t[j] ? (xi - t[j]) / (t[j + d] - t[j]) * b[j] : 0.0) +
				(t[j + d + 1] > t[j + 1] ? (t[j + d + 1] - xi) / (t[j + d + 1] - t[j + 1]) * b[j + 1] : 0.0)
				for j in 1:length(t) - d - 1]
		end
		B[r, :] = b
	end
	B
end;

# ╔═╡ 731b6a77-1bfc-41de-abf9-4ffc088c6c59
stan_roaches = "
functions {
  real roach_lpmf(int y, real eta, int family, real phi, real eta_zi) {
    if (family == 0) return poisson_log_lpmf(y | eta);
    if (family == 1) return neg_binomial_2_log_lpmf(y | eta, phi);
    if (y == 0) return log_sum_exp(log_inv_logit(eta_zi), log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(0 | eta, phi));
    return log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(y | eta, phi);
  }
}
data {
  int<lower=0> N, K, M;
  matrix[N, K] X;
  matrix[N, M] S;           // spline basis, M = 0 for no spline
  vector[N] log_exposure;
  array[N] int<lower=0> y;
  int<lower=0, upper=2> family;   // 0: Poisson, 1: negative binomial, 2: zero-inflated NB
  vector<lower=0, upper=1>[N] w;
}
parameters {
  real alpha;
  vector[K] beta;
  vector[M] z_s;
  array[M > 0] real<lower=0> tau_s;
  array[family >= 1] real<lower=0> phi;
  array[family == 2] real alpha_zi;
  vector[family == 2 ? K : 0] beta_zi;
}
transformed parameters {
  vector[N] eta = alpha + X * beta + log_exposure;
  if (M > 0) eta += S * (tau_s[1] * z_s);
}
model {
  real phi_ = 1;
  vector[N] eta_zi = rep_vector(0, N);
  if (family >= 1) phi_ = phi[1];
  if (family == 2) eta_zi = alpha_zi[1] + X * beta_zi;
  alpha ~ normal(0, 2.5);
  beta ~ normal(0, 1);
  z_s ~ std_normal();
  tau_s ~ normal(0, 1);
  phi ~ inv_gamma(0.4, 0.3);
  alpha_zi ~ normal(0, 1.5);
  beta_zi ~ normal(0, 1);
  for (i in 1:N) target += w[i] * roach_lpmf(y[i] | eta[i], family, phi_, eta_zi[i]);
}
generated quantities {
  vector[N] log_lik;
  {
    real phi_ = 1;
    vector[N] eta_zi = rep_vector(0, N);
    if (family >= 1) phi_ = phi[1];
    if (family == 2) eta_zi = alpha_zi[1] + X * beta_zi;
    for (i in 1:N) log_lik[i] = roach_lpmf(y[i] | eta[i], family, phi_, eta_zi[i]);
  }
}
";

# ╔═╡ ca5b4c77-718b-412d-8e73-f4aecf701db0
begin
	m_roach = StanModel("roaches", stan_roaches)
	X_roach = hcat(roaches.sqrt_roach1, roaches.treatment, roaches.senior)
	B = bspline_basis(roaches.sqrt_roach1, quantile(roaches.sqrt_roach1[roaches.sqrt_roach1 .> 0], [0.25, 0.5, 0.75]))
	S_roach = (B .- mean(B; dims = 1))[:, 1:end-1]
	roach_data(family, S) = (N = nrow(roaches), K = 3, M = size(S, 2), X = X_roach, S = S,
		log_exposure = log.(roaches.exposure2), y = roaches.y, family = family, w = ones(nrow(roaches)))
	roach_loo = Dict(map([("M1", 0, zeros(262, 0)), ("M2", 1, zeros(262, 0)), ("M3", 2, zeros(262, 0)), ("M4", 2, S_roach)]) do (k, fam, S)
		data = roach_data(fam, S)
		fit = fit_loo(m_roach, data; sampler = Sample(; delta = 0.9))
		r = reloo(m_roach, data, fit)
		k => (fit = fit, loos = r.loos, refits = r.refits)
	end)
	DataFrame([(model = k, high_pareto_k = count(>(0.7), roach_loo[k].fit.ks), exact_refits = roach_loo[k].refits)
		for k in ["M1", "M2", "M3", "M4"]])
end

# ╔═╡ 359839d0-f616-4cc0-a018-0c37ad3bcef8
md"
All observations with Pareto k above 0.7 (16 for the Poisson model) were refitted exactly, as in the book. Compared with M3; the book gets ``-23.0 \pm 6.9`` for M2 and ``-4633 \pm 685`` for M1:
"

# ╔═╡ 435b3720-01ea-44f7-8bc9-9c1681a960f2
let
	c = loo_compare(["M3" => roach_loo["M3"].loos, "M2" => roach_loo["M2"].loos, "M1" => roach_loo["M1"].loos]; reference = "M3")
	c.p_M3_better = 1 .- c.p_better
	c
end

# ╔═╡ 56e8febd-7c69-4847-acdf-820826985ddb
md"
And the spline model M4 against M3; the book gets ``-2.4 \pm 3.0`` for M3, probability 0.79 that M4 is better:
"

# ╔═╡ 2420ddb9-445a-43f2-addf-e4179ac03115
let
	c = loo_compare(["M4" => roach_loo["M4"].loos, "M3" => roach_loo["M3"].loos]; reference = "M4")
	c.p_M4_better = 1 .- c.p_better
	c
end

# ╔═╡ 781a2f07-e14c-4878-ab76-d5e67a5e2556
md"
Here the spline model is clearly better (about 7 ± 3), more than in the book. The spline differs: `brms` uses a thin-plate regression spline, this notebook a cubic B-spline with three interior knots, so the two M4s are not the same model. With small differences the normal approximation is not well calibrated in any case.
"

# ╔═╡ Cell order:
# ╠═912bd17d-2910-43d4-84b3-37936cb4a186
# ╠═9cac216e-9701-465e-bc2e-c1e816724e70
# ╠═59fc1021-bc0a-4e65-a0d9-59b8fdc2847d
# ╟─c753343d-66fe-4c88-b8d0-d5545e638524
# ╟─fad4f7fb-ca5f-4904-962a-26abca778506
# ╠═2b7b481c-7981-4b5d-8ef7-640da51d7129
# ╟─f069a199-d40d-4ac8-bc97-5ae8bc154738
# ╠═29ba7b43-5e99-4d36-8eb5-33efbce40e2d
# ╠═48b4ff11-b2dc-4d8a-8ef1-4a1ff26a44e6
# ╠═8b269913-2d02-400a-a388-77cc7dd9927a
# ╟─91625707-63be-46d0-8014-873bb62db105
# ╟─fe851117-de83-4b58-8923-55e2bca69f9c
# ╠═4163db9b-5c40-4f5d-9d50-0e5284ccf666
# ╠═2c1516c3-4975-4704-a193-c0c67bd0a9ce
# ╠═fa3c8bd1-af5a-4f34-8869-df434213d6b1
# ╟─96076b62-ca53-47c9-8c75-1564f4a8b8f4
# ╠═0558c70b-91d0-4df6-8bac-16ac3f6190b0
# ╟─3bb400a7-5b9a-4624-ad96-0126d550d061
# ╠═c426aabe-02a0-46cd-b005-10271061c6de
# ╟─9be6ab44-86d7-4cb3-a43c-44f20287b1c5
# ╠═1a87683d-11af-4dcb-b095-6d89101056d9
# ╟─23ef29b2-3845-4ee9-9b0c-4989583106ba
# ╟─c99fe21b-34c9-49a1-8ae4-e00875b0ca0e
# ╠═02c3a786-f725-4f80-a054-0a83575a5a29
# ╠═fc47c2e4-8d40-4e91-abd3-2f701146e6b1
# ╠═6583f9c0-3158-4730-9ba8-241c4e186007
# ╟─a0a31bc7-2890-4f6c-b16a-f27d0c639d1a
# ╠═e1e248ff-24a0-45e1-aba1-2100bc9be4d6
# ╟─6d1152b4-a9c2-4fbb-b012-479e52cc7ee7
# ╠═b2251efc-8a9b-4a3a-89d2-3fc2fd17f05e
# ╠═dbc5039a-ea29-4f84-bf48-b85b66a99346
# ╟─843a2fb1-aa58-44b8-9dc7-2b3d2f530464
# ╟─5cf2ef4b-032e-462a-bd07-ea2cef55c09b
# ╟─e6ac640a-58ad-45a4-b43d-6e5a1db17ad9
# ╠═259bb193-b742-492a-9f4d-2aae1f5e56d0
# ╠═62ede65f-5902-49b2-a64f-b540a91da305
# ╠═731b6a77-1bfc-41de-abf9-4ffc088c6c59
# ╠═ca5b4c77-718b-412d-8e73-f4aecf701db0
# ╟─359839d0-f616-4cc0-a018-0c37ad3bcef8
# ╠═435b3720-01ea-44f7-8bc9-9c1681a960f2
# ╟─56e8febd-7c69-4847-acdf-820826985ddb
# ╠═2420ddb9-445a-43f2-addf-e4179ac03115
# ╟─781a2f07-e14c-4878-ab76-d5e67a5e2556
