### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ ddcd92e2-afbb-4689-a771-51480fb3f3d8
using Pkg

# ╔═╡ 77b024be-ed3d-43d7-aa03-a1dcdde507c3
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 404db37b-975d-4888-ade8-34a84967df0a
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 2bc71db2-90ab-4a25-b494-479d9a4d8b28
md" ## Chapter 31.3 - Simulation-based calibration checking in model development workflow: the logistic regression submodel."

# ╔═╡ f9987145-1c7f-4591-b579-43b0dbddbfe1
md" ##### Set page layout for notebook."

# ╔═╡ 62cca9e7-e24d-4b7c-afba-925f152da4f0
notebook_layout()

# ╔═╡ 06121f1d-d1aa-4ecf-8d45-9a16a1aed429
md"""
The logistic regression submodel: SBC with only 10 simulated datasets, plots of simulated values against posterior estimates, and the log likelihood as a derived quantity find two bugs.
"""

# ╔═╡ 29ec72cf-b3d6-44f2-a790-28715542be95
md" ### 31.3 Developing the logistic regression submodel."

# ╔═╡ f86fc7bd-5298-4e21-8727-d8afdd68d64c
md"
The first attempt, with the intercept `alpha` separate from the coefficients `beta`. The book computes the log likelihood with the correct linear predictor as a derived quantity in R; here it is added to the Stan programs as a generated quantity.
"

# ╔═╡ 60a1de5b-bc0d-4f9c-854b-766635437799
stan_logistic_first = "
data {
  int<lower=0> N_obs;
  array[N_obs] int<lower=0, upper=1> y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  real alpha;
  vector[N_predictors] beta;
}
model {
  target += bernoulli_logit_lpmf(y | X * beta);
  target += normal_lpdf(alpha | 0, 2);
  target += normal_lpdf(beta | 0, 1);
}
generated quantities {
  // derived quantity for SBC (as the book's `derived_quantities`), with the correct linear predictor
  real log_lik = bernoulli_logit_lpmf(y | alpha + X * beta);
}
";

# ╔═╡ 99d95165-2cba-41a2-b098-87f7df9b3cae
# the simulator: an explicit loop over predictors, unlike the matrix product in Stan
function generate_logistic_first(rng; N_obs = 50, N_predictors = 2)
	alpha = 2 * randn(rng); beta = randn(rng, N_predictors)
	X = randn(rng, N_obs, N_predictors)
	linpred = fill(alpha, N_obs)
	for p in 1:N_predictors
		linpred .+= X[:, p] .* beta[p]
	end
	y = [rand(rng) < logistic(l) ? 1 : 0 for l in linpred]
	log_lik = sum(y .* log.(logistic.(linpred)) .+ (1 .- y) .* log.(1 .- logistic.(linpred)))
	((; alpha, var"beta.1" = beta[1], var"beta.2" = beta[2], log_lik), (; N_obs, y, N_predictors, X))
end;

# ╔═╡ a17426e7-08e5-4206-99b8-f2a79550f044
# simulated (true) values vs posterior means with approximate 90% intervals (mean ± 1.645 sd)
function sim_estimated(sbc; ncols = 3)
	vars = unique(sbc.variable)
	f = Figure(; size = (330 * min(ncols, length(vars)), 300 * cld(length(vars), ncols)))
	for (i, v) in enumerate(vars)
		d = sbc[sbc.variable .== v, :]
		ax = Axis(f[cld(i, ncols), mod1(i, ncols)]; title = v, xlabel = "Simulated value", ylabel = "Mean, 90% interval")
		rangebars!(ax, d.truth, d.mean .- 1.645 .* d.sd, d.mean .+ 1.645 .* d.sd; color = (:steelblue, 0.4))
		scatter!(ax, d.truth, d.mean; color = :black, markersize = 5)
		ablines!(ax, 0, 1; color = :red, linestyle = :dash)
	end
	f
end;

# ╔═╡ 1abbbe30-6f19-485a-9131-f8ad9386ee7f
begin
	M = 100
	sbc_logistic_first = sbc_run(StanModel("logistic_first", stan_logistic_first), generate_logistic_first, 10;
		vars = ["alpha", "beta.1", "beta.2", "log_lik"], M, ntasks = 5, seed = 3)
	sbc_plot(sbc_logistic_first[sbc_logistic_first.variable .!= "log_lik", :]; M, title = "10 simulations")
end

# ╔═╡ b8a49faf-5270-4020-9bb1-b94117fe566d
md"
Figure 31.5: ECDF difference plots for the first version with 10 simulations: already suspicious for the beta coefficients (whether this is visible depends on the simulated datasets).
"

# ╔═╡ deec2767-83db-4e87-a712-eac15c775162
sim_estimated(sbc_logistic_first[sbc_logistic_first.variable .!= "log_lik", :])

# ╔═╡ dbe2c703-bd40-4148-943f-d38ea1dba0cc
md"
Figure 31.6: the posterior inferences for alpha do not depend on the simulated value: alpha never enters the likelihood (`X * beta` should be `alpha + X * beta`). SBC alone never flags alpha, as sampling from its prior satisfies the SBC identity.
"

# ╔═╡ 120d1e2a-1910-441d-b03d-a2b338b63eca
sbc_plot(sbc_logistic_first[sbc_logistic_first.variable .== "log_lik", :]; M, ncols = 1, title = "log_lik, 10 simulations")

# ╔═╡ 662781f3-1c01-4b6e-918f-490c058e0c7e
md"
Figure 31.7: the log likelihood, a function of all parameters and the data, signals a clear failure with the same 10 simulations.

Second version: the intercept as the first column of ``X``, with its own prior.
"

# ╔═╡ e0111577-de70-4c3a-ad76-21bf11d6b2fd
stan_logistic_merged_intercept = "
data {
  int<lower=0> N_obs;
  array[N_obs] int<lower=0, upper=1> y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  vector[N_predictors] beta;
}
model {
  target += bernoulli_logit_lpmf(y | X * beta);
  target += normal_lpdf(beta[1] | 0, 2);
  target += normal_lpdf(beta | 0, 1);
}
generated quantities {
  // derived quantity for SBC (as the book's `derived_quantities`), with the correct linear predictor
  real log_lik = bernoulli_logit_lpmf(y | X * beta);
}
";

# ╔═╡ 5718156e-2a0d-41c9-8d49-2ff46ac066ae
function generate_logistic_merged(rng; N_obs = 50, N_predictors = 3)
	beta = [2 * randn(rng); randn(rng, N_predictors - 1)]
	X = randn(rng, N_obs, N_predictors); X[:, 1] .= 1     # intercept
	linpred = zeros(N_obs)
	for p in 1:N_predictors
		linpred .+= X[:, p] .* beta[p]
	end
	y = [rand(rng) < logistic(l) ? 1 : 0 for l in linpred]
	log_lik = sum(y .* log.(logistic.(linpred)) .+ (1 .- y) .* log.(1 .- logistic.(linpred)))
	((; var"beta.1" = beta[1], var"beta.2" = beta[2], var"beta.3" = beta[3], log_lik), (; N_obs, y, N_predictors, X))
end;

# ╔═╡ f8303117-234c-42c8-b15e-241bf6127304
begin
	sbc_merged = sbc_run(StanModel("logistic_merged_intercept", stan_logistic_merged_intercept), generate_logistic_merged, 10;
		vars = ["beta.1", "beta.2", "beta.3", "log_lik"], M, ntasks = 5, seed = 125488, num_chains = 2)
	sbc_merged_100 = sbc_run(StanModel("logistic_merged_intercept", stan_logistic_merged_intercept), generate_logistic_merged, 100;
		vars = ["beta.1", "beta.2", "beta.3", "log_lik"], M, ntasks = 5, seed = 7, num_chains = 2)
	(sbc_plot(sbc_merged; M, ncols = 4, title = "merged intercept, 10 simulations"),
	 sbc_plot(sbc_merged_100; M, ncols = 4, title = "merged intercept, 100 simulations"))
end

# ╔═╡ ab1dd976-6399-4bf7-90c7-d11b369f6e61
let g(d) = [round(sbc_gamma(d.rank[d.variable .== v], M); digits = 4) for v in ["beta.1", "beta.2", "beta.3", "log_lik"]]
	DataFrame(variable = ["beta.1", "beta.2", "beta.3", "log_lik"], gamma_10 = g(sbc_merged), gamma_100 = g(sbc_merged_100),
		threshold_10 = round(sbc_gamma_threshold(10, M); digits = 4), threshold_100 = round(sbc_gamma_threshold(100, M); digits = 4))
end

# ╔═╡ 1012c144-5454-444e-9aee-3fff59047c2c
md"
Figure 31.8: SBC for the second version (2 chains, as in the book's code). In the book 10 simulations already signal a potential problem with beta[1]; with these 10 simulated datasets the ECDF stays within the band (the gamma statistic is above its 95% threshold), and 100 simulations show the problem clearly: the program has two prior statements for it, normal(0, 2) and normal(0, 1). The log likelihood does not signal this earlier than beta[1].

The fixed version uses `normal_lpdf(beta[2:N_predictors] | 0, 1)`:
"

# ╔═╡ eca2334e-afab-4baa-8865-b80a972d889b
stan_logistic_fixed_prior = "
data {
  int<lower=0> N_obs;
  array[N_obs] int<lower=0, upper=1> y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  vector[N_predictors] beta;
}
model {
  target += bernoulli_logit_lpmf(y | X * beta);
  target += normal_lpdf(beta[1] | 0, 2);
  target += normal_lpdf(beta[2:N_predictors] | 0, 1);
}
generated quantities {
  // derived quantity for SBC (as the book's `derived_quantities`), with the correct linear predictor
  real log_lik = bernoulli_logit_lpmf(y | X * beta);
}
";

# ╔═╡ e03af34a-9531-467c-a36b-d8eca5ee05cf
begin
	m_fixed_prior = StanModel("logistic_fixed_prior", stan_logistic_fixed_prior)
	sbc_fixed_10 = sbc_run(m_fixed_prior, generate_logistic_merged, 10;
		vars = ["beta.1", "beta.2", "beta.3", "log_lik"], M, ntasks = 5, seed = 125488, num_chains = 2)
	sbc_fixed_200 = sbc_run(m_fixed_prior, generate_logistic_merged, 200;
		vars = ["beta.1", "beta.2", "beta.3", "log_lik"], M, ntasks = 5, seed = 32464655, num_chains = 2)
	(sbc_plot(sbc_fixed_10; M, ncols = 4, title = "fixed prior, 10 simulations"),
	 sbc_plot(sbc_fixed_200; M, ncols = 4, title = "fixed prior, 200 simulations"))
end

# ╔═╡ 7201d8af-9e4e-4f65-9a6b-aebe276f1a5d
sim_estimated(sbc_fixed_200[sbc_fixed_200.variable .!= "log_lik", :])

# ╔═╡ eaf8851a-0ccb-4d88-a8d7-eebc49ddf9e8
md"
The fixed model passes the checks with 10 and with 200 simulations (the book shows these in its code, not in the text).
"

# ╔═╡ Cell order:
# ╠═ddcd92e2-afbb-4689-a771-51480fb3f3d8
# ╠═77b024be-ed3d-43d7-aa03-a1dcdde507c3
# ╠═404db37b-975d-4888-ade8-34a84967df0a
# ╟─2bc71db2-90ab-4a25-b494-479d9a4d8b28
# ╟─f9987145-1c7f-4591-b579-43b0dbddbfe1
# ╠═62cca9e7-e24d-4b7c-afba-925f152da4f0
# ╟─06121f1d-d1aa-4ecf-8d45-9a16a1aed429
# ╟─29ec72cf-b3d6-44f2-a790-28715542be95
# ╟─f86fc7bd-5298-4e21-8727-d8afdd68d64c
# ╠═60a1de5b-bc0d-4f9c-854b-766635437799
# ╠═99d95165-2cba-41a2-b098-87f7df9b3cae
# ╠═a17426e7-08e5-4206-99b8-f2a79550f044
# ╠═1abbbe30-6f19-485a-9131-f8ad9386ee7f
# ╟─b8a49faf-5270-4020-9bb1-b94117fe566d
# ╠═deec2767-83db-4e87-a712-eac15c775162
# ╟─dbe2c703-bd40-4148-943f-d38ea1dba0cc
# ╠═120d1e2a-1910-441d-b03d-a2b338b63eca
# ╟─662781f3-1c01-4b6e-918f-490c058e0c7e
# ╠═e0111577-de70-4c3a-ad76-21bf11d6b2fd
# ╠═5718156e-2a0d-41c9-8d49-2ff46ac066ae
# ╠═f8303117-234c-42c8-b15e-241bf6127304
# ╠═ab1dd976-6399-4bf7-90c7-d11b369f6e61
# ╟─1012c144-5454-444e-9aee-3fff59047c2c
# ╠═eca2334e-afab-4baa-8865-b80a972d889b
# ╠═e03af34a-9531-467c-a36b-d8eca5ee05cf
# ╠═7201d8af-9e4e-4f65-9a6b-aebe276f1a5d
# ╟─eaf8851a-0ccb-4d88-a8d7-eebc49ddf9e8
