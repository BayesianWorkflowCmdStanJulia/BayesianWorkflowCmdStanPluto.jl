### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 689cb40a-4c2f-4a22-a51d-091b0e57026f
using Pkg

# ╔═╡ b4b1e056-4329-495b-8401-dd81e3bf3396
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 0a662de5-f6b0-4037-a4ce-ca090e81dcc8
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ e7f02563-4801-4719-8d19-5c3a924220e0
md" ## Chapter 19.5 - Building up to a hierarchical model, coronavirus testing: extensions of the model, MRP."

# ╔═╡ 47cb662d-022a-4fbc-ab3a-879b2d8b13c3
md" ##### Set page layout for notebook."

# ╔═╡ cb091651-6db8-4ef0-91df-111bef75f4b2
notebook_layout()

# ╔═╡ f840f77d-a4c0-4eed-aa26-677cbcb54608
md"""
Section 19.5 of the book: multilevel regression and poststratification (MRP) to adjust for differences between the sample and the population of Santa Clara County, with prevalence varying by sex, ethnicity, age and zip code. The individual data are not available, so, as in the book, the model is fitted to simulated data to check that it runs.
"""

# ╔═╡ da1d7b39-f86e-40d1-ba49-fd18067d6e4d
# shortest posterior interval (Liu, Gelman and Zheng 2015), optionally including bounds of the parameter space
function spin(x; lower = nothing, upper = nothing, conf = 0.95)
	x = sort(vec(x))
	lower === nothing || (x = [lower; x])
	upper === nothing || (x = [x; upper])
	n = length(x)
	gap = round(Int, conf * n)
	width = x[(gap + 1):n] .- x[1:(n - gap)]
	i = argmin(width)
	(x[i], x[i + gap])
end;

# ╔═╡ 97886b35-37ff-4640-be2c-67db2b9d9841
md"
``\pi_i = \text{logit}^{-1}(\beta_1 + \beta_2\, \text{male}_i + \beta_3\, x^{\text{zip}}_{\text{zip}[i]} + \alpha^{\text{eth}}_{\text{eth}[i]} + \alpha^{\text{age}}_{\text{age}[i]} + \alpha^{\text{zip}}_{\text{zip}[i]})``, with ``\text{normal}^+(0, 0.5)`` priors on the scales of the varying intercepts, a unit logistic prior on the centered intercept, ``\beta_2 \sim \text{normal}(0, 0.5)`` and ``\beta_3 \sim \text{normal}(0, 0.5 / s_{\text{zip}})``, and the hierarchical specificity and sensitivity model with ``\tau = 0.3``. The population prevalence is ``p_{\text{avg}} = \sum_j N_j \pi_j / \sum_j N_j`` over the ``2 \times 4 \times 4 \times 58`` poststratification cells.
"

# ╔═╡ 2d3332ab-70c4-44a4-9edf-b6be7a10f37a
stan_santa_clara_mrp = "
data {
  int<lower = 0> N;  // number of tests in the sample (3330 for Santa Clara)
  array[N] int<lower = 0, upper = 1> y;  // 1 if positive, 0 if negative
  vector<lower = 0, upper = 1>[N] male;  // 0 if female, 1 if male
  array[N] int<lower = 1, upper = 4> eth;  // 1=white, 2=asian, 3=hispanic, 4=other
  array[N] int<lower = 1, upper = 4> age;  // 1=0-4, 2=5-18, 3=19-64, 4=65+
  int<lower = 0> N_zip;  // number of zip codes (58 in this case)
  array[N] int<lower = 1, upper = N_zip> zip;  // zip codes 1 through 58
  vector[N_zip] x_zip;  // predictors at the zip code level
  int<lower = 0> J_spec;
  array[J_spec] int<lower = 0> y_spec;
  array[J_spec] int<lower = 0> n_spec;
  int<lower = 0> J_sens;
  array[J_sens] int<lower = 0> y_sens;
  array[J_sens] int<lower = 0> n_sens;
  int<lower = 0> J;  // number of population cells, J = 2*4*4*58
  vector<lower = 0>[J] N_pop;  // population sizes for poststratification
  real<lower = 0> coef_prior_scale;
  real<lower = 0> logit_spec_prior_scale;
  real<lower = 0> logit_sens_prior_scale;
}
parameters {
  real mu_logit_spec;
  real mu_logit_sens;
  real<lower = 0> sigma_logit_spec;
  real<lower = 0> sigma_logit_sens;
  vector<offset = mu_logit_spec, multiplier = sigma_logit_spec>[J_spec] logit_spec;
  vector<offset = mu_logit_sens, multiplier = sigma_logit_sens>[J_sens] logit_sens;
  vector[3] b;  // intercept, coef for male, and coef for x_zip
  real<lower = 0> sigma_eth;
  real<lower = 0> sigma_age;
  real<lower = 0> sigma_zip;
  vector<multiplier = sigma_eth>[4] a_eth;  // varying intercepts for ethnicity
  vector<multiplier = sigma_age>[4] a_age;  // varying intercepts for age category
  vector<multiplier = sigma_zip>[N_zip] a_zip;  // varying intercepts for zip code
}
transformed parameters {
  vector[J_spec] spec = inv_logit(logit_spec);
  vector[J_sens] sens = inv_logit(logit_sens);
}
model {
  vector[N] p = inv_logit(b[1]
                          + b[2] * male
                          + b[3] * x_zip[zip]
                          + a_eth[eth]
                          + a_age[age]
                          + a_zip[zip]);
  vector[N] p_sample = p * sens[1] + (1 - p) * (1 - spec[1]);
  y ~ bernoulli(p_sample);
  y_spec ~ binomial(n_spec, spec);
  y_sens ~ binomial(n_sens, sens);
  logit_spec ~ normal(mu_logit_spec, sigma_logit_spec);
  logit_sens ~ normal(mu_logit_sens, sigma_logit_sens);
  sigma_logit_spec ~ normal(0, logit_spec_prior_scale);
  sigma_logit_sens ~ normal(0, logit_sens_prior_scale);
  mu_logit_spec ~ normal(4, 2);  // weak prior on mean of distribution of spec
  mu_logit_sens ~ normal(4, 2);  // weak prior on mean of distribution of sens
  a_eth ~ normal(0, sigma_eth);
  a_age ~ normal(0, sigma_age);
  a_zip ~ normal(0, sigma_zip);
  // prior on centered intercept
  b[1] + b[2] * mean(male) + b[3] * mean(x_zip[zip]) ~ logistic(0, 1);
  b[2] ~ normal(0, coef_prior_scale);
  b[3] ~ normal(0, coef_prior_scale / sd(x_zip[zip]));  // prior on scaled coef
  sigma_eth ~ normal(0, coef_prior_scale);
  sigma_age ~ normal(0, coef_prior_scale);
  sigma_zip ~ normal(0, coef_prior_scale);
}
generated quantities {
  real p_avg;
  vector[J] p_pop;  // population prevalence in the J poststratification cells
  int count;
  count = 1;
  for (i_zip in 1:N_zip) {
    for (i_age in 1:4) {
      for (i_eth in 1:4) {
        for (i_male in 0:1) {
          p_pop[count] = inv_logit(b[1]
                                   + b[2] * i_male
                                   + b[3] * x_zip[i_zip]
                                   + a_eth[i_eth]
                                   + a_age[i_age]
                                   + a_zip[i_zip]);
          count += 1;
        }
      }
    }
  }
  p_avg = sum(N_pop .* p_pop) / sum(N_pop);
}
";

# ╔═╡ e696cf42-3a51-457d-918b-42c70960d1e5
md"
Fake data: the 50 positive tests assigned at random to the 3330 people; sex, ethnicity and age assigned at random with the counts of the study; 58 equally likely zip codes; a zip code predictor with mean 50 and sd 20; and 1000 people in each poststratification cell.
"

# ╔═╡ 9d37f111-7ccc-435f-9b1d-f209e91965a9
begin
	rng = Xoshiro(1234)
	N = 3330
	N_zip = 58
	J = 2 * 4 * 4 * N_zip
	mrp_data = (N = N, y = shuffle(rng, [fill(0, N - 50); fill(1, 50)]),
		male = Float64.(shuffle(rng, [fill(0, 2101); fill(1, 1229)])),
		eth = shuffle(rng, vcat(fill.(1:4, [2118, 623, 266, 306 + 17])...)),
		age = shuffle(rng, vcat(fill.(1:4, [71, 550, 2542, 167])...)),
		N_zip = N_zip, zip = rand(rng, 1:N_zip, N), x_zip = 50 .+ 20 .* randn(rng, N_zip),
		J_spec = 14, y_spec = [0, 368, 30, 70, 1102, 300, 311, 500, 198, 99, 29, 146, 105, 50],
		n_spec = [0, 371, 30, 70, 1102, 300, 311, 500, 200, 99, 31, 150, 108, 52],
		J_sens = 4, y_sens = [0, 78, 27, 25], n_sens = [0, 85, 37, 35],
		logit_spec_prior_scale = 0.3, logit_sens_prior_scale = 0.3, coef_prior_scale = 0.5,
		J = J, N_pop = fill(1000.0, J))
	res_4 = stan(StanModel("santa_clara_mrp", stan_santa_clara_mrp), Sample(); data = mrp_data, seed = 1234)
	fit_4 = posterior_df(res_4)
	(divergent = sum(sampler_diagnostics(res_4).divergent), max_rhat = maximum(skipmissing(fit_summary(res_4).R_hat)))
end

# ╔═╡ fd265904-4911-4537-8cfc-97b23975d4e3
DataFrame([(parameter = v, mean = mean(fit_4[:, v]), sd = std(fit_4[:, v]), q05 = quantile(fit_4[:, v], 0.05), q95 = quantile(fit_4[:, v], 0.95))
	for v in ["p_avg", "b.1", "b.2", "b.3", "sigma_eth", "sigma_age", "sigma_zip", "mu_logit_spec", "sigma_logit_spec",
		"mu_logit_sens", "sigma_logit_sens", "p_pop.1", "p_pop.2", "p_pop.3"]])

# ╔═╡ 66f97c71-b91d-4f10-8a9f-dfce6558a0b0
(spin_p_avg = spin(fit_4.p_avg; lower = 0, upper = 1),)

# ╔═╡ 26681189-5a4c-4fe8-a8c2-37392c4f4ec0
md"
The model runs and gives sensible results for the fake data: as the positive tests were assigned at random, the variation between groups is small, and the poststratified prevalence is close to the estimate of the hierarchical model of notebook 19.02. With real data, the zip code predictor (for example percent Latino or average income) matters, as otherwise the many zip code intercepts are mostly pooled to zero.
"

# ╔═╡ Cell order:
# ╠═689cb40a-4c2f-4a22-a51d-091b0e57026f
# ╠═b4b1e056-4329-495b-8401-dd81e3bf3396
# ╠═0a662de5-f6b0-4037-a4ce-ca090e81dcc8
# ╟─e7f02563-4801-4719-8d19-5c3a924220e0
# ╟─47cb662d-022a-4fbc-ab3a-879b2d8b13c3
# ╠═cb091651-6db8-4ef0-91df-111bef75f4b2
# ╟─f840f77d-a4c0-4eed-aa26-677cbcb54608
# ╠═da1d7b39-f86e-40d1-ba49-fd18067d6e4d
# ╟─97886b35-37ff-4640-be2c-67db2b9d9841
# ╠═2d3332ab-70c4-44a4-9edf-b6be7a10f37a
# ╟─e696cf42-3a51-457d-918b-42c70960d1e5
# ╠═9d37f111-7ccc-435f-9b1d-f209e91965a9
# ╠═fd265904-4911-4537-8cfc-97b23975d4e3
# ╠═66f97c71-b91d-4f10-8a9f-dfce6558a0b0
# ╟─26681189-5a4c-4fe8-a8c2-37392c4f4ec0
