### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ fddebfb2-336f-42ff-91ea-15affeffcaa9
using Pkg

# ╔═╡ 41d5b1e4-b458-45f4-9aa7-9740bb5de165
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ a80ecf9c-9fa7-487c-b688-394e03d5d497
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 106da4ed-5c0b-4a28-9e79-24ef0e3a7f86
md" ## Chapter 21.1-21.2 - Posterior predictive checking, stochastic learning in dogs: a series of models."

# ╔═╡ 138c151c-8ff6-4433-8c72-51695e2de1d3
md" ##### Set page layout for notebook."

# ╔═╡ 9794d1a5-daec-4ef2-9c37-2d7b624161d6
notebook_layout()

# ╔═╡ 9be547c4-8fa7-4d27-982d-f6d327b4ec16
md"""
Sections 21.1 and 21.2 of the book (`dogs/dogs_stan.R` and `dogs/dogs.R`): 30 dogs, 25 trials each, shocked unless they jump in time. Bush and Mosteller (1955) modeled ``\Pr(\text{shock}) = a^{\#\text{ previous shocks}}\, b^{\#\text{ previous avoidances}}`` and checked the fit by simulating "stat-dogs". Here a series of models, from logistic regression to a hierarchical two-parameter logarithmic model, compared with posterior predictive simulations (Figure 21.4) and PSIS-LOO.
"""

# ╔═╡ edcd789f-bc7f-427e-b46c-8ec05ef99830
begin
	dog_lines = filter(!isempty ∘ strip, readlines(bw_datadir("dogs", "dogs.dat"))[3:end])
	# 30 dogs × 25 trials, 1 = shock, 0 = avoidance
	shock = reduce(vcat, [permutedims(Int.(split(l)[2:26] .== "S")) for l in dog_lines])
	J, T = size(shock)
	dogs_data = (J = J, T = T, y = shock, T_obs = T)
	(dogs = J, trials = T, shocks = sum(shock))
end

# ╔═╡ eb3496b8-2987-4cdc-b817-66793d68c59b
begin
	# y_rep draws as an array draws × dogs × trials
	function yrep_array(post, J, T)
		Y = Array{Int}(undef, nrow(post), J, T)
		for j in 1:J, t in 1:T
			Y[:, j, t] = post[:, "y_rep.$j.$t"]
		end
		Y
	end
	# draws × observations matrices, observations (dog, trial) for trials 2..T, dog fastest
	obs_names(name, J, T; shift = 0) = ["$name.$j.$(t - shift)" for t in 2:T for j in 1:J]
	loglik_matrix(post, J, T) = Matrix(post[:, obs_names("log_lik", J, T; shift = 1)])
	p_matrix(post, J, T) = Matrix(post[:, obs_names("p", J, T)])
	# a heat map of shocks (dark) and avoidances, dogs ordered by the trial of their last shock
	function plot_dogs!(ax, y)
		last_shock = [findlast(==(1), y[j, :]) for j in axes(y, 1)]
		yo = y[sortperm(last_shock), :]
		heatmap!(ax, 1:size(yo, 2), 1:size(yo, 1), permutedims(yo); colormap = [:lightyellow, :darkred])
		hidedecorations!(ax)
		ax
	end
end;

# ╔═╡ d3515364-c7ec-4107-b211-96db568138ca
md" #### The data, dogs ordered by the trial of their last shock (dark: shock)"

# ╔═╡ 082edb0f-3ae9-4d89-ba00-64e2c9ab4111
let f = Figure(; size = (500, 400))
	plot_dogs!(Axis(f[1, 1]; title = "Real dogs"), shock)
	f
end

# ╔═╡ 73029cf2-4249-4439-bc90-865a59d5b623
md"
Ordering the dogs by the time of their last shock (as in Figure 21.3) shows patterns, such as dogs that are shocked several times in a row and then suddenly figure it out.

### The models

The book fits the logistic regressions and the hierarchical logarithmic models with `brms`, and also gives Stan programs. Here all six are Stan programs with the `brms` priors. The first trial is always a shock, so the likelihood is over trials 2 to 25 (720 observations), as in `dogs.R`; `T_obs` allows fitting only the first trials (for leave-future-out cross validation in notebook 21.02). Each program saves the shock probabilities `p`, the pointwise `log_lik` and replicated data `y_rep`, simulated trial by trial for the logarithmic models.

**Model 0**, logistic regression: ``\Pr(\text{shock}) = \text{logit}^{-1}(\alpha + \beta t)``, with ``t_3(0, 2.5)`` on the intercept for centered time and ``\beta \sim \text{normal}(0, 1)``.
"

# ╔═╡ 38be4001-99dc-495e-8f70-df28e1998afe
stan_dogs_m0 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real Intercept;
  real beta;
}
transformed parameters {
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = inv_logit(Intercept + beta * (t - tbar));
}
model {
  Intercept ~ student_t(3, 0, 2.5);
  beta ~ normal(0, 1);
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real alpha = Intercept - beta * tbar;
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
";

# ╔═╡ c3af18be-1272-41e4-b3b9-f6606d1f33cc
md"
**Model 0h**, hierarchical logistic regression: ``(\alpha_j, \beta_j)`` bivariate normal, with ``t_3^+(0, 2.5)`` priors on the scales and LKJ(1) on the correlation.
"

# ╔═╡ 9a3d8ec5-6329-4032-b558-f276d003da08
stan_dogs_m0h = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real Intercept;
  real beta;
  vector<lower=0>[2] sd_dog;
  cholesky_factor_corr[2] L;
  matrix[2, J] z;
}
transformed parameters {
  matrix[J, 2] r = (diag_pre_multiply(sd_dog, L) * z)';
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = inv_logit(Intercept + r[j, 1] + (beta + r[j, 2]) * (t - tbar));
  real lprior = student_t_lpdf(Intercept | 3, 0, 2.5) + normal_lpdf(beta | 0, 1)
                + student_t_lpdf(sd_dog | 3, 0, 2.5) + lkj_corr_cholesky_lpdf(L | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real cor_dog = L[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
";

# ╔═╡ 5f7ff268-8009-4bbd-8be0-31eaadb929aa
md"
**Model 1**, one-parameter logarithmic model: ``\Pr(\text{shock}) = a^{t - 1}``, ``a \sim \text{uniform}(0, 1)``.
"

# ╔═╡ ebf5ccd5-3ac7-4f3e-9937-7d5713bf6c74
stan_dogs_m1 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real<lower=0, upper=1> a;
}
transformed parameters {
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a^(t - 1);
}
model {
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
";

# ╔═╡ 46d578c8-1dc9-4adf-8895-98492465af51
md"
**Model 2**, the two-parameter logarithmic model of Bush and Mosteller, ``\Pr(\text{shock}) = a^{x_{1jt}} b^{x_{2jt}}`` with ``x_1`` and ``x_2`` the numbers of previous shocks and avoidances, uniform priors.
"

# ╔═╡ cac93560-cf35-443f-be8d-4327dd8843cf
stan_dogs_m2 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real<lower=0, upper=1> a;
  real<lower=0, upper=1> b;
}
transformed parameters {
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a^prev_shock[j, t] * b^prev_avoid[j, t];
}
model {
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    real ps = 0;
    real pa = 0;
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      ps += y_rep[j, t - 1];
      pa += 1 - y_rep[j, t - 1];
      y_rep[j, t] = bernoulli_rng(a^ps * b^pa);
    }
  }
}
";

# ╔═╡ 6a039008-8941-42dd-b31a-e188ee2dc387
md"
**Model 3**, hierarchical one-parameter logarithmic model: ``\text{logit}(a_j) \sim \text{normal}(\mu, \sigma)``.
"

# ╔═╡ 31596c91-6321-49a6-a05c-1594a382291f
stan_dogs_m3 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real mu_logit_a;
  real<lower=0> sigma_logit_a;
  vector<offset=mu_logit_a, multiplier=sigma_logit_a>[J] logit_a;
}
transformed parameters {
  vector[J] a = inv_logit(logit_a);
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a[j]^(t - 1);
}
model {
  mu_logit_a ~ student_t(3, 0, 2.5);
  sigma_logit_a ~ student_t(3, 0, 2.5);
  logit_a ~ normal(mu_logit_a, sigma_logit_a);
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
";

# ╔═╡ 66c1556a-4c99-48ff-a753-89483cc3c501
md"
**Model 4**, hierarchical two-parameter logarithmic model: ``(\text{logit}(a_j), \text{logit}(b_j))`` bivariate normal with ``t_3(0, 2.5)`` priors on the means, ``t_3^+(0, 2.5)`` on the scales and LKJ(1), non-centered. The book's `dogs_5.stan` computes `z * diag_pre_multiply(sigma, L)`, which gives the rows the covariance ``L^T \text{diag}(\sigma^2) L`` instead of ``\text{diag}(\sigma) L L^T \text{diag}(\sigma)``; here the product is transposed, so that `sigma_logit_ab` and `rho_logit_ab` are the scales and the correlation.
"

# ╔═╡ cb545e87-ae81-49ad-881a-75c979792fb4
stan_dogs_m4 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  vector[2] mu_logit_ab;
  vector<lower=0>[2] sigma_logit_ab;
  cholesky_factor_corr[2] L_logit_ab;
  matrix[J, 2] z;
}
transformed parameters {
  matrix[J, 2] logit_ab = rep_vector(1, J) * mu_logit_ab' + z * diag_pre_multiply(sigma_logit_ab, L_logit_ab)';
  vector[J] a = inv_logit(logit_ab[, 1]);
  vector[J] b = inv_logit(logit_ab[, 2]);
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a[j]^prev_shock[j, t] * b[j]^prev_avoid[j, t];
  real lprior = student_t_lpdf(mu_logit_ab | 3, 0, 2.5) + student_t_lpdf(sigma_logit_ab | 3, 0, 2.5)
                + lkj_corr_cholesky_lpdf(L_logit_ab | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real rho_logit_ab = L_logit_ab[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    real ps = 0;
    real pa = 0;
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      ps += y_rep[j, t - 1];
      pa += 1 - y_rep[j, t - 1];
      y_rep[j, t] = bernoulli_rng(a[j]^ps * b[j]^pa);
    }
  }
}
";

# ╔═╡ ab108178-fcbe-47bf-86ff-30bf9cb8b948
begin
	post_m0 = posterior_df(stan(StanModel("dogs_m0", stan_dogs_m0), Sample(); data = dogs_data, seed = 1234))
	post_m0h = posterior_df(stan(StanModel("dogs_m0h", stan_dogs_m0h), Sample(); data = dogs_data, seed = 1234))
	post_m1 = posterior_df(stan(StanModel("dogs_m1", stan_dogs_m1), Sample(); data = dogs_data, seed = 1234))
	post_m2 = posterior_df(stan(StanModel("dogs_m2", stan_dogs_m2), Sample(); data = dogs_data, seed = 1234))
	post_m3 = posterior_df(stan(StanModel("dogs_m3", stan_dogs_m3), Sample(); data = dogs_data, seed = 1234))
	post_m4 = posterior_df(stan(StanModel("dogs_m4", stan_dogs_m4), Sample(); data = dogs_data, seed = 1234))
end;

# ╔═╡ 11a8ec0d-c2c3-47cc-826c-bfa366f3cc94
DataFrame([(parameter = v, mean = mean(p[:, v]), sd = std(p[:, v]), q025 = quantile(p[:, v], 0.025), q975 = quantile(p[:, v], 0.975))
	for (v, p) in [("alpha", post_m0), ("beta", post_m0), ("a", post_m1), ("a", post_m2), ("b", post_m2), ("mu_logit_a", post_m3),
		("sigma_logit_a", post_m3), ("mu_logit_ab.1", post_m4), ("mu_logit_ab.2", post_m4), ("sigma_logit_ab.1", post_m4),
		("sigma_logit_ab.2", post_m4), ("rho_logit_ab", post_m4)]])

# ╔═╡ e5434106-500c-428c-99f6-035780c5d3ea
md"
The book: ``\hat\alpha = 2.18 \pm 0.23``, ``\hat\beta = -0.28 \pm 0.02`` for model 0 (rows 1-2), and Bush and Mosteller's estimates ``(\hat a, \hat b) = (0.92, 0.79)`` for model 2: each shock reduces the probability of a future shock by 8%, each avoidance by 21%.

#### Figure 21.4: the real dogs (top) and five posterior predictive simulations from each model.
"

# ╔═╡ 084ade95-a6e8-46c7-83b1-2ba1d62043ad
let
	models = [("Model 0: logit", post_m0), ("Model 0h: hier. logit", post_m0h), ("Model 1: 1-par log", post_m1),
		("Model 2: 2-par log", post_m2), ("Model 3: hier. 1-par log", post_m3), ("Model 4: hier. 2-par log", post_m4)]
	f = Figure(; size = (1100, 1250))
	plot_dogs!(Axis(f[1, 2]; title = "Real dogs"), shock)
	for (r, (label, post)) in enumerate(models)
		Y = yrep_array(post, J, T)
		Label(f[r + 1, 1], label; tellheight = false, width = 130)
		for (c, s) in enumerate((1, 801, 1601, 2401, 3201))
			plot_dogs!(Axis(f[r + 1, c + 1]), Y[s, :, :])
		end
	end
	f
end

# ╔═╡ 96076fbb-107f-4879-9710-75bbae176c75
md"
### PSIS-LOO comparisons
"

# ╔═╡ 715d1b44-81e6-4b13-af8b-370f83cdffc6
begin
	loos = Dict(n => psisloo(loglik_matrix(p, J, T))[2] for (n, p) in
		["bfit_0" => post_m0, "bfit_0h" => post_m0h, "bfit_1" => post_m1, "bfit_2" => post_m2, "bfit_3" => post_m3, "bfit_4" => post_m4])
	max_k = Dict(n => maximum(psisloo(loglik_matrix(p, J, T))[3]) for (n, p) in ["bfit_0h" => post_m0h, "bfit_4" => post_m4])
	(max_k = max_k, all = loo_compare([n => loos[n] for n in ["bfit_0h", "bfit_4", "bfit_2", "bfit_3", "bfit_0", "bfit_1"]]))
end

# ╔═╡ 4d99760f-a082-4447-bf84-922d29ff86f8
vcat([loo_compare(["bfit_0h" => loos["bfit_0h"], m => loos[m]]) for m in ("bfit_0", "bfit_2", "bfit_4")]...)

# ╔═╡ 805bf6d6-5b82-44ad-ae64-18944e256b4f
md"
The book: bfit_0 ``-12.2`` (se 5.7), bfit_2 ``-4.4`` (4.3) and bfit_4 ``-3.5`` (3.1), each relative to the hierarchical logistic regression bfit_0h.

Allowing the logistic regression to vary by dog clearly helps: some dogs learn faster than others. The two-parameter logarithmic model predicts about as well as the hierarchical logistic regression, and making it hierarchical does not improve it: the counts of previous shocks and avoidances already carry information on each dog's behavior. The one-parameter models are worse.
"

# ╔═╡ Cell order:
# ╠═fddebfb2-336f-42ff-91ea-15affeffcaa9
# ╠═41d5b1e4-b458-45f4-9aa7-9740bb5de165
# ╠═a80ecf9c-9fa7-487c-b688-394e03d5d497
# ╟─106da4ed-5c0b-4a28-9e79-24ef0e3a7f86
# ╟─138c151c-8ff6-4433-8c72-51695e2de1d3
# ╠═9794d1a5-daec-4ef2-9c37-2d7b624161d6
# ╟─9be547c4-8fa7-4d27-982d-f6d327b4ec16
# ╠═edcd789f-bc7f-427e-b46c-8ec05ef99830
# ╠═eb3496b8-2987-4cdc-b817-66793d68c59b
# ╟─d3515364-c7ec-4107-b211-96db568138ca
# ╠═082edb0f-3ae9-4d89-ba00-64e2c9ab4111
# ╟─73029cf2-4249-4439-bc90-865a59d5b623
# ╠═38be4001-99dc-495e-8f70-df28e1998afe
# ╟─c3af18be-1272-41e4-b3b9-f6606d1f33cc
# ╠═9a3d8ec5-6329-4032-b558-f276d003da08
# ╟─5f7ff268-8009-4bbd-8be0-31eaadb929aa
# ╠═ebf5ccd5-3ac7-4f3e-9937-7d5713bf6c74
# ╟─46d578c8-1dc9-4adf-8895-98492465af51
# ╠═cac93560-cf35-443f-be8d-4327dd8843cf
# ╟─6a039008-8941-42dd-b31a-e188ee2dc387
# ╠═31596c91-6321-49a6-a05c-1594a382291f
# ╟─66c1556a-4c99-48ff-a753-89483cc3c501
# ╠═cb545e87-ae81-49ad-881a-75c979792fb4
# ╠═ab108178-fcbe-47bf-86ff-30bf9cb8b948
# ╠═11a8ec0d-c2c3-47cc-826c-bfa366f3cc94
# ╟─e5434106-500c-428c-99f6-035780c5d3ea
# ╠═084ade95-a6e8-46c7-83b1-2ba1d62043ad
# ╟─96076fbb-107f-4879-9710-75bbae176c75
# ╠═715d1b44-81e6-4b13-af8b-370f83cdffc6
# ╠═4d99760f-a082-4447-bf84-922d29ff86f8
# ╟─805bf6d6-5b82-44ad-ae64-18944e256b4f
