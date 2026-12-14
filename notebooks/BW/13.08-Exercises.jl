### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 3f020f83-d9dc-4f0a-b971-ee05d9d942f2
using Pkg

# ╔═╡ ef320bce-a427-4403-94a7-7dc8602b4eb0
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ e9ac6ad4-9b62-4201-b9ee-ed7e6a63f178
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 6f521808-a562-48c3-a9f5-c3a6f3dbc7bc
md" ## Chapter 13.7 - Approximate algorithms: exercises 13.1, 13.2 and 13.4."

# ╔═╡ 54e93b60-1710-4478-b648-692802fc9306
md" ##### Set page layout for notebook."

# ╔═╡ 748c6ee2-d5d6-4038-bd89-1f615bd6ee7d
notebook_layout()

# ╔═╡ 3c2a8203-7916-465b-97d8-d77d53e48bf2
md"""
Exercises of Section 13.7: integrating out the local parameters of a hierarchical model exactly and with the Laplace approximation (13.1), a varying-intercept model for the CD4 data (13.2), and a Laplace approximation improved by Pareto-smoothed importance sampling (13.4). Exercise 13.3 and the variational inference exercises 13.5 to 13.7 are in the next notebook.
"""

# ╔═╡ b3ef2c38-5050-4c71-92ee-866720f0e3cf
md" ### Exercise 13.1: one observation per group."

# ╔═╡ 6703ea86-9fc4-4955-8264-8e05937b59cb
md"
(a) Non-centered: ``\eta_i \sim \text{normal}(0, 1)``, ``\theta_i = \tau \eta_i``. It removes the funnel between ``\tau`` and ``\theta`` when the data are weak relative to the prior (one observation per group, large ``\sigma``), but creates a similar problem when the likelihood is informative for each ``\theta_i``. Fit both (or compare divergences, ESS and E-BFMI with a short run) and check the ratio of the data sd to ``\tau``.

(b) (i) Within observed groups: for each draw ``s``, ``y^{\text{rep}}_i \sim p(y|\theta^s_i)``. (ii) For new groups: draw ``\tilde\theta^s \sim \text{normal}(0, \tau^s)`` and then ``\tilde{y}^s \sim p(y|\tilde\theta^s)``.

(c) With ``y_i|\theta_i \sim \text{normal}(\theta_i, \sigma)``: ``y_i | \tau \sim \text{normal}(0, \sqrt{\sigma^2 + \tau^2})`` independently, and ``\theta_i | \tau, y \sim \text{normal}\left(\frac{\tau^2}{\tau^2 + \sigma^2} y_i, \sqrt{\frac{\tau^2\sigma^2}{\tau^2 + \sigma^2}}\right)``.

(d) Compute ``p(\tau|y) \propto p(\tau) \prod_i p(y_i|\tau)`` on a grid (or sample this one-dimensional density), draw ``\tau^s``, then ``\theta^s`` from the conditional normal. The draws are independent and exact (up to the grid), with no convergence or funnel problems and no tuning. A check with simulated data, ``n = 50``, ``\sigma = 1``, ``\tau = 0.5``, prior ``\tau \sim \text{normal}^+(0, 1)``:
"

# ╔═╡ 1e3e9b45-10d1-4b73-9099-71ba061f0ee7
begin
	rng1 = Xoshiro(131)
	n1, σ1, τ1 = 50, 1.0, 0.5
	θ1_true = τ1 .* randn(rng1, n1)
	y1 = θ1_true .+ σ1 .* randn(rng1, n1)
	τg = range(1e-4, 3; length = 3000)
	lpτ = [logpdf(truncated(Normal(0, 1); lower = 0), τ) + sum(logpdf.(Normal(0, sqrt(σ1^2 + τ^2)), y1)) for τ in τg]
	pτ = exp.(lpτ .- maximum(lpτ)); pτ ./= sum(pτ)
	τ_draws = τg[rand(rng1, Distributions.Categorical(pτ), 4000)]
	θ1_draws = [rand(rng1, Normal(τ^2 / (τ^2 + σ1^2) * y1[1], sqrt(τ^2 * σ1^2 / (τ^2 + σ1^2)))) for τ in τ_draws]
end;

# ╔═╡ 5097f7f9-df98-4e9d-8ff9-7f9bbdf77b18
stan_onegroup_nc = "
data {
  int<lower=0> n;
  vector[n] y;
  real<lower=0> sigma;
}
parameters {
  real<lower=0> tau;
  vector[n] eta;
}
transformed parameters {
  vector[n] theta = tau * eta;
}
model {
  tau ~ normal(0, 1);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 5ffcad76-5efa-4f95-912d-df91b17d1d69
stan_onegroup_c = "
data {
  int<lower=0> n;
  vector[n] y;
  real<lower=0> sigma;
}
parameters {
  real<lower=0> tau;
  vector[n] theta;
}
model {
  tau ~ normal(0, 1);
  theta ~ normal(0, tau);
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 2b8f7b47-20a7-4b1b-97a3-1972204c197d
begin
	d1 = (n = n1, y = y1, sigma = σ1)
	fit1_nc = stan(StanModel("onegroup_nc", stan_onegroup_nc), Sample(); data = d1, seed = 11)
	fit1_c = stan(StanModel("onegroup_c", stan_onegroup_c), Sample(); data = d1, seed = 11)
	DataFrame(method = ["grid + conditional normal (exact)", "HMC non-centered", "HMC centered"],
		mean_tau = [mean(τ_draws), mean(draws_matrix(fit1_nc, "tau")), mean(draws_matrix(fit1_c, "tau"))],
		q90_tau = [quantile(τ_draws, 0.9), quantile(vec(draws_matrix(fit1_nc, "tau")), 0.9), quantile(vec(draws_matrix(fit1_c, "tau")), 0.9)],
		mean_theta1 = [mean(θ1_draws), mean(draws_matrix(fit1_nc, "theta.1")), mean(draws_matrix(fit1_c, "theta.1"))],
		ess_bulk_tau = [missing, ess_bulk(draws_matrix(fit1_nc, "tau")), ess_bulk(draws_matrix(fit1_c, "tau"))],
		divergent = [missing, sum(sampler_diagnostics(fit1_nc).divergent), sum(sampler_diagnostics(fit1_c).divergent)])
end

# ╔═╡ 1824307d-4aa2-4881-a4fb-ee47a1ebecf3
md"
(e) With a non-normal data model, here ``y_i \sim \text{Poisson}(e^{\theta_i})``, the conditional posteriors are independent, and the Laplace approximation of each is ``\text{normal}(\hat\theta_i, \sqrt{v_i})``, where ``\hat\theta_i`` maximizes ``g_i(\theta) = \log p(y_i|\theta) - \theta^2 / (2\tau^2)`` (here: solves ``y_i - e^{\theta} - \theta / \tau^2 = 0``) and ``v_i = -1 / g_i''(\hat\theta_i) = 1 / (e^{\hat\theta_i} + 1/\tau^2)``. In general the mean is the mode of ``p(\theta|y, \tau)`` and the covariance is the inverse of the negative Hessian of ``\log p(y|\theta) + \log p(\theta|\tau)`` there; it is diagonal here because each ``\theta_i`` has its own observation.

(f) ``p(y_i|\tau) = \int p(y_i|\theta) p(\theta|\tau) d\theta \approx p(y_i|\hat\theta_i) \, \text{normal}(\hat\theta_i|0, \tau) \sqrt{2\pi v_i}``, and ``p(y|\tau)`` is the product over ``i``. Compared with the integral computed on a fine grid:
"

# ╔═╡ af972428-9551-444f-a9e1-533afa61e624
begin
	rng2 = Xoshiro(132)
	θ2_true = 0.5 .+ 0.7 .* randn(rng2, n1)
	y2 = rand.(rng2, Poisson.(exp.(θ2_true)))
	function laplace_i(y, τ, off)
		θ = log(y + 0.5)
		for _ in 1:50
			g = y - exp(θ + off) - θ / τ^2
			h = -exp(θ + off) - 1 / τ^2
			θ -= g / h
		end
		v = 1 / (exp(θ + off) + 1 / τ^2)
		(mode = θ, var = v, logmarg = logpdf(Poisson(exp(θ + off)), y) + logpdf(Normal(0, τ), θ) + 0.5 * log(2π * v))
	end
	# the model has an intercept: theta_i = 0.5 + tau * eta_i, with the intercept fixed at its true value to keep this one-dimensional
	function logmarg_grid(y, τ, off)
		θs = range(-8, 8; length = 4001)
		lw = [logpdf(Poisson(exp(θ + off)), y) + logpdf(Normal(0, τ), θ) for θ in θs]
		m = maximum(lw); m + log(sum(exp.(lw .- m)) * step(θs))
	end
	τg2 = range(0.05, 2; length = 400)
	lm_lap = [sum(laplace_i(y, τ, 0.5).logmarg for y in y2) for τ in τg2]
	lm_grid = [sum(logmarg_grid(y, τ, 0.5) for y in y2) for τ in τg2]
	(max_abs_difference = maximum(abs.(lm_lap .- lm_grid)), tau_at_max_laplace = τg2[argmax(lm_lap)], tau_at_max_grid = τg2[argmax(lm_grid)])
end

# ╔═╡ d82003a2-8c13-43bd-9988-75f57952ab09
let
	f = Figure(; size = (700, 350))
	ax = Axis(f[1, 1]; xlabel = "τ", ylabel = "log p(y|τ)")
	lines!(ax, τg2, lm_grid; color = :black, linewidth = 3, label = "numerical integration")
	lines!(ax, τg2, lm_lap; color = :red, linestyle = :dash, linewidth = 2, label = "Laplace approximation")
	ylims!(ax, maximum(lm_grid) - 30, maximum(lm_grid) + 2); axislegend(ax; position = :rb)
	f
end

# ╔═╡ fc217072-87e3-4bbd-a5a7-7f67aca4dea1
md"
The Laplace approximation of the marginal likelihood is close to the exact integral, and its maximum is at nearly the same ``\tau``. The error is largest for small counts, where the conditional posterior of ``\theta_i`` is skewed. This is the computation that INLA and TMB do for each value of the hyperparameters.
"

# ╔═╡ a7b3bd02-2fc6-4441-b38c-7c4e7a80efc4
md" ### Exercise 13.2: CD4 percentages of children with HIV."

# ╔═╡ f616ec32-cd47-4dfd-a1ce-07decb3694f5
begin
	cd4_raw = CSV.read(bw_datadir("cd4", "cd4.csv"), DataFrame)
	cd4 = dropmissing(cd4_raw, [:CD4PCT, :visage, :baseage])
	cd4.time = cd4.visage .- cd4.baseage
	ids = unique(cd4.newpid)
	cd4.child = indexin(cd4.newpid, ids)
	age0 = [first(cd4.baseage[cd4.child .== j]) for j in eachindex(ids)]
	(observations = nrow(cd4), children = length(ids))
end

# ╔═╡ b841eef2-8ac6-48af-8360-d8dff3c13f1c
md"
The book has 1075 observations of 254 children; dropping the rows with a missing CD4 percentage or age leaves 1072 observations of 250 children here (four children have no measured CD4 percentage at all).

(a) R's `lmer` corresponds to `MixedModels.jl` in Julia, which is not a dependency of this project. Its estimates are close to the maximum likelihood estimates of the model with the varying intercepts integrated out, as in exercise 13.1: for child ``j`` with ``n_j`` observations, ``y_j \sim \text{MVN}(X_j \beta, \sigma_y^2 I + \sigma_a^2 \mathbf{1}\mathbf{1}^T)``. This Stan program has the closed-form log density of that multivariate normal, maximized with L-BFGS (no priors, so this is maximum likelihood; `lmer`'s default REML differs slightly for the variances):
"

# ╔═╡ 256b5c99-e84c-4b06-bb5e-1e3d8a622e1c
stan_cd4_marginal = "
data {
  int<lower=0> N;
  int<lower=0> J;
  vector[N] y;
  vector[N] time;
  vector[J] age0;
  array[N] int<lower=1, upper=J> child;
}
parameters {
  real mu_a;
  real b1;
  real b2;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
model {
  vector[J] sum_r = rep_vector(0, J);
  vector[J] sum_r2 = rep_vector(0, J);
  vector[J] n = rep_vector(0, J);
  for (i in 1:N) {
    real r = y[i] - mu_a - b1 * age0[child[i]] - b2 * time[i];
    sum_r[child[i]] += r;
    sum_r2[child[i]] += square(r);
    n[child[i]] += 1;
  }
  for (j in 1:J) {
    real s2 = square(sigma_y);
    real d = s2 + n[j] * square(sigma_a);
    target += -0.5 * ((n[j] - 1) * log(s2) + log(d))
              - 0.5 * (sum_r2[j] - square(sigma_a) / d * square(sum_r[j])) / s2;
  }
}
";

# ╔═╡ c25f16d2-849a-492c-a06a-c33b1ecea665
begin
	cd4_data = (N = nrow(cd4), J = length(ids), y = Float64.(cd4.CD4PCT), time = cd4.time, age0 = age0, child = cd4.child)
	ml = DataFrame(stan(StanModel("cd4_marginal", stan_cd4_marginal), Optimize(; iter = 10_000); data = cd4_data, seed = 12))
	ml[:, [:mu_a, :b1, :b2, :sigma_a, :sigma_y]]
end

# ╔═╡ c1aac668-4910-4797-ad6a-da9759982a5f
md" (b) The varying-intercept model in Stan, with weakly informative priors:"

# ╔═╡ 2a4ad08c-65a2-48ec-8739-970ec2be0eb4
stan_cd4 = "
data {
  int<lower=0> N;
  int<lower=0> J;
  vector[N] y;
  vector[N] time;
  vector[J] age0;
  array[N] int<lower=1, upper=J> child;
}
parameters {
  real mu_a;
  real b1;
  real b2;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
  vector[J] a;
}
model {
  mu_a ~ normal(25, 25);
  b1 ~ normal(0, 5);
  b2 ~ normal(0, 5);
  sigma_a ~ normal(0, 20);
  sigma_y ~ normal(0, 20);
  a ~ normal(mu_a, sigma_a);
  y ~ normal(a[child] + b1 * age0[child] + b2 * time, sigma_y);
}
generated quantities {
  vector[J] A = a + b1 * age0;
}
";

# ╔═╡ e1355810-8ac6-486c-ba6e-c65ffb039804
begin
	fit_cd4 = stan(StanModel("cd4", stan_cd4), Sample(); data = cd4_data, seed = 13)
	fit_summary(fit_cd4, [:mu_a, :b1, :b2, :sigma_a, :sigma_y])
end

# ╔═╡ 96ced9eb-e820-4a1b-b401-536e6bbbf054
md"
(c) The linear fit for child ``j`` is ``y = A_j + B t`` with ``A_j = a_j + b_1 \, \text{age0}_j`` and ``B = b_2``. Posterior means and sds for the first 10 children, and ``B``:
"

# ╔═╡ 3a58f6ce-20d4-4226-8ac3-baa13ed5b592
let
	post = posterior_df(fit_cd4)
	DataFrame(child = [string.(ids[1:10]); "B"],
		estimate = [[mean(post[:, "A.$j"]) for j in 1:10]; mean(post.b2)],
		sd = [[std(post[:, "A.$j"]) for j in 1:10]; std(post.b2)],
		observations = [[count(==(j), cd4.child) for j in 1:10]; missing])
end

# ╔═╡ d88e9f02-a0c0-4f95-a84d-387bd244edbd
md"
The intercepts for children with few observations are pulled toward the population line ``\mu_a + b_1 \, \text{age0}_j``. CD4 percentage declines by roughly 3 percentage points per year. The posterior means agree with the maximum likelihood estimates of part (a). The bulk ESS of ``\mu_a`` and ``b_1`` is only a few hundred because they are strongly correlated (age0 is not centered); centering age0 would fix that.
"

# ╔═╡ 6f80b168-0df2-4241-ae96-de6f07fd22e3
md" ### Exercise 13.4: a Laplace approximation and PSIS for a binomial regression."

# ╔═╡ ac7a93f6-d96e-4f01-9941-bb567b90bfbc
begin
	rng4 = Xoshiro(134)
	J4 = 10
	α4, β4 = 0.5 * rand(rng4, TDist(4)) * 2, rand(rng4, TDist(4))
	x4 = rand(rng4, J4)
	n4 = [begin k = 0; while k == 0; k = rand(rng4, Poisson(5)); end; k end for _ in 1:J4]
	y4 = rand.(rng4, Binomial.(n4, logistic.(α4 .+ β4 .* x4)))
	(alpha_true = α4, beta_true = β4, n = n4, y = y4)
end

# ╔═╡ 0a57e429-0a60-42e8-8981-5632108cc04d
stan_binom_t4 = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=1> n;
  array[J] int<lower=0> y;
}
parameters {
  real alpha;
  real beta;
}
model {
  alpha ~ student_t(4, 0, 2);
  beta ~ student_t(4, 0, 1);
  y ~ binomial_logit(n, alpha + beta * x);
}
";

# ╔═╡ 9cd9c6d3-3c52-45a8-a965-02197e07a612
begin
	m4 = StanModel("binom_t4", stan_binom_t4)
	d4 = (J = J4, x = x4, n = n4, y = y4)
	post4 = posterior_df(stan(m4, Sample(; num_samples = 4000); data = d4, seed = 14))
	q4(v, p) = quantile(v, p)
	DataFrame(parameter = ["alpha", "beta"], truth = [α4, β4],
		q25 = [q4(post4.alpha, 0.25), q4(post4.beta, 0.25)], q75 = [q4(post4.alpha, 0.75), q4(post4.beta, 0.75)],
		in_50pct_interval = [q4(post4.alpha, 0.25) < α4 < q4(post4.alpha, 0.75), q4(post4.beta, 0.25) < β4 < q4(post4.beta, 0.75)])
end

# ╔═╡ d7e8a6e5-7b9f-479c-ab12-c14d7f40ffc8
let
	f = Figure(; size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "y / n")
	xs = range(0, 1; length = 101)
	curves = [logistic.(r.alpha .+ r.beta .* xs) for r in eachrow(post4[1:40:end, :])]
	for c in curves; lines!(ax, xs, c; color = (:steelblue, 0.15)); end
	lines!(ax, xs, logistic.(mean(post4.alpha) .+ mean(post4.beta) .* xs); color = :black, linewidth = 2, label = "posterior mean fit")
	lines!(ax, xs, logistic.(α4 .+ β4 .* xs); color = :red, linestyle = :dash, linewidth = 2, label = "true curve")
	scatter!(ax, x4, y4 ./ n4; markersize = 4 .* sqrt.(n4) .+ 4, color = :black)
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 94adb729-037f-4948-89d6-49e0ffb584d7
md"
The points are sized by ``n_j``; the light curves are 100 posterior draws.

(c) and (d) The normal approximation at the mode, its importance ratios, and the PSIS-corrected estimates:
"

# ╔═╡ 82f41ca6-10b1-40ef-851b-00ad2e7940e3
begin
	opt4 = stan(m4, Optimize(; jacobian = true); data = d4, seed = 15)
	lap4 = DataFrame(stan(m4, CmdStan.Laplace(; mode = opt4, draws = 4000); data = d4, seed = 15))
	w4, k4 = importance_weights(lap4.log_p__ .- lap4.log_q__)
	wsd(v, w) = sqrt(sum(w .* (v .- sum(w .* v)) .^ 2))
	DataFrame(parameter = ["alpha", "beta"],
		mcmc_mean = [mean(post4.alpha), mean(post4.beta)], laplace_mean = [mean(lap4.alpha), mean(lap4.beta)],
		psis_mean = [sum(w4 .* lap4.alpha), sum(w4 .* lap4.beta)],
		mcmc_sd = [std(post4.alpha), std(post4.beta)], laplace_sd = [std(lap4.alpha), std(lap4.beta)],
		psis_sd = [wsd(lap4.alpha, w4), wsd(lap4.beta, w4)], pareto_k = [k4, k4])
end

# ╔═╡ dd122179-0ece-4c21-b3be-adc6717e53c1
md"
With only about 50 binomial trials the posterior is not quite normal (the ``t_4`` priors add heavier tails), and the importance weights move the Laplace estimates toward the MCMC ones. ``\hat{k}`` below 0.7 says the weights are reliable.
"

# ╔═╡ Cell order:
# ╠═3f020f83-d9dc-4f0a-b971-ee05d9d942f2
# ╠═ef320bce-a427-4403-94a7-7dc8602b4eb0
# ╠═e9ac6ad4-9b62-4201-b9ee-ed7e6a63f178
# ╟─6f521808-a562-48c3-a9f5-c3a6f3dbc7bc
# ╟─54e93b60-1710-4478-b648-692802fc9306
# ╠═748c6ee2-d5d6-4038-bd89-1f615bd6ee7d
# ╟─3c2a8203-7916-465b-97d8-d77d53e48bf2
# ╟─b3ef2c38-5050-4c71-92ee-866720f0e3cf
# ╟─6703ea86-9fc4-4955-8264-8e05937b59cb
# ╠═1e3e9b45-10d1-4b73-9099-71ba061f0ee7
# ╠═5097f7f9-df98-4e9d-8ff9-7f9bbdf77b18
# ╠═5ffcad76-5efa-4f95-912d-df91b17d1d69
# ╠═2b8f7b47-20a7-4b1b-97a3-1972204c197d
# ╟─1824307d-4aa2-4881-a4fb-ee47a1ebecf3
# ╠═af972428-9551-444f-a9e1-533afa61e624
# ╠═d82003a2-8c13-43bd-9988-75f57952ab09
# ╟─fc217072-87e3-4bbd-a5a7-7f67aca4dea1
# ╟─a7b3bd02-2fc6-4441-b38c-7c4e7a80efc4
# ╠═f616ec32-cd47-4dfd-a1ce-07decb3694f5
# ╟─b841eef2-8ac6-48af-8360-d8dff3c13f1c
# ╠═256b5c99-e84c-4b06-bb5e-1e3d8a622e1c
# ╠═c25f16d2-849a-492c-a06a-c33b1ecea665
# ╟─c1aac668-4910-4797-ad6a-da9759982a5f
# ╠═2a4ad08c-65a2-48ec-8739-970ec2be0eb4
# ╠═e1355810-8ac6-486c-ba6e-c65ffb039804
# ╟─96ced9eb-e820-4a1b-b401-536e6bbbf054
# ╠═3a58f6ce-20d4-4226-8ac3-baa13ed5b592
# ╟─d88e9f02-a0c0-4f95-a84d-387bd244edbd
# ╟─6f80b168-0df2-4241-ae96-de6f07fd22e3
# ╠═ac7a93f6-d96e-4f01-9941-bb567b90bfbc
# ╠═0a57e429-0a60-42e8-8981-5632108cc04d
# ╠═9cd9c6d3-3c52-45a8-a965-02197e07a612
# ╠═d7e8a6e5-7b9f-479c-ab12-c14d7f40ffc8
# ╟─94adb729-037f-4948-89d6-49e0ffb584d7
# ╠═82f41ca6-10b1-40ef-851b-00ad2e7940e3
# ╟─dd122179-0ece-4c21-b3be-adc6717e53c1
