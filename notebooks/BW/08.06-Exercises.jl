### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ d7b9c896-807b-4e25-b4a4-eec485d15e30
using Pkg

# ╔═╡ f91d27b8-9d17-456f-a872-6268ab4a851d
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 7d955443-14f3-4b9b-a932-c466cd85c3cf
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 2eda826b-4e74-407d-9eb6-ae86c63235fd
md" ## Chapter 8.6 - Visualizing and checking fitted models: exercises."

# ╔═╡ ddf187f1-4042-4b65-bb7b-895fa3e97a81
md" ##### Set page layout for notebook."

# ╔═╡ 489a8f36-0abb-4042-870d-97d6770627f8
notebook_layout()

# ╔═╡ a7a02849-b9d3-4e31-aff8-4becce9d72dc
md"""
Worked versions of exercises 8.1-8.6. These are not in the book's code. Exercise 8.6 uses the NBA data from the book's `exercises/chapter_08`.
"""

# ╔═╡ 5a5def87-1ca9-461e-8cac-a6e93b13acf1
md" ### Exercise 8.1: logistic regression with normal(0, 10) priors."

# ╔═╡ fba8abf9-0206-4649-b058-868e96c12933
stan_logistic_normal10 = "
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ bernoulli_logit(alpha + X * beta);
}
";

# ╔═╡ db216597-862b-4758-82fc-9026d139c401
md"
(a) The prior is weakly informative only if the predictors are on a scale where coefficients of 10 or more are implausible, for example predictors standardized to sd 1/2 or 1, and there are few of them. (b) A prior predictive check shows what it implies for the probabilities. With 5 standardized predictors, normal(0, 10) puts most predicted probabilities (more than 80%) below 0.01 or above 0.99, a strong statement:
"

# ╔═╡ 0e0a6a6e-94ed-4f59-8a13-51f8c5b33f02
let
	rng = Xoshiro(81)
	X = randn(rng, 200, 5)
	p = vec(reduce(hcat, [logistic.(10 * randn(rng) .+ X * (10 .* randn(rng, 5))) for _ in 1:200]))
	f = Figure(; size = (600, 300))
	ax = Axis(f[1, 1]; xlabel = "Prior predictive Pr(y = 1)")
	hist!(ax, p; bins = 50, color = (:steelblue, 0.7)); hideydecorations!(ax)
	display(f)
	(share_below_0_01_or_above_0_99 = mean((p .< 0.01) .| (p .> 0.99)),)
end

# ╔═╡ 3cd17cf9-c3d4-4e40-a2a4-75986c4956a1
md"
Other checks: compare the posterior with the prior (the posterior sd should be much smaller than 10), and check sensitivity to the prior by power scaling (Section 8.5) or by refitting with normal(0, 2.5). Separation in the data is the case where this prior matters most.

A fit to simulated data to check that the program runs:
"

# ╔═╡ ed4bab4b-e106-414f-9cff-220f9c1db4a2
let
	rng = Xoshiro(82)
	X = randn(rng, 300, 3)
	y = Int.(rand(rng, 300) .< logistic.(0.3 .+ X * [1.0, -0.5, 0.0]))
	fit = stan(StanModel("logistic_normal10", stan_logistic_normal10), Sample(); seed = 1, data = (N = 300, K = 3, X = X, y = y))
	fit_summary(fit, [:alpha, :beta])[:, [:name, :Mean, :StdDev, :R_hat]]
end

# ╔═╡ fd04622b-d9f0-4b55-ab46-9a839e99241e
md" ### Exercise 8.2: 8 schools with unknown standard errors."

# ╔═╡ 17b60e8c-e987-4762-94d0-8b8e90965129
md"
(a) Treat the reported standard errors ``s_j`` as estimates of unknown ``\sigma_j`` based on ``n_j`` students: ``(n_j - 1) s_j^2 / \sigma_j^2 \sim \chi^2_{n_j - 1}``, with a weak lognormal prior on ``\sigma_j`` around ``s_j``. (b) Compare with the known-``\sigma`` model by LOO on the estimates ``y_j``, and (c) compare the inferences for the treatment effects.
"

# ╔═╡ 188fd87b-c73d-4d68-88ca-b7c089e6ae56
stan_schools_sigma = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] s;
  vector<lower=2>[J] n;
  int<lower=0, upper=1> estimate_sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
  vector<lower=0>[estimate_sigma ? J : 0] sigma_free;
}
transformed parameters {
  vector[J] theta = mu + tau * eta;
  vector[J] sigma = estimate_sigma ? sigma_free : s;
}
model {
  eta ~ std_normal();
  if (estimate_sigma) {
    sigma_free ~ lognormal(log(s), 1);
    ((n - 1) .* square(s) ./ square(sigma_free)) ~ chi_square(n - 1);
    target += sum(log(2 * (n - 1) .* s ./ square(sigma_free)));   // Jacobian of the transform of s
  }
  y ~ normal(theta, sigma);
}
generated quantities {
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = normal_lpdf(y[j] | theta[j], sigma[j]);
}
";

# ╔═╡ 3012f5e5-06ac-4aa2-9ad7-b16116f5ee7e
begin
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	m_ss = StanModel("schools_sigma", stan_schools_sigma)
	ss_fits = map([0, 1]) do e
		fit = stan(m_ss, Sample(; delta = 0.95); seed = 1,
			data = (J = 8, y = schools.y, s = schools.sigma, n = Float64.(schools.n), estimate_sigma = e))
		post = posterior_df(fit)
		loo, _, ks = psisloo(Matrix(select(post, r"^log_lik\.")))
		(model = e == 0 ? "known σ" : "estimated σ", post = post, elpd_loo = loo, max_k = maximum(ks))
	end
	DataFrame([(model = f.model, elpd_loo = f.elpd_loo, max_pareto_k = f.max_k, mu = mean(f.post.mu),
		tau_median = median(f.post.tau), theta_A = median(f.post[:, "theta.1"]), theta_C = median(f.post[:, "theta.3"]),
		sigma_A = median(f.post[:, "sigma.1"])) for f in ss_fits])
end

# ╔═╡ 234d13c2-eb36-4746-bc9e-6bc381ad1a9b
md"
With 35-99 students per school, the standard errors are estimated well, so the two models give nearly the same LOO and nearly the same inferences for the effects: treating the ``\sigma_j`` as known is a good approximation here.
"

# ╔═╡ 08aea93d-b804-4604-bfe9-5fd23696fd30
md" ### Exercise 8.3: a gamma model and a posterior predictive check."

# ╔═╡ 143d664e-e66a-4348-b7d0-1da578e06f66
md"
``y_i \sim \text{gamma}(a, b x_i)`` (shape ``a``, rate ``b x_i``), ``\log a \sim \text{normal}(\log 5, \log 2)``, ``\log b \sim \text{normal}(\log 0.1, \log 10)``. (a) In terms of ``\log a`` and ``\log b``, up to a constant:

``\log p(a, b | y) = \sum_i \left[ a \log(b x_i) - \log\Gamma(a) + (a - 1) \log y_i - b x_i y_i \right] - \frac{(\log a - \log 5)^2}{2 (\log 2)^2} - \frac{(\log b - \log 0.1)^2}{2 (\log 10)^2}.``

(b) The Stan program, fit to data simulated from the model with ``a = 5``, ``b = 0.1``:
"

# ╔═╡ d5a153e3-b3d2-4910-a915-653ad6f114f1
stan_gamma_ppc = "
data {
  int<lower=0> N;
  vector<lower=0>[N] x;
  vector<lower=0>[N] y;
}
parameters {
  real log_a;
  real log_b;
}
transformed parameters {
  real a = exp(log_a);
  real b = exp(log_b);
}
model {
  log_a ~ normal(log(5), log(2));
  log_b ~ normal(log(0.1), log(10));
  y ~ gamma(a, b * x);
}
generated quantities {
  array[N] real y_rep = gamma_rng(a, b * x);
  real T_rep = mean(y_rep);
}
";

# ╔═╡ a08c3495-8890-4658-b594-a33a0c15d11d
let
	rng = Xoshiro(83)
	x = 1 .+ 9 .* rand(rng, 50)
	y = [rand(rng, Gamma(5, 1 / (0.1 * xi))) for xi in x]
	post = posterior_df(stan(StanModel("gamma_ppc", stan_gamma_ppc), Sample(); seed = 1, data = (N = 50, x = x, y = y)))
	f = Figure(; size = (600, 300))
	ax = Axis(f[1, 1]; xlabel = "T(y_rep) = mean(y_rep)")
	hist!(ax, post.T_rep; bins = 40, color = (:steelblue, 0.7)); vlines!(ax, [mean(y)]; color = :black, linewidth = 3)
	hideydecorations!(ax)
	display(f)
	(a = mean(post.a), b = mean(post.b), T_y = mean(y), p_value = mean(post.T_rep .>= mean(y)))
end

# ╔═╡ 2421d44c-9572-44d3-9f44-7fe6538e651b
md"
The mean is a weak test statistic here: the model has a scale parameter that fits it directly, so the check would pass for almost any data.
"

# ╔═╡ 4735bef5-07f0-403f-ad88-c095737debf6
md" ### Exercise 8.4: 8 schools with ``y_1 = 1000``."

# ╔═╡ 67397bc6-ec99-4ce3-b940-39349ecaa807
begin
	y_1000 = copy(schools.y); y_1000[1] = 1000
	post_1000 = posterior_df(stan(StanModel("schools_sigma", stan_schools_sigma), Sample(; delta = 0.95); seed = 1,
		data = (J = 8, y = y_1000, s = schools.sigma, n = Float64.(schools.n), estimate_sigma = 0)))
	(mean_y = mean(y_1000), mu_median = median(post_1000.mu), tau_median = median(post_1000.tau),
	 theta_A_median = median(post_1000[:, "theta.1"]), theta_C_median = median(post_1000[:, "theta.3"]),
	 options_a = (i = 130, ii = 7 / 8 * 130 + 1 / 8 * 1000, iii = 1 / 8 * 130 + 7 / 8 * 1000, iv = 1000))
end

# ╔═╡ 557570dc-bd59-454b-a6f3-49576d36c4ca
md"
(a) ``\theta_1`` is essentially 1000, option (iv): with ``\tau`` estimated at several hundred, school A's standard error of 15 is tiny compared with the spread between schools, so there is almost no pooling. (b) School C, too, is barely pooled: its estimate stays near its raw value of -3, not 7. (c) One might expect the extreme school to drag the others up; instead the large ``\tau`` means that all schools are treated as nearly unrelated, so each keeps close to its own data.
"

# ╔═╡ 62e4cd12-a4be-42ba-a4a9-a076d00cb836
md" ### Exercise 8.5: a two-component mixture fit with a normal model."

# ╔═╡ 3fbdf324-a365-4ad8-8da8-07910cf3d651
md"
(a) ``p(\theta, a | y) \propto \text{normal}^+(a | 0, 3) \prod_i 0.5 \, \text{normal}(y_i | (1 - 2\theta_i) a, 1)``. (b) Summing over each ``\theta_i``: ``p(a | y) \propto \text{normal}^+(a | 0, 3) \prod_i [0.5 \, \text{normal}(y_i | a, 1) + 0.5 \, \text{normal}(y_i | -a, 1)]``. (c) The normal-normal model gives ``\mu \approx \bar{y} \approx 0`` with sd ``1/\sqrt{n}``: a confident estimate of a mean that describes no observation. A posterior predictive check reveals it at once.
"

# ╔═╡ 5a5f5fd9-8799-4067-b1f3-c2b5a602bc77
begin
	rng_mix = Xoshiro(85)
	y_mix = [(rand(rng_mix) < 0.5 ? 2.0 : -2.0) + randn(rng_mix) for _ in 1:1000]
end;

# ╔═╡ c4c406f1-a8cc-44e7-b1ba-1861206c6c81
stan_mix_a = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real<lower=0> a;
}
model {
  a ~ normal(0, 3);
  for (i in 1:N) target += log_mix(0.5, normal_lpdf(y[i] | a, 1), normal_lpdf(y[i] | -a, 1));
}
";

# ╔═╡ 9450b484-56de-4fdb-b512-964c74d977cb
stan_normal_mu = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  mu ~ normal(0, 3);
  y ~ normal(mu, 1);
}
generated quantities {
  array[N] real y_rep = normal_rng(rep_vector(mu, N), 1);
}
";

# ╔═╡ 2116050c-39bb-4250-b6b9-39a3f1f16dcf
begin
	post_a = posterior_df(stan(StanModel("mix_a", stan_mix_a), Sample(); seed = 1, data = (N = 1000, y = y_mix)))
	post_mu = posterior_df(stan(StanModel("normal_mu", stan_normal_mu), Sample(); seed = 1, data = (N = 1000, y = y_mix)))
	# p(a | y) on a grid, from (b)
	a_grid = range(1.8, 2.2; length = 401)
	lp = [logpdf(Normal(0, 3), a) + sum(log.(0.5 .* pdf.(Normal(a, 1), y_mix) .+ 0.5 .* pdf.(Normal(-a, 1), y_mix))) for a in a_grid]
	pa = exp.(lp .- maximum(lp)); pa ./= sum(pa)
	(a_stan = (mean(post_a.a), std(post_a.a)), a_grid = (sum(pa .* a_grid), sqrt(sum(pa .* a_grid .^ 2) - sum(pa .* a_grid)^2)),
	 mu_wrong_model = (mean(post_mu.mu), std(post_mu.mu)))
end

# ╔═╡ fe1f36a8-a80f-443e-bfa4-232a46122e06
let
	yrep = Matrix(select(post_mu, r"^y_rep\."))
	f = Figure(; size = (700, 320))
	ax = Axis(f[1, 1]; title = "Normal model: data (bars) and 10 replications (lines)")
	hist!(ax, y_mix; bins = 50, normalization = :pdf, color = (:grey, 0.5))
	for r in eachrow(yrep[1:400:4000, :])
		k = kde(r); lines!(ax, k.x, k.density; color = (:blue, 0.5))
	end
	hideydecorations!(ax)
	f
end

# ╔═╡ 9e0c0023-d7ce-4183-924c-646eb43f6744
md" ### Exercise 8.6: how much is one NBA game worth?"

# ╔═╡ afe894d0-86d9-4abe-b30d-50d4f00ad679
md"
The over/under win totals are betting markets' expectations of a team's wins in the 82-game season: before the season (the prior) and on 27 December 2023, after about 30 games (win fractions like 12/30 and 23/29 in the data). The December line includes the games already won, so the market's estimate of the win probability in the remaining games is

``p_{\rm dec} = (\text{line}_{\rm dec} - n \times \text{win fraction}) / (82 - n), \quad n = 30.``

If the market combines the preseason probability and the record like a prior worth ``n_0`` games, ``p_{\rm dec} \approx (n_0 \, p_{\rm prior} + n \times \text{win fraction}) / (n_0 + n)``. A regression of ``p_{\rm dec}`` on both gives coefficients in the ratio ``n_0 : n``.
"

# ╔═╡ 42f6d218-1f5a-44a5-9ca1-5017571b8947
begin
	nba = CSV.read(bw_datadir("nba", "nba2023.csv"), DataFrame)
	n_played = 30
	nba.p_prior = nba.over_under_beginning ./ 82
	nba.p_dec = (nba.over_under_as_of_dec .- n_played .* nba.win_fraction) ./ (82 - n_played)
	nba[:, [:team, :win_fraction, :p_prior, :p_dec]]
end

# ╔═╡ e1546284-5922-49d1-add0-9df4857d0840
stan_nba = "
data {
  int<lower=0> N;
  vector[N] p_prior, win_fraction, p_dec;
  real n_played;
}
parameters {
  real a;
  real<lower=0> b;
  real<lower=0> c;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 0.5);
  b ~ normal(0, 1);
  c ~ normal(0, 1);
  sigma ~ normal(0, 0.1);
  p_dec ~ normal(a + b * p_prior + c * win_fraction, sigma);
}
generated quantities {
  real games_worth_of_prior = n_played * b / c;
}
";

# ╔═╡ 122aa846-7f93-4ebd-bca1-f8f7efeba7f2
begin
	fit_nba = stan(StanModel("nba", stan_nba), Sample(); seed = 1,
		data = (N = nrow(nba), p_prior = nba.p_prior, win_fraction = nba.win_fraction, p_dec = nba.p_dec, n_played = n_played))
	fit_summary(fit_nba, [:a, :b, :c, :sigma, :games_worth_of_prior])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("50%"), Symbol("95%")]]
end

# ╔═╡ 725e8945-7422-420c-bc4c-17f968900c2e
md"
The preseason line carries the information of about 55 games of results (90% interval roughly 30 to 85): only after about two-thirds of the season does the record weigh as much as the prior. Win-loss records are noisy (close games are nearly coin flips), which is why the market still leans on the prior after 30 games. Using the point differential instead of the win fraction, or adjusting for schedule strength, would refine this; (b) asks to repeat the analysis with data from other seasons, which are not in the book's repository.
"

# ╔═╡ Cell order:
# ╠═d7b9c896-807b-4e25-b4a4-eec485d15e30
# ╠═f91d27b8-9d17-456f-a872-6268ab4a851d
# ╠═7d955443-14f3-4b9b-a932-c466cd85c3cf
# ╟─2eda826b-4e74-407d-9eb6-ae86c63235fd
# ╟─ddf187f1-4042-4b65-bb7b-895fa3e97a81
# ╠═489a8f36-0abb-4042-870d-97d6770627f8
# ╟─a7a02849-b9d3-4e31-aff8-4becce9d72dc
# ╟─5a5def87-1ca9-461e-8cac-a6e93b13acf1
# ╠═fba8abf9-0206-4649-b058-868e96c12933
# ╟─db216597-862b-4758-82fc-9026d139c401
# ╠═0e0a6a6e-94ed-4f59-8a13-51f8c5b33f02
# ╟─3cd17cf9-c3d4-4e40-a2a4-75986c4956a1
# ╠═ed4bab4b-e106-414f-9cff-220f9c1db4a2
# ╟─fd04622b-d9f0-4b55-ab46-9a839e99241e
# ╟─17b60e8c-e987-4762-94d0-8b8e90965129
# ╠═188fd87b-c73d-4d68-88ca-b7c089e6ae56
# ╠═3012f5e5-06ac-4aa2-9ad7-b16116f5ee7e
# ╟─234d13c2-eb36-4746-bc9e-6bc381ad1a9b
# ╟─08aea93d-b804-4604-bfe9-5fd23696fd30
# ╟─143d664e-e66a-4348-b7d0-1da578e06f66
# ╠═d5a153e3-b3d2-4910-a915-653ad6f114f1
# ╠═a08c3495-8890-4658-b594-a33a0c15d11d
# ╟─2421d44c-9572-44d3-9f44-7fe6538e651b
# ╟─4735bef5-07f0-403f-ad88-c095737debf6
# ╠═67397bc6-ec99-4ce3-b940-39349ecaa807
# ╟─557570dc-bd59-454b-a6f3-49576d36c4ca
# ╟─62e4cd12-a4be-42ba-a4a9-a076d00cb836
# ╟─3fbdf324-a365-4ad8-8da8-07910cf3d651
# ╠═5a5f5fd9-8799-4067-b1f3-c2b5a602bc77
# ╠═c4c406f1-a8cc-44e7-b1ba-1861206c6c81
# ╠═9450b484-56de-4fdb-b512-964c74d977cb
# ╠═2116050c-39bb-4250-b6b9-39a3f1f16dcf
# ╠═fe1f36a8-a80f-443e-bfa4-232a46122e06
# ╟─9e0c0023-d7ce-4183-924c-646eb43f6744
# ╟─afe894d0-86d9-4abe-b30d-50d4f00ad679
# ╠═42f6d218-1f5a-44a5-9ca1-5017571b8947
# ╠═e1546284-5922-49d1-add0-9df4857d0840
# ╠═122aa846-7f93-4ebd-bca1-f8f7efeba7f2
# ╟─725e8945-7422-420c-bc4c-17f968900c2e
