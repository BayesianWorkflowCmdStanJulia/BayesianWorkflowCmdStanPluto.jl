### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c23fcd80-6a6e-4a33-860f-0f69ad705d93
using Pkg

# ╔═╡ 780201eb-e8ee-403f-b373-a71a6edfb026
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 9390bbbc-3ce5-48b7-9c9e-662d780c284a
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 25f025f5-dfa6-4d62-b874-5733a7f3c997
md" ## Chapter 12.3 - Diagnosing and fixing problems with fitting: failure modes and steps forward."

# ╔═╡ 9f288119-1009-4b67-b7d1-264b2ea72ad1
md" ##### Set page layout for notebook."

# ╔═╡ 27aac758-305d-4065-a8e4-96127aefa1bf
notebook_layout()

# ╔═╡ b506417c-2a88-45a4-a1d9-388b82943d84
md"""
Section 12.3 of the book: simple examples of common computational failures, how the diagnostics reveal them, and how to fix them. The data are simulated here, as the book does not give them; the pedantic warnings come from `stanc_warnings` (stanc's `--warn-pedantic`).
"""

# ╔═╡ 4387bec5-910f-4ac8-9f0d-977f0fd9f6bf
# Convergence summary of a fit for some variables: R-hat, bulk and tail ESS, and the
# numbers of divergent transitions and of transitions that hit the maximum tree depth.
function diagnostics(fit, vars)
	sd = sampler_diagnostics(fit)
	DataFrame(map(vars) do v
		x = draws_matrix(fit, v)
		(variable = v, mean = mean(x), sd = std(vec(x)), q5 = quantile(vec(x), 0.05), q95 = quantile(vec(x), 0.95),
		 rhat = rhat(x), ess_bulk = ess_bulk(x), ess_tail = ess_tail(x),
		 divergent = sum(sd.divergent), treedepth_hits = sum(sd.treedepth_hits))
	end)
end;

# ╔═╡ 3f6934d8-18fc-41be-b4c1-16cafb0e2215
md" ### Improper posterior: logistic regression with separation."

# ╔═╡ 7f492dcb-666a-4753-86e7-e933766327ad
begin
	x_sep = collect(range(-1, 1; length = 10))
	y_sep = Int.(x_sep .> 0)
	sep_data = (N = 10, M = 1, y = y_sep, x = reshape(x_sep, :, 1))
end;

# ╔═╡ 7e0576ba-b79a-4bd3-9a45-b047d14293f4
stan_logit_noprior = "
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
}
model {
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
";

# ╔═╡ e32cf5b1-240d-4528-ae61-be1e8ecc8838
begin
	# with an improper posterior a chain can fail (it does on Linux), so keep the result anyway
	fit_noprior = stan(StanModel("logit_noprior", stan_logit_noprior), Sample(); data = sep_data, seed = 1,
		throw_on_error = false)
	# draws of the chains that finished (a chain that stops early has no "Elapsed" timing in its CSV)
	finished_chains_df(fit) = reduce(vcat, [insertcols!(DataFrame(c.data, c.column_names), 1, :chain => i)
		for (i, c) in enumerate(CmdStan.stan_csvs(fit)) if haskey(c.timing, "Total")])
	post_noprior = finished_chains_df(fit_noprior)
	(cmdstan_success = success(fit_noprior), finished_chains = unique(post_noprior.chain),
		diagnostics = success(fit_noprior) ? diagnostics(fit_noprior, ["alpha", "beta.1"]) :
			combine(groupby(post_noprior, :chain), :alpha => mean => :alpha, "beta.1" => mean => :beta))
end

# ╔═╡ 65e5fd77-c831-4a8c-aaf7-9a21aecbe409
stanc_warnings(stan_logit_noprior) |> Base.Text

# ╔═╡ b276ecfd-e92f-46d3-8b14-e4e6b814f87b
stan_logit_prior = "
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
";

# ╔═╡ d25e574b-3d86-4bdf-aed6-d82124c8c79d
begin
	m_logit_prior = StanModel("logit_prior", stan_logit_prior)
	fit_prior = stan(m_logit_prior, Sample(); data = sep_data, seed = 1)
	diagnostics(fit_prior, ["alpha", "beta.1"])
end

# ╔═╡ 6d43e5e6-1cf4-4a79-b444-0cee5fdb625f
md" #### Figure 12.4: the data, and the draws of the improper and of the proper posterior."

# ╔═╡ 0549fbda-e83f-4b81-8391-2d3ad5c01309
let
	f = Figure(; size = (1100, 360))
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "y"); scatter!(ax, x_sep, y_sep; color = :black)
	for (j, (label, p)) in enumerate([("no prior (improper)", post_noprior), ("normal(0, 10) priors", DataFrame(fit_prior))])
		ax = Axis(f[1, j + 1]; title = label, xlabel = "alpha", ylabel = "beta")
		scatter!(ax, p.alpha, p[:, "beta.1"]; color = p.chain, colormap = :tab10, colorrange = (1, 10), markersize = 3)
	end
	f
end

# ╔═╡ 59a304ce-6f61-4d86-8343-aff5e994ef94
md" ### An unused parameter."

# ╔═╡ 588edf2c-f244-4eb4-ae34-ea5ba3870614
stan_logit_gamma = "
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
  real gamma;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
";

# ╔═╡ b8b50b1f-e3f8-4072-89e1-bf6060b4f8ce
begin
	fit_gamma = stan(StanModel("logit_gamma", stan_logit_gamma), Sample(); data = sep_data, seed = 1)
	diagnostics(fit_gamma, ["alpha", "beta.1", "gamma"])
end

# ╔═╡ bb0e2e39-2465-4848-b33b-91f787c4e4fb
stanc_warnings(stan_logit_gamma) |> Base.Text

# ╔═╡ 16915496-d3e4-4d30-b0a6-694b91464c3d
md" #### Figure 12.5: traceplots of the unused parameter drifting to infinity."

# ╔═╡ 88634ce5-b7dc-40eb-a3f1-21f5ba1768d2
let
	x = draws_matrix(fit_gamma, "gamma")
	f = Figure(; size = (900, 300))
	ax = Axis(f[1, 1]; xlabel = "Iteration", ylabel = "gamma")
	for c in 1:size(x, 2); lines!(ax, x[:, c]; label = "chain $c"); end
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 5bb67932-5e08-4644-b90f-29dab52b4d70
md" ### Competing parameters: a constant column in the predictor matrix."

# ╔═╡ a16a2e29-719a-4f79-b2c0-7653ad14a3e5
begin
	rng_sep = Xoshiro(123)
	x_c = randn(rng_sep, 100)
	y_c = Int.(rand(rng_sep, 100) .< logistic.(0.5 .+ x_c))
	t_one = @elapsed fit_one = stan(m_logit_prior, Sample(); data = (N = 100, M = 1, y = y_c, x = reshape(x_c, :, 1)), seed = 2)
	t_two = @elapsed fit_two = stan(m_logit_prior, Sample(); data = (N = 100, M = 2, y = y_c, x = hcat(ones(100), x_c)), seed = 2)
	(seconds_without = t_one, seconds_with_constant_column = t_two,
	 cor_alpha_beta1 = cor(posterior_df(fit_two).alpha, posterior_df(fit_two)[:, "beta.1"]))
end

# ╔═╡ 023a35b6-c435-4a28-9312-c98ebf958bfe
diagnostics(fit_two, ["alpha", "beta.1", "beta.2"])

# ╔═╡ 36ec4cb1-40f4-425a-985d-b7e5954d7ce5
md" #### Figure 12.6: alpha and beta[1] trade off against each other."

# ╔═╡ d946a49b-d2d2-49a1-8870-b9552537d028
let
	p = posterior_df(fit_two)
	f = Figure(; size = (900, 350))
	scatter!(Axis(f[1, 1]; xlabel = "alpha", ylabel = "beta[1]"), p.alpha, p[:, "beta.1"]; markersize = 3)
	scatter!(Axis(f[1, 2]; xlabel = "alpha + beta[1]", ylabel = "beta[2]"), p.alpha .+ p[:, "beta.1"], p[:, "beta.2"]; markersize = 3)
	f
end

# ╔═╡ 68074dae-f302-4688-93f4-730e5d92fbc8
md" ### High posterior correlation: the Kilpisjärvi regression with uncentered year."

# ╔═╡ e0940ab4-64ba-40a8-98e8-8e7520e6ff61
kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';');

# ╔═╡ c60e2a5e-19d8-4d92-9bb2-119112cb817b
stan_linear_glm = "
data {
  int<lower=0> N;
  int<lower=0> M;
  vector[N] y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 100);
  beta ~ normal(0, 100);
  sigma ~ normal(0, 1);
  y ~ normal_id_glm(x, alpha, beta, sigma);
}
";

# ╔═╡ 115f13cb-f0c3-4c15-96b2-dc54ca3bac51
begin
	m_lin = StanModel("linear_glm", stan_linear_glm)
	yr = Float64.(kilpis.year)
	ky = kilpis[:, "temp.summer"]
	t_unc = @elapsed fit_unc = stan(m_lin, Sample(); data = (N = length(ky), M = 1, y = ky, x = reshape(yr, :, 1)), seed = 3)
	t_cen = @elapsed fit_cen = stan(m_lin, Sample(); data = (N = length(ky), M = 1, y = ky, x = reshape(yr .- mean(yr), :, 1)), seed = 3)
	vcat(insertcols!(diagnostics(fit_unc, ["alpha", "beta.1"]), 1, :x => "year"),
		insertcols!(diagnostics(fit_cen, ["alpha", "beta.1"]), 1, :x => "centered year"))
end

# ╔═╡ fe6d19e0-bbc5-455f-a87b-473ad62f7a93
(seconds_uncentered = t_unc, seconds_centered = t_cen,
 cor_uncentered = cor(posterior_df(fit_unc).alpha, posterior_df(fit_unc)[:, "beta.1"]),
 cor_centered = cor(posterior_df(fit_cen).alpha, posterior_df(fit_cen)[:, "beta.1"]))

# ╔═╡ c42855c7-f5c8-4685-8d89-4981f829e4bf
md" #### Figure 12.7: the correlation of intercept and slope with the year uncentered."

# ╔═╡ 903c3e38-5091-4b3f-b4df-8bfd64c2d121
let
	p = posterior_df(fit_unc)
	f = Figure(; size = (500, 400))
	scatter!(Axis(f[1, 1]; xlabel = "alpha", ylabel = "beta[1]"), p.alpha, p[:, "beta.1"]; markersize = 3)
	f
end

# ╔═╡ cb54e5a2-1f30-4472-9381-1b51c72a3d0e
md" ### Multimodal posterior: a ``t_4`` model for a mixture of two normals."

# ╔═╡ bbfc735c-599e-477a-9437-a0681b257a51
stan_t4 = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  mu ~ normal(0, 100);
  y ~ student_t(4, mu, 1);
}
";

# ╔═╡ d9edf7e8-dace-42c7-8854-6f3296194c76
begin
	m_t4 = StanModel("t4", stan_t4)
	rng_mm = Xoshiro(124)
	z_mm = rand(rng_mm, 100) .< 0.5
	e_mm = randn(rng_mm, 100)
	fit_t5 = stan(m_t4, Sample(); data = (N = 100, y = ifelse.(z_mm, -5, 5) .+ e_mm), seed = 4)
	fit_t3 = stan(m_t4, Sample(); data = (N = 100, y = ifelse.(z_mm, -3, 3) .+ e_mm), seed = 4)
	vcat(insertcols!(diagnostics(fit_t5, ["mu"]), 1, :modes => "±5"), insertcols!(diagnostics(fit_t3, ["mu"]), 1, :modes => "±3"))
end

# ╔═╡ e17aad20-8b7e-4e47-b215-88694f447bd8
md"
The scale of the ``t_4`` model is fixed at 1 here (the book's summary lists only ``\mu``); with a free scale the posterior puts ``\mu`` between the clusters with a large scale instead. The book reports for ``\pm 5``: ``\hat{R}`` 1.7, bulk-ESS 6, tail-ESS 163. Each chain lands in one mode; with 4 chains and equal chances, all four land in the same mode with probability ``2 \cdot 0.5^4 = 12.5\%``, and the multimodality would be missed.
"

# ╔═╡ 0dbc13b8-6737-483e-a71b-0227d8272cce
md" #### Figures 12.8 and 12.9: histograms, traceplots and rank ECDF differences."

# ╔═╡ 529892e5-80dd-4289-aba1-e17364656935
function rank_ecdf_difference!(ax, x; prob = 0.95)
	n, m = size(x)
	r = reshape(tiedrank(vec(x)), n, m) ./ (n * m)
	zs = range(0, 1; length = 201)
	z, lo, hi = pit_ecdf_band(n; prob, K = 50)
	band!(ax, z, lo .- z, hi .- z; color = (:grey, 0.3))
	for c in 1:m
		e = [mean(r[:, c] .<= q) for q in zs]
		lines!(ax, zs, e .- zs; label = "chain $c")
	end
	ax
end;

# ╔═╡ 61a47154-f7e4-4f3a-ae85-d714e44ed3b0
let
	f = Figure(; size = (1100, 650))
	for (i, (label, fit)) in enumerate([("modes at ±5", fit_t5), ("modes at ±3", fit_t3)])
		x = draws_matrix(fit, "mu")
		hist!(Axis(f[i, 1]; xlabel = "mu", title = label), vec(x); bins = 60)
		ax = Axis(f[i, 2]; xlabel = "Iteration", ylabel = "mu")
		for c in 1:size(x, 2); lines!(ax, x[:, c]; linewidth = 0.5); end
		rank_ecdf_difference!(Axis(f[i, 3]; xlabel = "Fractional rank", ylabel = "ECDF difference"), x)
	end
	f
end

# ╔═╡ 8e52e7c9-bdbb-4409-a624-2863496481b0
md"
The band is the 95% simultaneous band for the ECDF of independent uniform draws (`pit_ecdf_band`), a slight simplification of the band of Säilynoja, Bürkner and Vehtari (2022) for ranks across chains.
"

# ╔═╡ 8b367e78-5c5b-4373-92d3-55f1863a4001
md" ### Difficulties from distant initial values: Poisson regression with large predictor values."

# ╔═╡ 587b6062-2698-426b-8b07-d30a6e39aa59
stan_poisson_glm = "
data {
  int<lower=0> N;
  array[N] int<lower=0> y;
  matrix[N, 1] x;
}
parameters {
  real alpha;
  vector[1] beta;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ poisson_log_glm(x, alpha, beta);
}
";

# ╔═╡ c2b9f020-85bf-4f5f-a4e2-7184ccd0df9b
begin
	m_pois = StanModel("poisson_glm", stan_poisson_glm)
	rng_p = Xoshiro(125)
	x_p = 3000 .* rand(rng_p, 100) .- 1000
	y_p = rand.(rng_p, Poisson.(exp.(1 .+ 0.0005 .* x_p)))
	pois_data = (N = 100, y = y_p, x = reshape(x_p, :, 1))
	fit_p_default = stan(m_pois, Sample(); data = pois_data, seed = 6, throw_on_error = false)
	fit_p_small = stan(m_pois, Sample(); data = pois_data, seed = 6, init = 0.001)
	fit_p_scaled = stan(m_pois, Sample(); data = merge(pois_data, (x = reshape(x_p ./ 1000, :, 1),)), seed = 6)
	vcat(insertcols!(diagnostics(fit_p_default, ["alpha", "beta.1"]), 1, :run => "default inits"),
		insertcols!(diagnostics(fit_p_small, ["alpha", "beta.1"]), 1, :run => "init = 0.001"),
		insertcols!(diagnostics(fit_p_scaled, ["alpha", "beta.1"]), 1, :run => "x / 1000"))
end

# ╔═╡ ab107ffa-fc99-4c19-ad53-d48b9230639f
md"
With ``x`` up to 2000, an initial ``\beta`` above about 0.35 or below about -0.7 makes ``\exp(\alpha + \beta x)`` overflow, and Stan rejects the initial value; chains that start where the density is finite but tiny can still stall. The book shows two of four chains stuck at their initial values. Whether that happens depends on the draws of the initial values; in this run it does, with ``\hat{R}`` around 2. Drawing initial values from (-0.001, 0.001) or scaling ``x`` fixes it in any case. The per-chain means of ``\beta`` in the default run:
"

# ╔═╡ 4320c804-07fa-4fe0-abe3-8fcfbe3fc545
vec(mean(draws_matrix(fit_p_default, "beta.1"); dims = 1))

# ╔═╡ b072e5f1-11b1-41bb-bd80-f2dc672d63ed
md" #### Figure 12.10: the data."

# ╔═╡ 2eb72200-a282-48f2-920b-55339201e1f9
let
	f = Figure(; size = (600, 330))
	scatter!(Axis(f[1, 1]; xlabel = "x", ylabel = "y"), x_p, y_p; color = :black, markersize = 6)
	f
end

# ╔═╡ a5a68acd-d708-4383-93df-e1edee21fe95
md" ### Varying curvature: Cauchy priors and separation."

# ╔═╡ 763298cd-db82-4e6a-b9a7-4ce9ced54b44
stan_logit_cauchy = "
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
}
model {
  alpha ~ cauchy(0, 10);
  beta ~ cauchy(0, 10);
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
";

# ╔═╡ d4ddc6a8-77ea-4a90-abe1-e728f93c99da
begin
	fit_cauchy = stan(StanModel("logit_cauchy", stan_logit_cauchy), Sample(); data = sep_data, seed = 7)
	diagnostics(fit_cauchy, ["alpha", "beta.1"])
end

# ╔═╡ 97341039-8fbc-4b9a-93ce-422a36062577
md" #### Figure 12.11: draws of the thick-tailed posterior and their rank ECDF differences."

# ╔═╡ e5dcc381-065f-4d30-be93-06dcb48d4adc
let
	p = DataFrame(fit_cauchy)
	f = Figure(; size = (1000, 380))
	scatter!(Axis(f[1, 1]; xlabel = "alpha", ylabel = "beta"), p.alpha, p[:, "beta.1"]; markersize = 3)
	rank_ecdf_difference!(Axis(f[1, 2]; xlabel = "Fractional rank of alpha", ylabel = "ECDF difference"), draws_matrix(fit_cauchy, "alpha"))
	f
end

# ╔═╡ 795371bb-06ca-4830-80d8-1ac369246198
md" ### The funnel: a hierarchical model for the Kilpisjärvi monthly temperatures."

# ╔═╡ ba3f3122-c1bc-45d0-841f-112bd453035e
md"
Each year is a group with three observations (June, July, August). The book uses 71 years; our data have the 62 years 1952-2013.
"

# ╔═╡ d13c1085-feba-4c0b-8ec0-241cbdfc9aca
begin
	months = ["temp.june", "temp.july", "temp.august"]
	K = nrow(kilpis)
	funnel_data = (N = 3K, K = K, x = repeat(1:K; inner = 3), y = vec(permutedims(Matrix(kilpis[:, months]))))
end;

# ╔═╡ 835a6c28-84d4-41a8-981f-be6abed6f182
stan_hier_centered = "
data {
  int<lower=0> N;
  int<lower=0> K;
  array[N] int<lower=1, upper=K> x;
  vector[N] y;
}
parameters {
  real mu0;
  real<lower=0> sigma0;
  vector[K] mu;
  real<lower=0> sigma;
}
model {
  mu0 ~ normal(10, 10);
  sigma0 ~ normal(0, 10);
  mu ~ normal(mu0, sigma0);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu[x], sigma);
}
";

# ╔═╡ aaaca0ce-7a28-4477-949d-5fc240ce899e
stan_hier_noncentered = "
data {
  int<lower=0> N;
  int<lower=0> K;
  array[N] int<lower=1, upper=K> x;
  vector[N] y;
}
parameters {
  real mu0;
  real<lower=0> sigma0;
  vector[K] z;
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] mu = mu0 + sigma0 * z;
}
model {
  mu0 ~ normal(10, 10);
  sigma0 ~ normal(0, 10);
  z ~ normal(0, 1);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu[x], sigma);
}
";

# ╔═╡ 79c83138-3239-4568-84dd-db25b08b1446
begin
	m_hc = StanModel("hier_centered", stan_hier_centered)
	fit_fc = stan(m_hc, Sample(); data = funnel_data, seed = 8)
	fit_fd = stan(m_hc, Sample(; delta = 0.99); data = funnel_data, seed = 8)
	fit_fn = stan(StanModel("hier_noncentered", stan_hier_noncentered), Sample(); data = funnel_data, seed = 8)
	vcat(insertcols!(diagnostics(fit_fc, ["sigma0"]), 1, :run => "centered"),
		insertcols!(diagnostics(fit_fd, ["sigma0"]), 1, :run => "centered, adapt_delta = 0.99"),
		insertcols!(diagnostics(fit_fn, ["sigma0"]), 1, :run => "noncentered"))
end

# ╔═╡ 3dada867-fcbc-417e-a825-0f17e888328c
md"
The book reports ``\hat{R}`` 1.17, 1.13 and 1.00, bulk-ESS 19, 28 and 1382 for the three runs, and 10% divergent transitions for the first. How badly the centered runs fail varies from run to run (and our data have fewer years); here the bulk-ESS of the centered runs is still an order of magnitude below that of the noncentered one, and the scatterplots show the chains not reaching the neck of the funnel.
"

# ╔═╡ adf3e069-9963-49e2-862a-6128341a99b3
md" #### Figure 12.12: draws of ``\mu_1`` and ``\log \sigma_0``, divergent transitions in red."

# ╔═╡ 435391b9-1ad4-4e03-a407-ecef5e7e85e6
let
	f = Figure(; size = (1100, 380))
	for (j, (label, fit)) in enumerate([("Centered", fit_fc), ("Centered, higher adapt_delta", fit_fd), ("Noncentered", fit_fn)])
		p = DataFrame(fit)
		ax = Axis(f[1, j]; title = label, xlabel = "μ₁", ylabel = j == 1 ? "log σ₀" : "")
		ok = p.divergent__ .== 0
		scatter!(ax, p[ok, "mu.1"], log.(p.sigma0[ok]); markersize = 3, color = (:steelblue, 0.5))
		scatter!(ax, p[.!ok, "mu.1"], log.(p.sigma0[.!ok]); markersize = 7, color = :red, marker = :diamond)
		ylims!(ax, -9, 1)
	end
	f
end

# ╔═╡ 4aba6c2d-43de-41fa-b68b-ef7b89a13e90
md" ### A scale parameter that is not constrained to be positive."

# ╔═╡ 3cf99ac0-fe87-4ab3-9e97-e260aaa10269
stan_sigma_unconstrained = "
data {
  int<lower=0> N;
  vector[N] y;
  matrix[N, 1] x;
}
parameters {
  real alpha;
  vector[1] beta;
  real sigma;
}
model {
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  sigma ~ normal(0, 1);
  y ~ normal_id_glm(x, alpha, beta, sigma);
}
";

# ╔═╡ eed48616-c37e-4cd1-9379-1d25a4750c1b
begin
	rng_s = Xoshiro(126)
	sig_data = (N = 8, y = 0.1 .* randn(rng_s, 8), x = reshape(randn(rng_s, 8), :, 1))
	fit_sig_bad = stan(StanModel("sigma_unconstrained", stan_sigma_unconstrained), Sample(); data = sig_data, seed = 9)
	fit_sig_ok = stan(StanModel("sigma_constrained", replace(stan_sigma_unconstrained, "real sigma;" => "real<lower=0> sigma;")),
		Sample(); data = sig_data, seed = 9)
	vcat(insertcols!(diagnostics(fit_sig_bad, ["sigma"]), 1, :sigma => "unconstrained"),
		insertcols!(diagnostics(fit_sig_ok, ["sigma"]), 1, :sigma => "<lower=0>"))
end

# ╔═╡ 4e71c39b-39ae-45af-a77f-da42b2664d89
stanc_warnings(stan_sigma_unconstrained) |> Base.Text

# ╔═╡ 651ae170-baf1-4ea4-8101-98667da7faae
md"
Without the constraint the sampler keeps proposing negative scales, which are rejected (the console of the run is full of informational messages about this).
"

# ╔═╡ b9e42134-71f2-49ea-8821-e96565ef10ce
md" ### High dimensions: random-walk Metropolis."

# ╔═╡ 05052757-1a85-45ac-9b9b-deed3e5dbabc
md"
For a ``d``-dimensional unit normal with jumps ``\text{normal}(0, (2.4/\sqrt{d})^2 I)`` the efficiency of Metropolis is about ``0.33/d``. A quick check with ``d = 10`` and ``d = 50``, 20,000 iterations, ESS of the first coordinate:
"

# ╔═╡ 424519fc-89a6-43c2-9cfd-fddc69aab2b6
let
	rng = Xoshiro(127)
	DataFrame(map([10, 50]) do d
		θ = zeros(d); s = 2.4 / sqrt(d)
		n = 20_000
		draws = zeros(n)
		for t in 1:n
			p = θ .+ s .* randn(rng, d)
			if log(rand(rng)) < (sum(abs2, θ) - sum(abs2, p)) / 2
				θ = p
			end
			draws[t] = θ[1]
		end
		(d = d, ess_per_iteration = ess_mean(draws[2001:end]) / (n - 2000), theory = 0.33 / d)
	end)
end

# ╔═╡ b3be1ce3-ed51-4292-954f-9b8c9f18980d
md" ### Mixture models: an unbounded likelihood."

# ╔═╡ 4a514fa8-22a9-454a-8bc6-e4542ac10bdd
md"
The log likelihood of a two-component normal mixture as ``\sigma_1 \to 0`` with ``\mu_1`` placed on a data point: it grows without bound.
"

# ╔═╡ ce787770-eb80-4c4e-8e1f-9cef37378358
let
	rng = Xoshiro(128)
	y = randn(rng, 50)
	ll(σ1) = sum(log.(0.5 .* pdf.(Normal(y[1], σ1), y) .+ 0.5 .* pdf.(Normal(0, 1), y)))
	DataFrame(sigma1 = [1, 0.1, 1e-3, 1e-6, 1e-12], log_likelihood = ll.([1, 0.1, 1e-3, 1e-6, 1e-12]))
end

# ╔═╡ Cell order:
# ╠═c23fcd80-6a6e-4a33-860f-0f69ad705d93
# ╠═780201eb-e8ee-403f-b373-a71a6edfb026
# ╠═9390bbbc-3ce5-48b7-9c9e-662d780c284a
# ╟─25f025f5-dfa6-4d62-b874-5733a7f3c997
# ╟─9f288119-1009-4b67-b7d1-264b2ea72ad1
# ╠═27aac758-305d-4065-a8e4-96127aefa1bf
# ╟─b506417c-2a88-45a4-a1d9-388b82943d84
# ╠═4387bec5-910f-4ac8-9f0d-977f0fd9f6bf
# ╟─3f6934d8-18fc-41be-b4c1-16cafb0e2215
# ╠═7f492dcb-666a-4753-86e7-e933766327ad
# ╠═7e0576ba-b79a-4bd3-9a45-b047d14293f4
# ╠═e32cf5b1-240d-4528-ae61-be1e8ecc8838
# ╠═65e5fd77-c831-4a8c-aaf7-9a21aecbe409
# ╠═b276ecfd-e92f-46d3-8b14-e4e6b814f87b
# ╠═d25e574b-3d86-4bdf-aed6-d82124c8c79d
# ╟─6d43e5e6-1cf4-4a79-b444-0cee5fdb625f
# ╠═0549fbda-e83f-4b81-8391-2d3ad5c01309
# ╟─59a304ce-6f61-4d86-8343-aff5e994ef94
# ╠═588edf2c-f244-4eb4-ae34-ea5ba3870614
# ╠═b8b50b1f-e3f8-4072-89e1-bf6060b4f8ce
# ╠═bb0e2e39-2465-4848-b33b-91f787c4e4fb
# ╟─16915496-d3e4-4d30-b0a6-694b91464c3d
# ╠═88634ce5-b7dc-40eb-a3f1-21f5ba1768d2
# ╟─5bb67932-5e08-4644-b90f-29dab52b4d70
# ╠═a16a2e29-719a-4f79-b2c0-7653ad14a3e5
# ╠═023a35b6-c435-4a28-9312-c98ebf958bfe
# ╟─36ec4cb1-40f4-425a-985d-b7e5954d7ce5
# ╠═d946a49b-d2d2-49a1-8870-b9552537d028
# ╟─68074dae-f302-4688-93f4-730e5d92fbc8
# ╠═e0940ab4-64ba-40a8-98e8-8e7520e6ff61
# ╠═c60e2a5e-19d8-4d92-9bb2-119112cb817b
# ╠═115f13cb-f0c3-4c15-96b2-dc54ca3bac51
# ╠═fe6d19e0-bbc5-455f-a87b-473ad62f7a93
# ╟─c42855c7-f5c8-4685-8d89-4981f829e4bf
# ╠═903c3e38-5091-4b3f-b4df-8bfd64c2d121
# ╟─cb54e5a2-1f30-4472-9381-1b51c72a3d0e
# ╠═bbfc735c-599e-477a-9437-a0681b257a51
# ╠═d9edf7e8-dace-42c7-8854-6f3296194c76
# ╟─e17aad20-8b7e-4e47-b215-88694f447bd8
# ╟─0dbc13b8-6737-483e-a71b-0227d8272cce
# ╠═529892e5-80dd-4289-aba1-e17364656935
# ╠═61a47154-f7e4-4f3a-ae85-d714e44ed3b0
# ╟─8e52e7c9-bdbb-4409-a624-2863496481b0
# ╟─8b367e78-5c5b-4373-92d3-55f1863a4001
# ╠═587b6062-2698-426b-8b07-d30a6e39aa59
# ╠═c2b9f020-85bf-4f5f-a4e2-7184ccd0df9b
# ╟─ab107ffa-fc99-4c19-ad53-d48b9230639f
# ╠═4320c804-07fa-4fe0-abe3-8fcfbe3fc545
# ╟─b072e5f1-11b1-41bb-bd80-f2dc672d63ed
# ╠═2eb72200-a282-48f2-920b-55339201e1f9
# ╟─a5a68acd-d708-4383-93df-e1edee21fe95
# ╠═763298cd-db82-4e6a-b9a7-4ce9ced54b44
# ╠═d4ddc6a8-77ea-4a90-abe1-e728f93c99da
# ╟─97341039-8fbc-4b9a-93ce-422a36062577
# ╠═e5dcc381-065f-4d30-be93-06dcb48d4adc
# ╟─795371bb-06ca-4830-80d8-1ac369246198
# ╟─ba3f3122-c1bc-45d0-841f-112bd453035e
# ╠═d13c1085-feba-4c0b-8ec0-241cbdfc9aca
# ╠═835a6c28-84d4-41a8-981f-be6abed6f182
# ╠═aaaca0ce-7a28-4477-949d-5fc240ce899e
# ╠═79c83138-3239-4568-84dd-db25b08b1446
# ╟─3dada867-fcbc-417e-a825-0f17e888328c
# ╟─adf3e069-9963-49e2-862a-6128341a99b3
# ╠═435391b9-1ad4-4e03-a407-ecef5e7e85e6
# ╟─4aba6c2d-43de-41fa-b68b-ef7b89a13e90
# ╠═3cf99ac0-fe87-4ab3-9e97-e260aaa10269
# ╠═eed48616-c37e-4cd1-9379-1d25a4750c1b
# ╠═4e71c39b-39ae-45af-a77f-da42b2664d89
# ╟─651ae170-baf1-4ea4-8101-98667da7faae
# ╟─b9e42134-71f2-49ea-8821-e96565ef10ce
# ╟─05052757-1a85-45ac-9b9b-deed3e5dbabc
# ╠═424519fc-89a6-43c2-9cfd-fddc69aab2b6
# ╟─b3be1ce3-ed51-4292-954f-9b8c9f18980d
# ╟─4a514fa8-22a9-454a-8bc6-e4542ac10bdd
# ╠═ce787770-eb80-4c4e-8e1f-9cef37378358
