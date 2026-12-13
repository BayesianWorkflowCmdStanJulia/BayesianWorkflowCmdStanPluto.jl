### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b99f1a75-aa46-4201-b0c6-55d7295a6e6c
using Pkg

# ╔═╡ 5fee86f6-f127-4857-9967-bb3907087959
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 86c85030-d965-4e28-a162-627728a1cc5d
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, data and CmdStan.jl
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ d8f43d54-fec3-4552-8a8c-7aa92abf6d89
md" ## Chapter 12.3 - Diagnosing and fixing problems with fitting: failure modes and steps forward."

# ╔═╡ df4a032f-fcf8-4558-9e3c-237943c64365
md" ##### Set page layout for notebook."

# ╔═╡ 44530abd-ee8a-449b-883c-4005b15959e3
notebook_layout()

# ╔═╡ 3cf37bbc-0659-424b-bf5b-5772a33fcef8
md"""
Section 12.3 of the book: simple examples of common computational failures, how the diagnostics reveal them, and how to fix them. The data are simulated here, as the book does not give them; the pedantic warnings come from `stanc_warnings` (stanc's `--warn-pedantic`).
"""

# ╔═╡ f9f0392f-2229-4d50-8967-9b7a4388c459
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

# ╔═╡ 0f44dcc3-3c14-477d-a2f8-98a9765c916c
md" ### Improper posterior: logistic regression with separation."

# ╔═╡ 3cf6adfc-eb18-4079-af6f-6d7ef8aabf47
begin
	x_sep = collect(range(-1, 1; length = 10))
	y_sep = Int.(x_sep .> 0)
	sep_data = (N = 10, M = 1, y = y_sep, x = reshape(x_sep, :, 1))
end;

# ╔═╡ a43833a1-115b-4652-8c01-d4ec9a8e1e05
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

# ╔═╡ 418dba02-8b47-42a3-8ac6-f2e1c9b4fe0d
begin
	# with an improper posterior a chain can fail (it does on Linux), so keep the result anyway
	fit_noprior = stan(StanModel("logit_noprior", stan_logit_noprior), Sample(); data = sep_data, seed = 1,
		throw_on_error = false)
	(cmdstan_success = success(fit_noprior), diagnostics = diagnostics(fit_noprior, ["alpha", "beta.1"]))
end

# ╔═╡ 729ec38f-122e-43d2-a664-f1069c9e906c
stanc_warnings(stan_logit_noprior) |> Base.Text

# ╔═╡ 0e7a3a15-6820-4be8-a88e-74d5e54cf4cc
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

# ╔═╡ d00b1550-c5b8-4ec9-9432-2f56cb597d9b
begin
	m_logit_prior = StanModel("logit_prior", stan_logit_prior)
	fit_prior = stan(m_logit_prior, Sample(); data = sep_data, seed = 1)
	diagnostics(fit_prior, ["alpha", "beta.1"])
end

# ╔═╡ 98203f76-39a8-47a0-91c6-588108eab777
md" #### Figure 12.4: the data, and the draws of the improper and of the proper posterior."

# ╔═╡ 2775870f-3bb2-4fa5-81cf-f484831889ef
let
	f = Figure(; size = (1100, 360))
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "y"); scatter!(ax, x_sep, y_sep; color = :black)
	for (j, (label, fit)) in enumerate([("no prior (improper)", fit_noprior), ("normal(0, 10) priors", fit_prior)])
		p = DataFrame(fit)
		ax = Axis(f[1, j + 1]; title = label, xlabel = "alpha", ylabel = "beta")
		scatter!(ax, p.alpha, p[:, "beta.1"]; color = p.chain, colormap = :tab10, colorrange = (1, 10), markersize = 3)
	end
	f
end

# ╔═╡ 730619e7-6f19-402b-b464-628ce2a38615
md" ### An unused parameter."

# ╔═╡ 59b899c6-b431-4d02-9c0e-dab53610167d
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

# ╔═╡ fa6cc26b-ecac-4859-a2d6-33ba8d6a5e4d
begin
	fit_gamma = stan(StanModel("logit_gamma", stan_logit_gamma), Sample(); data = sep_data, seed = 1)
	diagnostics(fit_gamma, ["alpha", "beta.1", "gamma"])
end

# ╔═╡ 26fa7da4-081a-4385-9a2d-365832ce7768
stanc_warnings(stan_logit_gamma) |> Base.Text

# ╔═╡ d62becc3-5ea8-4a3d-b219-62b0b45ab6c6
md" #### Figure 12.5: traceplots of the unused parameter drifting to infinity."

# ╔═╡ 01a7335f-1189-4841-bbaf-3408149555b1
let
	x = draws_matrix(fit_gamma, "gamma")
	f = Figure(; size = (900, 300))
	ax = Axis(f[1, 1]; xlabel = "Iteration", ylabel = "gamma")
	for c in 1:size(x, 2); lines!(ax, x[:, c]; label = "chain $c"); end
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 00c43e1f-70fb-4041-a053-4303eebe6ee8
md" ### Competing parameters: a constant column in the predictor matrix."

# ╔═╡ ed2af1d3-064b-4919-9ec9-ea4e551335d2
begin
	rng_sep = Xoshiro(123)
	x_c = randn(rng_sep, 100)
	y_c = Int.(rand(rng_sep, 100) .< logistic.(0.5 .+ x_c))
	t_one = @elapsed fit_one = stan(m_logit_prior, Sample(); data = (N = 100, M = 1, y = y_c, x = reshape(x_c, :, 1)), seed = 2)
	t_two = @elapsed fit_two = stan(m_logit_prior, Sample(); data = (N = 100, M = 2, y = y_c, x = hcat(ones(100), x_c)), seed = 2)
	(seconds_without = t_one, seconds_with_constant_column = t_two,
	 cor_alpha_beta1 = cor(posterior_df(fit_two).alpha, posterior_df(fit_two)[:, "beta.1"]))
end

# ╔═╡ e3c0695f-f5e9-4fff-9e05-4ea313636d2f
diagnostics(fit_two, ["alpha", "beta.1", "beta.2"])

# ╔═╡ 86e4cd55-30f7-4985-972e-848230a3e555
md" #### Figure 12.6: alpha and beta[1] trade off against each other."

# ╔═╡ f2ea3e92-377c-4e0c-8cf8-2c2c844dd78c
let
	p = posterior_df(fit_two)
	f = Figure(; size = (900, 350))
	scatter!(Axis(f[1, 1]; xlabel = "alpha", ylabel = "beta[1]"), p.alpha, p[:, "beta.1"]; markersize = 3)
	scatter!(Axis(f[1, 2]; xlabel = "alpha + beta[1]", ylabel = "beta[2]"), p.alpha .+ p[:, "beta.1"], p[:, "beta.2"]; markersize = 3)
	f
end

# ╔═╡ 23376476-9455-4403-9a09-1936552b3bff
md" ### High posterior correlation: the Kilpisjärvi regression with uncentered year."

# ╔═╡ c4438b02-3cad-4b89-a8d0-43ece3d81f56
kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';');

# ╔═╡ d86b65f9-9d90-4cd6-82a9-ecd04747b78a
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

# ╔═╡ 46909ce7-9a15-4790-aa20-468e99cd4db0
begin
	m_lin = StanModel("linear_glm", stan_linear_glm)
	yr = Float64.(kilpis.year)
	ky = kilpis[:, "temp.summer"]
	t_unc = @elapsed fit_unc = stan(m_lin, Sample(); data = (N = length(ky), M = 1, y = ky, x = reshape(yr, :, 1)), seed = 3)
	t_cen = @elapsed fit_cen = stan(m_lin, Sample(); data = (N = length(ky), M = 1, y = ky, x = reshape(yr .- mean(yr), :, 1)), seed = 3)
	vcat(insertcols!(diagnostics(fit_unc, ["alpha", "beta.1"]), 1, :x => "year"),
		insertcols!(diagnostics(fit_cen, ["alpha", "beta.1"]), 1, :x => "centered year"))
end

# ╔═╡ dfe9ac2c-d0f1-4a67-838a-392ff4dc996d
(seconds_uncentered = t_unc, seconds_centered = t_cen,
 cor_uncentered = cor(posterior_df(fit_unc).alpha, posterior_df(fit_unc)[:, "beta.1"]),
 cor_centered = cor(posterior_df(fit_cen).alpha, posterior_df(fit_cen)[:, "beta.1"]))

# ╔═╡ 57749c94-690d-4497-ae40-e9684f80088a
md" #### Figure 12.7: the correlation of intercept and slope with the year uncentered."

# ╔═╡ e71e2228-fb93-4f8e-a810-5c994fc2aead
let
	p = posterior_df(fit_unc)
	f = Figure(; size = (500, 400))
	scatter!(Axis(f[1, 1]; xlabel = "alpha", ylabel = "beta[1]"), p.alpha, p[:, "beta.1"]; markersize = 3)
	f
end

# ╔═╡ 19027ed1-52df-46da-81f9-c0e2cb67d15f
md" ### Multimodal posterior: a ``t_4`` model for a mixture of two normals."

# ╔═╡ f0e9a7e3-fee8-4d39-a8d3-73a4e0e9df8b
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

# ╔═╡ 372c5d80-f51d-451d-b6ae-7c542db960ec
begin
	m_t4 = StanModel("t4", stan_t4)
	rng_mm = Xoshiro(124)
	z_mm = rand(rng_mm, 100) .< 0.5
	e_mm = randn(rng_mm, 100)
	fit_t5 = stan(m_t4, Sample(); data = (N = 100, y = ifelse.(z_mm, -5, 5) .+ e_mm), seed = 4)
	fit_t3 = stan(m_t4, Sample(); data = (N = 100, y = ifelse.(z_mm, -3, 3) .+ e_mm), seed = 4)
	vcat(insertcols!(diagnostics(fit_t5, ["mu"]), 1, :modes => "±5"), insertcols!(diagnostics(fit_t3, ["mu"]), 1, :modes => "±3"))
end

# ╔═╡ f4b980cf-0244-4e6b-b352-2ef3ad400237
md"
The scale of the ``t_4`` model is fixed at 1 here (the book's summary lists only ``\mu``); with a free scale the posterior puts ``\mu`` between the clusters with a large scale instead. The book reports for ``\pm 5``: ``\hat{R}`` 1.7, bulk-ESS 6, tail-ESS 163. Each chain lands in one mode; with 4 chains and equal chances, all four land in the same mode with probability ``2 \cdot 0.5^4 = 12.5\%``, and the multimodality would be missed.
"

# ╔═╡ 80d5f40e-8957-46d8-926b-b5b8341f5057
md" #### Figures 12.8 and 12.9: histograms, traceplots and rank ECDF differences."

# ╔═╡ d98b58c3-f07c-474a-b302-b9b2e58cd142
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

# ╔═╡ 3872e3d8-67ad-4cf9-8536-cc18c94ec26e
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

# ╔═╡ 5f32db06-53bb-42c2-8eb1-928c9ef0af03
md"
The band is the 95% simultaneous band for the ECDF of independent uniform draws (`pit_ecdf_band`), a slight simplification of the band of Säilynoja, Bürkner and Vehtari (2022) for ranks across chains.
"

# ╔═╡ 437d14f2-54ef-46e5-9b6f-d755c2cf8a93
md" ### Difficulties from distant initial values: Poisson regression with large predictor values."

# ╔═╡ 7ade95d8-1048-4c06-a5d2-4f22cf038e45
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

# ╔═╡ 1365b7aa-b844-42b7-acd9-c5a63f51b6d6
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

# ╔═╡ 6af2050b-6dc7-49b7-bf27-5ac5e01a5d79
md"
With ``x`` up to 2000, an initial ``\beta`` above about 0.35 or below about -0.7 makes ``\exp(\alpha + \beta x)`` overflow, and Stan rejects the initial value; chains that start where the density is finite but tiny can still stall. The book shows two of four chains stuck at their initial values. Whether that happens depends on the draws of the initial values; in this run it does, with ``\hat{R}`` around 2. Drawing initial values from (-0.001, 0.001) or scaling ``x`` fixes it in any case. The per-chain means of ``\beta`` in the default run:
"

# ╔═╡ 94c069ce-f614-4e2a-9e98-5a919d7de2d4
vec(mean(draws_matrix(fit_p_default, "beta.1"); dims = 1))

# ╔═╡ bdf327ee-831f-487c-b3d9-066f84469d81
md" #### Figure 12.10: the data."

# ╔═╡ d72df42e-e9aa-4d3a-9751-f97bc7f7b851
let
	f = Figure(; size = (600, 330))
	scatter!(Axis(f[1, 1]; xlabel = "x", ylabel = "y"), x_p, y_p; color = :black, markersize = 6)
	f
end

# ╔═╡ 1cfa6599-3de2-4d52-9465-3411fde9f76a
md" ### Varying curvature: Cauchy priors and separation."

# ╔═╡ fe0f1f0a-4558-4a4b-be7d-d2c5d166b8d9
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

# ╔═╡ 97617855-8b3a-4512-bced-9e60cb482630
begin
	fit_cauchy = stan(StanModel("logit_cauchy", stan_logit_cauchy), Sample(); data = sep_data, seed = 7)
	diagnostics(fit_cauchy, ["alpha", "beta.1"])
end

# ╔═╡ 5518ab07-a92a-488b-a2ee-9ea06e5b1d8a
md" #### Figure 12.11: draws of the thick-tailed posterior and their rank ECDF differences."

# ╔═╡ 83c5448f-cf80-4312-ace2-869e4ae6161b
let
	p = DataFrame(fit_cauchy)
	f = Figure(; size = (1000, 380))
	scatter!(Axis(f[1, 1]; xlabel = "alpha", ylabel = "beta"), p.alpha, p[:, "beta.1"]; markersize = 3)
	rank_ecdf_difference!(Axis(f[1, 2]; xlabel = "Fractional rank of alpha", ylabel = "ECDF difference"), draws_matrix(fit_cauchy, "alpha"))
	f
end

# ╔═╡ 17533c9b-39c4-49ca-87cd-f8e1ba7f0e66
md" ### The funnel: a hierarchical model for the Kilpisjärvi monthly temperatures."

# ╔═╡ 7da865ae-94da-46f1-85b5-3e7a577effde
md"
Each year is a group with three observations (June, July, August). The book uses 71 years; our data have the 62 years 1952-2013.
"

# ╔═╡ 62d2206d-5107-4559-923e-1fd391530b9e
begin
	months = ["temp.june", "temp.july", "temp.august"]
	K = nrow(kilpis)
	funnel_data = (N = 3K, K = K, x = repeat(1:K; inner = 3), y = vec(permutedims(Matrix(kilpis[:, months]))))
end;

# ╔═╡ c6bbf1d9-09e8-412e-91a7-310c8ed7c542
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

# ╔═╡ c5f1e949-8ab2-4a67-9a58-b8f639d51ba6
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

# ╔═╡ 97e2bd04-b997-4f73-aae2-f759926dfd6b
begin
	m_hc = StanModel("hier_centered", stan_hier_centered)
	fit_fc = stan(m_hc, Sample(); data = funnel_data, seed = 8)
	fit_fd = stan(m_hc, Sample(; delta = 0.99); data = funnel_data, seed = 8)
	fit_fn = stan(StanModel("hier_noncentered", stan_hier_noncentered), Sample(); data = funnel_data, seed = 8)
	vcat(insertcols!(diagnostics(fit_fc, ["sigma0"]), 1, :run => "centered"),
		insertcols!(diagnostics(fit_fd, ["sigma0"]), 1, :run => "centered, adapt_delta = 0.99"),
		insertcols!(diagnostics(fit_fn, ["sigma0"]), 1, :run => "noncentered"))
end

# ╔═╡ 158b2623-ba75-4687-bbdb-17e07ec346de
md"
The book reports ``\hat{R}`` 1.17, 1.13 and 1.00, bulk-ESS 19, 28 and 1382 for the three runs, and 10% divergent transitions for the first. How badly the centered runs fail varies from run to run (and our data have fewer years); here the bulk-ESS of the centered runs is still an order of magnitude below that of the noncentered one, and the scatterplots show the chains not reaching the neck of the funnel.
"

# ╔═╡ 32512371-b363-4e87-b9cb-6d0699f27ae2
md" #### Figure 12.12: draws of ``\mu_1`` and ``\log \sigma_0``, divergent transitions in red."

# ╔═╡ a8d56780-d177-4f9f-aca3-7e5cffc249e3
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

# ╔═╡ ccf0d34d-c3a8-4ffd-8b19-9e5c371f9720
md" ### A scale parameter that is not constrained to be positive."

# ╔═╡ b521fbad-432d-486d-8cd6-b56bbe4924d3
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

# ╔═╡ 04fb348e-6efb-4adf-bfdf-9575b3dbba32
begin
	rng_s = Xoshiro(126)
	sig_data = (N = 8, y = 0.1 .* randn(rng_s, 8), x = reshape(randn(rng_s, 8), :, 1))
	fit_sig_bad = stan(StanModel("sigma_unconstrained", stan_sigma_unconstrained), Sample(); data = sig_data, seed = 9)
	fit_sig_ok = stan(StanModel("sigma_constrained", replace(stan_sigma_unconstrained, "real sigma;" => "real<lower=0> sigma;")),
		Sample(); data = sig_data, seed = 9)
	vcat(insertcols!(diagnostics(fit_sig_bad, ["sigma"]), 1, :sigma => "unconstrained"),
		insertcols!(diagnostics(fit_sig_ok, ["sigma"]), 1, :sigma => "<lower=0>"))
end

# ╔═╡ 74611aaf-d1de-495c-a12f-4c5a5a6cb8a1
stanc_warnings(stan_sigma_unconstrained) |> Base.Text

# ╔═╡ 530196ef-1c19-4135-907d-939dd614a94a
md"
Without the constraint the sampler keeps proposing negative scales, which are rejected (the console of the run is full of informational messages about this).
"

# ╔═╡ 62d713df-0297-4789-a00d-fc787df5f9b2
md" ### High dimensions: random-walk Metropolis."

# ╔═╡ f60671d1-f1a5-4bbf-909c-f622a80ff686
md"
For a ``d``-dimensional unit normal with jumps ``\text{normal}(0, (2.4/\sqrt{d})^2 I)`` the efficiency of Metropolis is about ``0.33/d``. A quick check with ``d = 10`` and ``d = 50``, 20,000 iterations, ESS of the first coordinate:
"

# ╔═╡ b7d34c20-3e0d-4f84-9afe-bf34d1f2c8cf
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

# ╔═╡ 3d2834cc-2610-47c5-a04a-caa2ae5566c8
md" ### Mixture models: an unbounded likelihood."

# ╔═╡ 68e64ac1-0b2b-41a9-beda-31ddcf8e014e
md"
The log likelihood of a two-component normal mixture as ``\sigma_1 \to 0`` with ``\mu_1`` placed on a data point: it grows without bound.
"

# ╔═╡ 6e988927-4a31-403e-bdba-4c822e4f963e
let
	rng = Xoshiro(128)
	y = randn(rng, 50)
	ll(σ1) = sum(log.(0.5 .* pdf.(Normal(y[1], σ1), y) .+ 0.5 .* pdf.(Normal(0, 1), y)))
	DataFrame(sigma1 = [1, 0.1, 1e-3, 1e-6, 1e-12], log_likelihood = ll.([1, 0.1, 1e-3, 1e-6, 1e-12]))
end

# ╔═╡ Cell order:
# ╠═b99f1a75-aa46-4201-b0c6-55d7295a6e6c
# ╠═5fee86f6-f127-4857-9967-bb3907087959
# ╠═86c85030-d965-4e28-a162-627728a1cc5d
# ╟─d8f43d54-fec3-4552-8a8c-7aa92abf6d89
# ╟─df4a032f-fcf8-4558-9e3c-237943c64365
# ╠═44530abd-ee8a-449b-883c-4005b15959e3
# ╟─3cf37bbc-0659-424b-bf5b-5772a33fcef8
# ╠═f9f0392f-2229-4d50-8967-9b7a4388c459
# ╟─0f44dcc3-3c14-477d-a2f8-98a9765c916c
# ╠═3cf6adfc-eb18-4079-af6f-6d7ef8aabf47
# ╠═a43833a1-115b-4652-8c01-d4ec9a8e1e05
# ╠═418dba02-8b47-42a3-8ac6-f2e1c9b4fe0d
# ╠═729ec38f-122e-43d2-a664-f1069c9e906c
# ╠═0e7a3a15-6820-4be8-a88e-74d5e54cf4cc
# ╠═d00b1550-c5b8-4ec9-9432-2f56cb597d9b
# ╟─98203f76-39a8-47a0-91c6-588108eab777
# ╠═2775870f-3bb2-4fa5-81cf-f484831889ef
# ╟─730619e7-6f19-402b-b464-628ce2a38615
# ╠═59b899c6-b431-4d02-9c0e-dab53610167d
# ╠═fa6cc26b-ecac-4859-a2d6-33ba8d6a5e4d
# ╠═26fa7da4-081a-4385-9a2d-365832ce7768
# ╟─d62becc3-5ea8-4a3d-b219-62b0b45ab6c6
# ╠═01a7335f-1189-4841-bbaf-3408149555b1
# ╟─00c43e1f-70fb-4041-a053-4303eebe6ee8
# ╠═ed2af1d3-064b-4919-9ec9-ea4e551335d2
# ╠═e3c0695f-f5e9-4fff-9e05-4ea313636d2f
# ╟─86e4cd55-30f7-4985-972e-848230a3e555
# ╠═f2ea3e92-377c-4e0c-8cf8-2c2c844dd78c
# ╟─23376476-9455-4403-9a09-1936552b3bff
# ╠═c4438b02-3cad-4b89-a8d0-43ece3d81f56
# ╠═d86b65f9-9d90-4cd6-82a9-ecd04747b78a
# ╠═46909ce7-9a15-4790-aa20-468e99cd4db0
# ╠═dfe9ac2c-d0f1-4a67-838a-392ff4dc996d
# ╟─57749c94-690d-4497-ae40-e9684f80088a
# ╠═e71e2228-fb93-4f8e-a810-5c994fc2aead
# ╟─19027ed1-52df-46da-81f9-c0e2cb67d15f
# ╠═f0e9a7e3-fee8-4d39-a8d3-73a4e0e9df8b
# ╠═372c5d80-f51d-451d-b6ae-7c542db960ec
# ╟─f4b980cf-0244-4e6b-b352-2ef3ad400237
# ╟─80d5f40e-8957-46d8-926b-b5b8341f5057
# ╠═d98b58c3-f07c-474a-b302-b9b2e58cd142
# ╠═3872e3d8-67ad-4cf9-8536-cc18c94ec26e
# ╟─5f32db06-53bb-42c2-8eb1-928c9ef0af03
# ╟─437d14f2-54ef-46e5-9b6f-d755c2cf8a93
# ╠═7ade95d8-1048-4c06-a5d2-4f22cf038e45
# ╠═1365b7aa-b844-42b7-acd9-c5a63f51b6d6
# ╟─6af2050b-6dc7-49b7-bf27-5ac5e01a5d79
# ╠═94c069ce-f614-4e2a-9e98-5a919d7de2d4
# ╟─bdf327ee-831f-487c-b3d9-066f84469d81
# ╠═d72df42e-e9aa-4d3a-9751-f97bc7f7b851
# ╟─1cfa6599-3de2-4d52-9465-3411fde9f76a
# ╠═fe0f1f0a-4558-4a4b-be7d-d2c5d166b8d9
# ╠═97617855-8b3a-4512-bced-9e60cb482630
# ╟─5518ab07-a92a-488b-a2ee-9ea06e5b1d8a
# ╠═83c5448f-cf80-4312-ace2-869e4ae6161b
# ╟─17533c9b-39c4-49ca-87cd-f8e1ba7f0e66
# ╟─7da865ae-94da-46f1-85b5-3e7a577effde
# ╠═62d2206d-5107-4559-923e-1fd391530b9e
# ╠═c6bbf1d9-09e8-412e-91a7-310c8ed7c542
# ╠═c5f1e949-8ab2-4a67-9a58-b8f639d51ba6
# ╠═97e2bd04-b997-4f73-aae2-f759926dfd6b
# ╟─158b2623-ba75-4687-bbdb-17e07ec346de
# ╟─32512371-b363-4e87-b9cb-6d0699f27ae2
# ╠═a8d56780-d177-4f9f-aca3-7e5cffc249e3
# ╟─ccf0d34d-c3a8-4ffd-8b19-9e5c371f9720
# ╠═b521fbad-432d-486d-8cd6-b56bbe4924d3
# ╠═04fb348e-6efb-4adf-bfdf-9575b3dbba32
# ╠═74611aaf-d1de-495c-a12f-4c5a5a6cb8a1
# ╟─530196ef-1c19-4135-907d-939dd614a94a
# ╟─62d713df-0297-4789-a00d-fc787df5f9b2
# ╟─f60671d1-f1a5-4bbf-909c-f622a80ff686
# ╠═b7d34c20-3e0d-4f84-9afe-bf34d1f2c8cf
# ╟─3d2834cc-2610-47c5-a04a-caa2ae5566c8
# ╟─68e64ac1-0b2b-41a9-beda-31ddcf8e014e
# ╠═6e988927-4a31-403e-bdba-4c822e4f963e
