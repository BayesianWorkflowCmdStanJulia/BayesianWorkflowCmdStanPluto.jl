### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ f1072bba-4391-4f51-a29c-b8ee2a1e669e
using Pkg

# ╔═╡ eda2db93-cc0a-42d7-b842-3bd2c4275db2
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 3813522a-7c8b-401e-9409-7699d82544d0
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ fad8ba21-56a8-4b37-8838-1ee453f173a0
md" ## Chapter 14.3 - Simulation-based calibration checking: incorporating calibration checking into workflow."

# ╔═╡ 99eca802-dd42-4982-b2bf-96cacd7e0858
md" ##### Set page layout for notebook."

# ╔═╡ 8f5ad402-afc9-42fb-a220-9c0c1993661c
notebook_layout()

# ╔═╡ 63a70f77-7073-4874-a655-b4740bd6c9b2
md"""
Section 14.3 of the book has no code; this notebook illustrates its points: wide priors produce extreme simulated datasets (a logistic regression with normal(0, 100) priors) and a rejection step for them, SBC as a test that a Stan program matches its generator, and posterior SBC for the bioassay model, which can detect an approximate inference algorithm that is not coherent with Bayesian updating.
"""

# ╔═╡ ee67233c-5b6e-4936-98f9-b233d49a3f2b
M = 99;

# ╔═╡ 0f14e5c6-7f90-470f-a255-f0bb03d3b9c6
md" ### Wide priors and extreme simulated data."

# ╔═╡ 340450c6-936b-43dd-a4a1-475ee14b1c09
md"
``\Pr(y_i = 1) = \text{logit}^{-1}(a + b x_i)`` with ``x_i`` evenly spaced in ``[-2, 2]``, ``n = 50``. Fraction of prior predictive datasets that are all 0's or all 1's, and fraction with fewer than 5 of either outcome, for normal(0, ``s``) priors on ``a`` and ``b``:
"

# ╔═╡ cc7751b0-0d36-40f8-a4ec-f0545417b770
begin
	x_lr = collect(range(-2, 2; length = 50))
	function gen_lr(rng, s)
		a, b = s * randn(rng), s * randn(rng)
		y = Int.(rand(rng, 50) .< logistic.(a .+ b .* x_lr))
		((a = a, b = b), (N = 50, x = x_lr, y = y, s = Float64(s)))
	end
	let rng = Xoshiro(144)
		DataFrame(map([1, 2.5, 10, 100]) do s
			ys = [gen_lr(rng, s)[2].y for _ in 1:4000]
			(prior_scale = s, all_same = mean(y -> all(==(y[1]), y), ys), fewer_than_5_of_one_outcome = mean(y -> min(sum(y), 50 - sum(y)) < 5, ys))
		end)
	end
end

# ╔═╡ cf2f8284-7096-4b36-a561-54d37518b9b2
md"
With normal(0, 100) priors, nearly every simulated dataset is separated or almost separated. SBC with these priors checks computation on data we will never see. A rejection step that discards datasets with fewer than 5 of either outcome depends only on the data, so it does not change the correct posterior of the datasets that are kept:
"

# ╔═╡ 9351d5db-6422-4d79-b343-569652b79ae9
stan_logit_s = "
data {
  int<lower=0> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
  real<lower=0> s;
}
parameters {
  real a;
  real b;
}
model {
  a ~ normal(0, s);
  b ~ normal(0, s);
  y ~ bernoulli_logit(a + b * x);
}
";

# ╔═╡ e67c574f-00b9-4532-91d6-6aa2d7e18f76
begin
	m_lr = StanModel("logit_s_14", stan_logit_s)
	function gen_lr_rejection(rng, s)
		while true
			r = gen_lr(rng, s)
			y = r[2].y
			min(sum(y), 50 - sum(y)) >= 5 && return r
		end
	end
	sbc_wide = sbc_run(m_lr, rng -> gen_lr(rng, 100), 200; vars = ["a", "b"], M, sampler = Sample(; num_samples = 250), ntasks = 5, seed = 3)
	sbc_rej = sbc_run(m_lr, rng -> gen_lr_rejection(rng, 100), 200; vars = ["a", "b"], M, sampler = Sample(; num_samples = 250), ntasks = 5, seed = 4)
	DataFrame(run = ["no rejection", "rejection step"],
		median_abs_b = [median(abs.(sbc_wide.truth[sbc_wide.variable .== "b"])), median(abs.(sbc_rej.truth[sbc_rej.variable .== "b"]))],
		fits_with_divergences = [mean(sbc_wide.divergent[sbc_wide.variable .== "b"] .> 0), mean(sbc_rej.divergent[sbc_rej.variable .== "b"] .> 0)],
		fits_with_rhat_above_1_01 = [mean(sbc_wide.max_rhat[sbc_wide.variable .== "b"] .> 1.01), mean(sbc_rej.max_rhat[sbc_rej.variable .== "b"] .> 1.01)],
		gamma_b = [sbc_gamma(sbc_wide.rank[sbc_wide.variable .== "b"], M), sbc_gamma(sbc_rej.rank[sbc_rej.variable .== "b"], M)])
end

# ╔═╡ 97f367cc-2902-4064-9c64-07d38ec88230
let
	f1 = sbc_plot(sbc_wide; M, title = "normal(0, 100) priors, no rejection")
	f2 = sbc_plot(sbc_rej; M, title = "normal(0, 100) priors, datasets with fewer than 5 of either outcome rejected")
	f = Figure(; size = (700, 620))
	for (i, (r, t)) in enumerate([(sbc_wide, "no rejection"), (sbc_rej, "with rejection step")]), (j, v) in enumerate(["a", "b"])
		rr = r.rank[r.variable .== v]
		z, lo, hi = sbc_ecdf_band(length(rr), M)
		e = [count(<(k), rr) for k in 1:M] ./ length(rr)
		ax = Axis(f[i, j]; title = "$v, $t", xlabel = "fractional rank", ylabel = "ECDF − uniform")
		band!(ax, z, lo .- z, hi .- z; color = (:steelblue, 0.25)); hlines!(ax, 0; color = :grey)
		lines!(ax, z, e .- z; color = :black)
	end
	f
end

# ╔═╡ 8e9c540e-cf2c-40f8-896b-d82df19131f1
md"
Both pass the uniformity check with 200 simulations, and both have sampling problems in most fits (divergences in 81% and 77%, ``\hat{R}`` above 1.01 in 95% or more): normal(0, 100) priors leave a posterior with long tails even when the data are not separated. The rejection step removes the datasets that are useless for the applied question, but it does not fix the prior, which is the real problem here.
"

# ╔═╡ 8ce76621-771c-49f6-87c0-a55e6fae888a
md" ### SBC as software testing."

# ╔═╡ 99b1ce6e-e5c2-4ced-b440-83c53836404b
md"
A Stan program with a common mistake: the generator (the intended model) has ``y \sim \text{normal}(\mu, \sigma)``, but the Stan program treats ``\sigma`` as a variance, `y ~ normal(mu, sqrt(sigma))`. Every single fit runs without problems and looks plausible; SBC shows the mismatch:
"

# ╔═╡ e605394a-8628-4d2c-a637-0edc72df1eb4
stan_normal_bug = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 2);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu, sqrt(sigma));
}
";

# ╔═╡ fd33f921-2882-46e0-b121-df091db4684c
begin
	gen_normal(rng; N = 10) = (μ = 2randn(rng); σ = exp(0.5randn(rng)); ((mu = μ, sigma = σ), (N = N, y = μ .+ σ .* randn(rng, N))))
	sbc_bug = sbc_run(StanModel("normal_bug_14", stan_normal_bug), gen_normal, 500; vars = ["mu", "sigma"], M,
		sampler = Sample(; num_samples = 250), ntasks = 5, seed = 5)
	sbc_plot(sbc_bug; M, kind = :hist, title = "Stan program uses σ as a variance")
end

# ╔═╡ 418ae2f7-39a7-46c1-af21-a0b9a2af6647
(gamma_mu = sbc_gamma(sbc_bug.rank[sbc_bug.variable .== "mu"], M), gamma_sigma = sbc_gamma(sbc_bug.rank[sbc_bug.variable .== "sigma"], M),
 threshold_95 = sbc_gamma_threshold(500, M), divergent_fits = sum(sbc_bug.divergent .> 0) ÷ 2)

# ╔═╡ 2ab0a323-a899-4de2-aa6b-90a84e599f0a
md" ### Posterior SBC for the bioassay model."

# ╔═╡ 062d7045-6b27-4e73-b343-e4b3074eb38d
md"
Posterior SBC (Säilynoja, Schmitt, et al. 2026) draws the parameters from the posterior given the real data, simulates new data, and fits the model to the real and the new data together. The ranks are uniform if the inference algorithm is coherent with Bayesian updating. NUTS against mean-field ADVI, for the bioassay data with normal(0, 5) priors and ``b > 0``:
"

# ╔═╡ a63611ab-05ce-4a36-ac79-4e06c6c97529
stan_bio = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
  real<lower=0> sigma0;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(0, sigma0);
  b ~ normal(0, sigma0);
  y ~ binomial_logit(N, a + b * x);
}
";

# ╔═╡ 5cff68a8-6492-45b2-9d3c-18336429b702
begin
	bioassay = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	m_bio = StanModel("bio_sbc_14", stan_bio)
	bio_data = (J = nrow(bioassay), x = bioassay.dose, N = bioassay.batch_size, y = bioassay.deaths, sigma0 = 5.0)
	post_bio = posterior_df(stan(m_bio, Sample(; num_samples = 2500); data = bio_data, seed = 6))
	function gen_post_sbc(rng)
		s = rand(rng, 1:nrow(post_bio))
		a, b = post_bio.a[s], post_bio.b[s]
		y_new = rand.(rng, Binomial.(bio_data.N, logistic.(a .+ b .* bio_data.x)))
		((a = a, b = b), merge(bio_data, (J = 2bio_data.J, x = [bio_data.x; bio_data.x], N = [bio_data.N; bio_data.N], y = [bio_data.y; y_new])))
	end
	psbc_nuts = sbc_run(m_bio, gen_post_sbc, 300; vars = ["a", "b"], M, sampler = Sample(; num_samples = 250), ntasks = 5, seed = 7)
	psbc_advi = sbc_run(m_bio, gen_post_sbc, 300; vars = ["a", "b"], M, sampler = Variational(; output_samples = 1000), ntasks = 5, seed = 7)
	psbc = vcat(transform(psbc_nuts, :variable => ByRow(v -> "NUTS: " * v) => :variable),
		transform(psbc_advi, :variable => ByRow(v -> "ADVI mean-field: " * v) => :variable))
	sbc_plot(psbc; M, ncols = 2, title = "Posterior SBC, bioassay model")
end

# ╔═╡ 6a68f4c6-9d4a-4c34-ae78-5d2bfb21ba2d
DataFrame([(variable = v, gamma = sbc_gamma(psbc.rank[psbc.variable .== v], M)) for v in unique(psbc.variable)])

# ╔═╡ 2673c7b6-db16-4dc1-817a-c734f9b392d6
md"
NUTS passes. Mean-field ADVI ignores the correlation of ``a`` and ``b`` and the skewness of their posterior, and the ranks show it.
"

# ╔═╡ Cell order:
# ╠═f1072bba-4391-4f51-a29c-b8ee2a1e669e
# ╠═eda2db93-cc0a-42d7-b842-3bd2c4275db2
# ╠═3813522a-7c8b-401e-9409-7699d82544d0
# ╟─fad8ba21-56a8-4b37-8838-1ee453f173a0
# ╟─99eca802-dd42-4982-b2bf-96cacd7e0858
# ╠═8f5ad402-afc9-42fb-a220-9c0c1993661c
# ╟─63a70f77-7073-4874-a655-b4740bd6c9b2
# ╠═ee67233c-5b6e-4936-98f9-b233d49a3f2b
# ╟─0f14e5c6-7f90-470f-a255-f0bb03d3b9c6
# ╟─340450c6-936b-43dd-a4a1-475ee14b1c09
# ╠═cc7751b0-0d36-40f8-a4ec-f0545417b770
# ╟─cf2f8284-7096-4b36-a561-54d37518b9b2
# ╠═9351d5db-6422-4d79-b343-569652b79ae9
# ╠═e67c574f-00b9-4532-91d6-6aa2d7e18f76
# ╠═97f367cc-2902-4064-9c64-07d38ec88230
# ╟─8e9c540e-cf2c-40f8-896b-d82df19131f1
# ╟─8ce76621-771c-49f6-87c0-a55e6fae888a
# ╟─99b1ce6e-e5c2-4ced-b440-83c53836404b
# ╠═e605394a-8628-4d2c-a637-0edc72df1eb4
# ╠═fd33f921-2882-46e0-b121-df091db4684c
# ╠═418ae2f7-39a7-46c1-af21-a0b9a2af6647
# ╟─2ab0a323-a899-4de2-aa6b-90a84e599f0a
# ╟─062d7045-6b27-4e73-b343-e4b3074eb38d
# ╠═a63611ab-05ce-4a36-ac79-4e06c6c97529
# ╠═5cff68a8-6492-45b2-9d3c-18336429b702
# ╠═6a68f4c6-9d4a-4c34-ae78-5d2bfb21ba2d
# ╟─2673c7b6-db16-4dc1-817a-c734f9b392d6
