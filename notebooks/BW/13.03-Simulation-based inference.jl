### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b66a4909-1f2b-44a7-a902-56b4230c5f2b
using Pkg

# ╔═╡ 38d4254e-728c-4f0e-9a96-94494b721987
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 917791b0-fb98-46e8-a6f2-37e915d15e33
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 587268cb-b4f8-42be-a20c-2d241911c558
md" ## Chapter 13.3 - Approximate algorithms: simulation-based inference."

# ╔═╡ e153b4d0-d777-433b-ad56-5e6e24e44183
md" ##### Set page layout for notebook."

# ╔═╡ cc5dab33-5885-40b3-8dea-80237cb1d169
notebook_layout()

# ╔═╡ e800aeea-2049-4c6d-a37a-2cd1a8ad1203
md"""
Section 13.3 of the book has no code; this notebook illustrates approximate Bayesian computation (ABC) with a rejection sampler, for a model whose exact posterior is available for comparison: ``y_i \sim \text{normal}(\mu, \sigma)``, ``i = 1, \dots, 20``, with ``\mu \sim \text{normal}(0, 10)`` and ``\sigma \sim \text{lognormal}(0, 1)``. ABC only simulates parameter-data pairs; it never evaluates the likelihood.
"""

# ╔═╡ 3981bc55-0305-49bb-acad-640b32314566
begin
	rng_y = Xoshiro(130)
	y_obs = 3 .+ 2 .* randn(rng_y, 20)
	s_obs = [mean(y_obs), std(y_obs)]
end

# ╔═╡ c4c1a697-da5b-4d1d-8694-d899e2967cef
stan_normal = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  sigma ~ lognormal(0, 1);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ 51c09387-771e-4bb2-8b01-a588890c4806
exact = posterior_df(stan(StanModel("normal_13", stan_normal), Sample(; num_samples = 4000); data = (N = 20, y = y_obs), seed = 7));

# ╔═╡ a4604c45-9af1-4771-859d-884b51712de5
md"
ABC rejection: draw ``(\mu, \sigma)`` from the prior, simulate 20 observations, and keep the draw if the summary statistics (mean and sd, which are sufficient here) are within ``\epsilon`` of the observed ones:
"

# ╔═╡ 172be4f0-2173-44c2-b0b9-2d613878d2e9
function abc(ϵ; n_sims = 1_000_000, rng = Xoshiro(131), stats = s -> [mean(s), std(s)], s_obs = s_obs)
	kept = NTuple{2,Float64}[]
	for _ in 1:n_sims
		μ = 10 * randn(rng)
		σ = exp(randn(rng))
		ysim = μ .+ σ .* randn(rng, 20)
		maximum(abs.(stats(ysim) .- s_obs)) < ϵ && push!(kept, (μ, σ))
	end
	(mu = first.(kept), sigma = last.(kept), acceptance = length(kept) / n_sims)
end;

# ╔═╡ c234ce32-91f5-45cb-950d-a754c33d6f2c
abc_runs = Dict(ϵ => abc(ϵ) for ϵ in [2.0, 0.5, 0.1]);

# ╔═╡ 15ddc90a-9ef2-4bf8-a350-5826f8a941e8
DataFrame(vcat([(method = "exact (NUTS)", accepted = nrow(exact), mean_mu = mean(exact.mu), sd_mu = std(exact.mu), mean_sigma = mean(exact.sigma), sd_sigma = std(exact.sigma))],
	[(method = "ABC, ϵ = $ϵ", accepted = length(abc_runs[ϵ].mu), mean_mu = mean(abc_runs[ϵ].mu), sd_mu = std(abc_runs[ϵ].mu),
	  mean_sigma = mean(abc_runs[ϵ].sigma), sd_sigma = std(abc_runs[ϵ].sigma)) for ϵ in [2.0, 0.5, 0.1]]))

# ╔═╡ 97b22459-b1cd-4f2b-9819-7645c4653820
let
	f = Figure(; size = (1000, 380))
	ax1 = Axis(f[1, 1]; xlabel = "μ"); ax2 = Axis(f[1, 2]; xlabel = "σ")
	density!(ax1, exact.mu; color = (:black, 0.2), strokecolor = :black, strokewidth = 2, label = "exact")
	density!(ax2, exact.sigma; color = (:black, 0.2), strokecolor = :black, strokewidth = 2)
	for (ϵ, c) in zip([2.0, 0.5, 0.1], [:orange, :blue, :red])
		density!(ax1, abc_runs[ϵ].mu; color = (c, 0.0), strokecolor = c, strokewidth = 1.5, label = "ABC ϵ = $ϵ")
		density!(ax2, abc_runs[ϵ].sigma; color = (c, 0.0), strokecolor = c, strokewidth = 1.5)
	end
	axislegend(ax1); hideydecorations!(ax1); hideydecorations!(ax2)
	f
end

# ╔═╡ 72eab694-9221-4da9-9417-814ee9b5715a
md"
A large tolerance gives a posterior that is too wide; a small one is accurate but accepts only a tiny fraction of the simulations. With more summary statistics (here: the 20 sorted observations instead of two sufficient statistics) the acceptance rate collapses for any useful tolerance, the curse of dimensionality:
"

# ╔═╡ ff4156d1-4198-4f46-ab1d-c44674a031a3
DataFrame(map([2.0, 1.0, 0.5]) do ϵ
	r = abc(ϵ; n_sims = 1_000_000, stats = s -> sort(s), s_obs = sort(y_obs))
	(tolerance = ϵ, summaries = 20, accepted = length(r.mu), sd_mu = isempty(r.mu) ? missing : std(r.mu))
end)

# ╔═╡ bc39971e-c048-4bd4-a988-4d3afef8a8b7
md"
With two summaries a tolerance of 0.5 kept about 5000 of a million simulations; with all 20 sorted observations it keeps none, and a tolerance of 1 keeps only a few hundred.
"

# ╔═╡ Cell order:
# ╠═b66a4909-1f2b-44a7-a902-56b4230c5f2b
# ╠═38d4254e-728c-4f0e-9a96-94494b721987
# ╠═917791b0-fb98-46e8-a6f2-37e915d15e33
# ╟─587268cb-b4f8-42be-a20c-2d241911c558
# ╟─e153b4d0-d777-433b-ad56-5e6e24e44183
# ╠═cc5dab33-5885-40b3-8dea-80237cb1d169
# ╟─e800aeea-2049-4c6d-a37a-2cd1a8ad1203
# ╠═3981bc55-0305-49bb-acad-640b32314566
# ╠═c4c1a697-da5b-4d1d-8694-d899e2967cef
# ╠═51c09387-771e-4bb2-8b01-a588890c4806
# ╟─a4604c45-9af1-4771-859d-884b51712de5
# ╠═172be4f0-2173-44c2-b0b9-2d613878d2e9
# ╠═c234ce32-91f5-45cb-950d-a754c33d6f2c
# ╠═15ddc90a-9ef2-4bf8-a350-5826f8a941e8
# ╠═97b22459-b1cd-4f2b-9819-7645c4653820
# ╟─72eab694-9221-4da9-9417-814ee9b5715a
# ╠═ff4156d1-4198-4f46-ab1d-c44674a031a3
# ╟─bc39971e-c048-4bd4-a988-4d3afef8a8b7
