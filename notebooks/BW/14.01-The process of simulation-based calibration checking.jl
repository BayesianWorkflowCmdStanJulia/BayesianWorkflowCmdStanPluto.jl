### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7cddca4d-f6da-4f6a-b2ff-32c5f3d36358
using Pkg

# ╔═╡ d5353761-80a1-4de7-b5c3-2f9b77ad3b17
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ d0d13418-1330-47ff-9ca8-b9183da720d1
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ dad7d682-38b8-422c-845f-e677015bcb3b
md" ## Chapter 14.1 - Simulation-based calibration checking: the process."

# ╔═╡ 58a46c96-8108-4c28-9342-48ec88f623ab
md" ##### Set page layout for notebook."

# ╔═╡ 542f23c6-2072-4a6e-88be-4ff6459aa995
notebook_layout()

# ╔═╡ 2344fc26-74c8-4656-a3e0-79873eaa5dc4
md"""
Figure 14.1 of the book (`misc/chapter_14/section_14_01/sbc_workflow.R`), and the SBC procedure of Section 14.1 for a simple normal model: draw parameters from the prior, simulate data, fit, and rank each true value among the posterior draws. The SBC helpers (`sbc_run`, `sbc_rank`, `sbc_gamma`, `sbc_plot`) are in the support package.
"""

# ╔═╡ 6af30fbc-25a7-4330-9e81-dfecfbb07904
md" #### Figure 14.1: a posterior compared to a single true value."

# ╔═╡ 6360ab77-ccd2-4189-bcd3-a6ed4e28cc82
let
	rng = Xoshiro(65123365)
	N, true_val = 4000, 1.58
	sc = [true_val .+ 1.3 .* randn(rng, N), randn(rng, N),
		ifelse.(rand(rng, N) .< 0.5, true_val .+ 1.3 .* randn(rng, N), 6 .+ 0.75 .* randn(rng, N))]
	f = Figure(; size = (1000, 330))
	for i in 1:3
		ax = Axis(f[1, i]; title = "scenario $i", xlabel = "mu", ylabel = i == 1 ? "count" : "", xticks = [-3, 0, 3, 6, 9])
		hist!(ax, sc[i]; bins = -5:0.5:10, color = :grey40)
		vlines!(ax, true_val; color = :lightblue, linewidth = 3, linestyle = :dash)
	end
	f
end

# ╔═╡ ea0b6b7d-7606-4ecd-9d19-b587c4555820
md" ### SBC for a normal model."

# ╔═╡ be1f0414-1f6b-4970-bfda-2b059a3c6a45
md"
The model: ``y_i \sim \text{normal}(\mu, \sigma)``, ``i = 1, \dots, 10``, with ``\mu \sim \text{normal}(0, 2)`` and ``\sigma \sim \text{lognormal}(0, 0.5)``. The generator draws ``(\mu, \sigma)`` from exactly these priors and simulates a dataset; each of the ``S = 500`` datasets is fit with 4 chains of 250 draws, thinned to ``M = 99`` draws, so that each rank is in ``0, \dots, 99``.
"

# ╔═╡ 315c519b-7a99-4885-8c2c-3cbe73d6a0de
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
  mu ~ normal(0, 2);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ a0db41cb-76fb-408b-bb18-a320a1e4ebec
begin
	m_normal = StanModel("normal_14", stan_normal)
	function gen_normal(rng; N = 10)
		μ, σ = 2randn(rng), exp(0.5randn(rng))
		((mu = μ, sigma = σ), (N = N, y = μ .+ σ .* randn(rng, N)))
	end
	M = 99
	sbc_normal = sbc_run(m_normal, gen_normal, 500; vars = ["mu", "sigma"], M, sampler = Sample(; num_samples = 250), ntasks = 5)
	first(sbc_normal, 6)
end

# ╔═╡ 2f0a98fe-4407-4f1a-a1f8-8297835ee5d1
sbc_plot(sbc_normal; M, kind = :hist, title = "Rank histograms, 500 simulations")

# ╔═╡ 11b2ef6e-9130-4f48-a391-545103584bb2
sbc_plot(sbc_normal; M, title = "ECDF of the ranks minus the uniform CDF, with 95% simultaneous band")

# ╔═╡ d6488b18-e145-4bdb-83d6-8fa50d602c11
md"
The ranks are uniform within the bands: the generator, the Stan program and the sampler agree. Uniform ranks mean that central posterior intervals of every width cover the true values at their nominal rate:
"

# ╔═╡ abb82bf7-97db-4d92-a468-099c8ee9bb31
DataFrame(map(unique(sbc_normal.variable)) do v
	r = sbc_normal.rank[sbc_normal.variable .== v] ./ (M + 1)
	(variable = v, cover_50 = mean(0.25 .<= r .< 0.75), cover_80 = mean(0.1 .<= r .< 0.9), cover_95 = mean(0.025 .<= r .< 0.975),
	 gamma = sbc_gamma(sbc_normal.rank[sbc_normal.variable .== v], M))
end)

# ╔═╡ eca07d9b-fd58-41bd-8085-3fa52bdde939
(gamma_threshold_95 = sbc_gamma_threshold(500, M),)

# ╔═╡ 2527a2b7-c171-41a1-9d19-03a2f949d977
md" ### A single true value is not enough."

# ╔═╡ 09f1e369-b653-4bd1-8811-3d6455da5372
md"
Bayesian inference is calibrated on average over the prior, not for each parameter value. A true value fixed at the center of the prior (``\mu = 0``, ``\sigma = 1``, ``N = 2``) against true values drawn from the prior:
"

# ╔═╡ fe21dbae-9788-46aa-820e-347b33474604
let
	fixed(rng) = ((mu = 0.0, sigma = 1.0), (N = 2, y = randn(rng, 2)))
	from_prior(rng) = gen_normal(rng; N = 2)
	DataFrame(map([("μ = 0, σ = 1 in every simulation", fixed), ("(μ, σ) drawn from the prior", from_prior)]) do (label, g)
		r = sbc_run(m_normal, g, 300; vars = ["mu"], M, sampler = Sample(; num_samples = 250), ntasks = 5, seed = 2)
		u = r.rank ./ (M + 1)
		(true_values = label, cover_50 = mean(0.25 .<= u .< 0.75), cover_80 = mean(0.1 .<= u .< 0.9))
	end)
end

# ╔═╡ f1a24474-6f8d-4d09-baca-2bd925ce67f3
md"
Here both are within Monte Carlo error (about ±3 percentage points for 300 simulations) of the nominal 50% and 80%: two observations already dominate a normal(0, 2) prior. The effect grows with the influence of the prior. With ``\sigma`` known, the posterior mean is ``k \bar{y}`` with shrinkage factor ``k = \tau^2 / (\tau^2 + \sigma^2/N)``, and for a true value at the prior center the central ``q`` interval covers it with probability ``2\Phi(z_q / \sqrt{k}) - 1`` (``z_q`` the normal quantile of the interval), above ``q`` whenever ``k < 1``:
"

# ╔═╡ abfcd497-df48-41ad-8b7a-8194797fe3b8
DataFrame(map([0.9, 0.5, 0.2, 0.1]) do k
	(shrinkage_k = k, cover_50 = 2cdf(Normal(), quantile(Normal(), 0.75) / sqrt(k)) - 1, cover_80 = 2cdf(Normal(), quantile(Normal(), 0.9) / sqrt(k)) - 1)
end)

# ╔═╡ f52972d5-0d21-4e71-aa8e-9d9036adc445
md"
For the simulation above ``k \approx 0.89``, which gives 52.5% and 83%: too small a difference to see with 300 simulations. When the data are weak (``k = 0.2``), a 50% interval covers a central true value 87% of the time.
"

# ╔═╡ Cell order:
# ╠═7cddca4d-f6da-4f6a-b2ff-32c5f3d36358
# ╠═d5353761-80a1-4de7-b5c3-2f9b77ad3b17
# ╠═d0d13418-1330-47ff-9ca8-b9183da720d1
# ╟─dad7d682-38b8-422c-845f-e677015bcb3b
# ╟─58a46c96-8108-4c28-9342-48ec88f623ab
# ╠═542f23c6-2072-4a6e-88be-4ff6459aa995
# ╟─2344fc26-74c8-4656-a3e0-79873eaa5dc4
# ╟─6af30fbc-25a7-4330-9e81-dfecfbb07904
# ╠═6360ab77-ccd2-4189-bcd3-a6ed4e28cc82
# ╟─ea0b6b7d-7606-4ecd-9d19-b587c4555820
# ╟─be1f0414-1f6b-4970-bfda-2b059a3c6a45
# ╠═315c519b-7a99-4885-8c2c-3cbe73d6a0de
# ╠═a0db41cb-76fb-408b-bb18-a320a1e4ebec
# ╠═2f0a98fe-4407-4f1a-a1f8-8297835ee5d1
# ╠═11b2ef6e-9130-4f48-a391-545103584bb2
# ╟─d6488b18-e145-4bdb-83d6-8fa50d602c11
# ╠═abb82bf7-97db-4d92-a468-099c8ee9bb31
# ╠═eca07d9b-fd58-41bd-8085-3fa52bdde939
# ╟─2527a2b7-c171-41a1-9d19-03a2f949d977
# ╟─09f1e369-b653-4bd1-8811-3d6455da5372
# ╠═fe21dbae-9788-46aa-820e-347b33474604
# ╟─f1a24474-6f8d-4d09-baca-2bd925ce67f3
# ╠═abfcd497-df48-41ad-8b7a-8194797fe3b8
# ╟─f52972d5-0d21-4e71-aa8e-9d9036adc445
