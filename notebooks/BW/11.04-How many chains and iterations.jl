### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 5973b2ff-396f-48ac-89fc-47f683a1a52a
using Pkg

# ╔═╡ 728e15d3-95f6-4b3a-8523-88789d035d08
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ a11c1051-cced-4fd1-91e4-a6350883c1b3
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ a3ddccc9-4508-491d-90f1-8e7ee4b8f54c
md" ## Chapter 11.4 - Fitting statistical models: how many parallel chains and how many iterations."

# ╔═╡ 2783afb1-0658-49aa-ba17-28711e4e4d5b
md" ##### Set page layout for notebook."

# ╔═╡ 59794578-c60d-483d-bbde-2b454ed6ab2e
notebook_layout()

# ╔═╡ dfbbd374-1a90-48ba-8611-579d53fcb483
md"""
Section 11.4 of the book: the variability of simulation-based intervals from independent draws (Figure 11.2), the accuracy of a few draws, and monitoring the mixing of several chains with ``\hat{R}``, the bulk and tail effective sample sizes, and the coverage of separate-chain intervals. The diagnostics (`rhat`, `ess_bulk`, `ess_tail`, `mcse_mean`, `mcse_quantile`) are implemented in BayesianWorkflowCmdStanPlutoSupport following Vehtari, Gelman, Simpson, et al. (2021), as in the R package `posterior`.
"""

# ╔═╡ 29b7f3dc-813a-48a9-a89f-c14fb67d9b95
md" ### Developing intuition from independent draws."

# ╔═╡ da47fd66-4fdb-4147-acb9-7a78faa8a7b0
md" #### Figure 11.2: five replications of a 95% interval for a unit normal from 100 and from 1000 independent draws, with the probability each interval actually covers."

# ╔═╡ 071d2839-9617-4c9d-a25f-3122a82e9484
let
	rng = Xoshiro(112)
	rows = map(1:5) do _
		i100 = quantile(randn(rng, 100), [0.025, 0.975])
		i1000 = quantile(randn(rng, 1000), [0.025, 0.975])
		cov(i) = cdf(Normal(), i[2]) - cdf(Normal(), i[1])
		(draws_100 = round.(i100; digits = 2), coverage_100 = round(cov(i100); digits = 3),
		 draws_1000 = round.(i1000; digits = 2), coverage_1000 = round(cov(i1000); digits = 3))
	end
	DataFrame(rows)
end

# ╔═╡ d65ab19e-d232-487f-a9ed-b8b7c68b3cfe
md"
The endpoints vary in the first decimal even with 1000 draws, but every interval has a coverage close to 95%. The standard deviation of the 2.5% quantile estimate over 2000 replications, against the asymptotic value ``\sqrt{p(1-p)/S}/\varphi(\Phi^{-1}(p))``:
"

# ╔═╡ 47c1bfec-65c4-45c9-89a4-b7aac6454331
let
	rng = Xoshiro(113)
	DataFrame(map([10, 100, 1000, 10_000]) do S
		q = [quantile(randn(rng, S), 0.025) for _ in 1:2000]
		(draws = S, sd_simulated = std(q), sd_asymptotic = sqrt(0.025 * 0.975 / S) / pdf(Normal(), quantile(Normal(), 0.025)),
		 inflation_of_mean_uncertainty = sqrt(1 + 1 / S))
	end)
end

# ╔═╡ 4cc1860e-fda7-40c7-afed-664703ec262c
md"
The last column is the book's argument for the mean: with ``S`` independent draws the uncertainty about ``\theta`` is ``\sqrt{1 + 1/S}`` times the posterior sd, so already 10 draws are within 5% of the computational ideal.
"

# ╔═╡ 1e0cf083-7fd0-458e-affc-b15589a29ddd
md" ### Monitoring convergence using multiple chains."

# ╔═╡ 75b3a7d3-294e-442d-a39e-bcbb918d5aa5
md"
The 8 schools model, centered and noncentered parameterizations (Section 5.6), 4 chains of 1000 draws each:
"

# ╔═╡ 3b189ed0-9777-41cd-82fa-95a2fdfcf3ef
schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame);

# ╔═╡ 5f0f2d67-aadf-4d33-91a8-02c9d571369a
stan_centered = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] theta;
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  theta ~ normal(mu, tau);
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 66b84777-50a6-4e2c-a1ce-a8d47ea51e05
stan_noncentered = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = mu + tau * eta;
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
";

# ╔═╡ c946018f-8439-46e3-8f54-b403e10d717e
begin
	schools_data = (J = nrow(schools), y = Float64.(schools.y), sigma = Float64.(schools.sigma))
	fit_c = stan(StanModel("schools_centered", stan_centered), Sample(); data = schools_data, seed = 4)
	fit_nc = stan(StanModel("schools_noncentered", stan_noncentered), Sample(); data = schools_data, seed = 4)
end;

# ╔═╡ 6fb853fb-1a25-4034-a247-045005bf87a2
md"
The nonparametric mixing check of the book: for each chain the central 80% interval, and its coverage of the draws of the other chains combined (about 80% at convergence).
"

# ╔═╡ 645976d9-fe64-42a2-842c-afbdf8827051
function separate_chain_coverage(x; prob = 0.8)
	m = size(x, 2)
	mean(map(1:m) do j
		lo, hi = quantile(x[:, j], [(1 - prob) / 2, (1 + prob) / 2])
		others = vec(x[:, setdiff(1:m, j)])
		mean(lo .<= others .<= hi)
	end)
end;

# ╔═╡ 0d9640cc-db95-463b-8407-499cadbef0c7
DataFrame(reduce(vcat, map([("centered", fit_c), ("noncentered", fit_nc)]) do (label, fit)
	map(["mu", "tau", "theta.1"]) do v
		x = draws_matrix(fit, v)
		(model = label, variable = v, rhat = rhat(x), ess_bulk = ess_bulk(x), ess_tail = ess_tail(x),
		 coverage_80 = separate_chain_coverage(x), divergent = sum(sampler_diagnostics(fit).divergent))
	end
end))

# ╔═╡ e81c6adf-9992-4a9c-93ab-15aa8905c9c3
md"
The traceplots of ``\log \tau``: in the centered model the chains get stuck for long stretches at small ``\tau``.
"

# ╔═╡ 66842903-7a2e-4d18-8c52-5afc1f88cd59
let
	f = Figure(; size = (1000, 400))
	for (j, (label, fit)) in enumerate([("centered", fit_c), ("noncentered", fit_nc)])
		ax = Axis(f[1, j]; title = label, xlabel = "Iteration", ylabel = j == 1 ? "log τ" : "")
		x = draws_matrix(fit, "tau")
		for c in 1:size(x, 2)
			lines!(ax, log.(x[:, c]); linewidth = 0.6)
		end
	end
	linkyaxes!(contents(f[1, :])...)
	f
end

# ╔═╡ 22c8e387-8e5f-44f9-86f7-a22b7307f68f
md"
``\hat{R}`` is itself stochastic. For 1000 quantities with perfectly mixing chains (independent normal draws, 4 chains of 1000), the share with ``\hat{R} > 1.01`` and the largest value; with 4000 draws none exceed 1.01, but with shorter chains (try 4 chains of 100) many would:
"

# ╔═╡ ab0bef79-7020-4449-98c8-3a0f4f69adea
let
	rng = Xoshiro(114)
	r = [rhat(randn(rng, 1000, 4)) for _ in 1:1000]
	(share_above_1_01 = mean(r .> 1.01), max = maximum(r))
end

# ╔═╡ Cell order:
# ╠═5973b2ff-396f-48ac-89fc-47f683a1a52a
# ╠═728e15d3-95f6-4b3a-8523-88789d035d08
# ╠═a11c1051-cced-4fd1-91e4-a6350883c1b3
# ╟─a3ddccc9-4508-491d-90f1-8e7ee4b8f54c
# ╟─2783afb1-0658-49aa-ba17-28711e4e4d5b
# ╠═59794578-c60d-483d-bbde-2b454ed6ab2e
# ╟─dfbbd374-1a90-48ba-8611-579d53fcb483
# ╟─29b7f3dc-813a-48a9-a89f-c14fb67d9b95
# ╟─da47fd66-4fdb-4147-acb9-7a78faa8a7b0
# ╠═071d2839-9617-4c9d-a25f-3122a82e9484
# ╟─d65ab19e-d232-487f-a9ed-b8b7c68b3cfe
# ╠═47c1bfec-65c4-45c9-89a4-b7aac6454331
# ╟─4cc1860e-fda7-40c7-afed-664703ec262c
# ╟─1e0cf083-7fd0-458e-affc-b15589a29ddd
# ╟─75b3a7d3-294e-442d-a39e-bcbb918d5aa5
# ╠═3b189ed0-9777-41cd-82fa-95a2fdfcf3ef
# ╠═5f0f2d67-aadf-4d33-91a8-02c9d571369a
# ╠═66b84777-50a6-4e2c-a1ce-a8d47ea51e05
# ╠═c946018f-8439-46e3-8f54-b403e10d717e
# ╟─6fb853fb-1a25-4034-a247-045005bf87a2
# ╠═645976d9-fe64-42a2-842c-afbdf8827051
# ╠═0d9640cc-db95-463b-8407-499cadbef0c7
# ╟─e81c6adf-9992-4a9c-93ab-15aa8905c9c3
# ╠═66842903-7a2e-4d18-8c52-5afc1f88cd59
# ╟─22c8e387-8e5f-44f9-86f7-a22b7307f68f
# ╠═ab0bef79-7020-4449-98c8-3a0f4f69adea
