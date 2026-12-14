### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 1d174746-ab8b-4663-a1a1-dbc2b2231e83
using Pkg

# ╔═╡ d932468d-6216-437d-9f90-ce68e8698e62
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 70682964-21ba-4262-8bbb-c8275db99edf
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ c561dd13-8340-4663-9bb4-5c597b1287ac
md" ## Chapter 14.4 - Simulation-based calibration checking: exercise 14.5, the exam model."

# ╔═╡ 910bb0b7-a494-4a55-9864-2345e2f0fefd
md" ##### Set page layout for notebook."

# ╔═╡ 95c20349-ce9b-4403-89ef-ca96eac056ef
notebook_layout()

# ╔═╡ e468bb8d-9787-41cd-b7f6-c28e1c7b6836
md"""
Exercise 14.5: SBC for the item-response model with guessing and discrimination parameters of Sections 4.3 and 4.4 (``J = 32`` students, ``K = 24`` items), with the Stan program of the chapter 4 notebook.
"""

# ╔═╡ 66004aad-55a0-4c85-97db-b58bedb7984c
M = 99;

# ╔═╡ 7d2a5e2f-993a-4e2e-92c8-707d5f851a35
stan_irt = "
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  real mu_mu_beta;
  real<lower=0> sigma_mu_beta, mu_sigma_alpha, mu_sigma_beta, mu_sigma_gamma;
}
parameters {
  real mu_beta;
  real<lower=0> sigma_alpha, sigma_beta, sigma_gamma;
  vector<offset=0, multiplier=sigma_alpha>[J] alpha;
  vector<offset=mu_beta, multiplier=sigma_beta>[K] beta;
  vector<offset=1, multiplier=sigma_gamma>[K] gamma;
}
model {
  alpha ~ normal(0, sigma_alpha);
  beta ~ normal(mu_beta, sigma_beta);
  gamma ~ normal(1, sigma_gamma);
  mu_beta ~ normal(mu_mu_beta, sigma_mu_beta);
  sigma_alpha ~ exponential(1/mu_sigma_alpha);
  sigma_beta ~ exponential(1/mu_sigma_beta);
  sigma_gamma ~ exponential(1/mu_sigma_gamma);
  y ~ bernoulli(0.25 + 0.75*inv_logit(gamma[item] .* (alpha[student] - beta[item])));
}
";

# ╔═╡ f2f636bc-07c7-43f5-95d9-bd821896d2d7
md"
The generator draws all hyperparameters from their priors, then the abilities, difficulties and discriminations, then the ``32 \times 24`` answers. With the hyperpriors of the chapter (exponential with mean 5 for ``\sigma_\alpha`` and ``\sigma_\beta``, mean 0.5 for ``\sigma_\gamma``, ``\mu_\beta \sim \text{normal}(0, 5)``) some simulated exams are extreme: about 4% have more than 95% correct answers and 4% fewer than 30% (nothing but guessing). Section 4.4 avoided this by fixing the hyperparameters. Here both are tried: the chapter's hyperpriors, and tighter ones (``\mu_\beta \sim \text{normal}(0, 1)``, means 1 for ``\sigma_\alpha``, ``\sigma_\beta``).
"

# ╔═╡ 5178bc8a-30a3-4ef1-8047-13ad75c73d3c
begin
	J, K = 32, 24
	m_irt = StanModel("irt_sbc_14", stan_irt)
	function gen_irt(rng, hp)
		μβ = hp.mu_mu_beta + hp.sigma_mu_beta * randn(rng)
		σα, σβ, σγ = hp.mu_sigma_alpha * randexp(rng), hp.mu_sigma_beta * randexp(rng), hp.mu_sigma_gamma * randexp(rng)
		α, β, γ = σα .* randn(rng, J), μβ .+ σβ .* randn(rng, K), 1 .+ σγ .* randn(rng, K)
		student, item = repeat(1:J; inner = K), repeat(1:K; outer = J)
		y = Int.(rand(rng, J * K) .< 0.25 .+ 0.75 .* logistic.(γ[item] .* (α[student] .- β[item])))
		truth = (mu_beta = μβ, sigma_alpha = σα, sigma_beta = σβ, sigma_gamma = σγ, var"alpha.1" = α[1], var"beta.1" = β[1], var"gamma.1" = γ[1])
		(truth, merge((N = J * K, J = J, K = K, student = student, item = item, y = y), hp))
	end
	hp_chapter = (mu_mu_beta = 0.0, sigma_mu_beta = 5.0, mu_sigma_alpha = 5.0, mu_sigma_beta = 5.0, mu_sigma_gamma = 0.5)
	hp_tight = (mu_mu_beta = 0.0, sigma_mu_beta = 1.0, mu_sigma_alpha = 1.0, mu_sigma_beta = 1.0, mu_sigma_gamma = 0.5)
	let rng = Xoshiro(150)
		DataFrame(map([("chapter hyperpriors", hp_chapter), ("tighter hyperpriors", hp_tight)]) do (label, hp)
			fc = [mean(gen_irt(rng, hp)[2].y) for _ in 1:2000]
			(hyperpriors = label, exams_over_95pct_correct = mean(fc .> 0.95), exams_under_30pct_correct = mean(fc .< 0.3))
		end)
	end
end

# ╔═╡ c9126659-f499-4b15-9d62-24061e15e649
begin
	irt_vars = ["mu_beta", "sigma_alpha", "sigma_beta", "sigma_gamma", "alpha.1", "beta.1", "gamma.1"]
	t_irt = @elapsed sbc_irt = reduce(vcat, [transform(sbc_run(m_irt, rng -> gen_irt(rng, hp), 100; vars = irt_vars, M,
			sampler = Sample(; num_samples = 250), ntasks = 5, seed = s, init = 0.1), [] => (() -> label) => :hyperpriors)
		for (label, hp, s) in [("chapter", hp_chapter, 51), ("tighter", hp_tight, 52)]])
	thr_irt = sbc_gamma_threshold(100, M)
	tab_irt = combine(groupby(sbc_irt, [:hyperpriors, :variable]), :rank => (r -> sbc_gamma(r, M)) => :gamma,
		:divergent => (d -> mean(d .> 0)) => :fits_with_divergences, :max_rhat => (r -> mean(r .> 1.01)) => :fits_with_rhat_above_1_01)
	tab_irt.passes = tab_irt.gamma .> thr_irt
	(seconds = t_irt, gamma_threshold_95 = thr_irt, table = tab_irt)
end

# ╔═╡ 802ee849-818e-47d5-84dd-7f469ccb6e4a
sbc_plot(transform(filter(:hyperpriors => ==("chapter"), sbc_irt), :variable => ByRow(v -> "chapter: " * v) => :variable); M, ncols = 4)

# ╔═╡ eede4654-1e4d-4bed-833a-c75875530c65
sbc_plot(transform(filter(:hyperpriors => ==("tighter"), sbc_irt), :variable => ByRow(v -> "tighter: " * v) => :variable); M, ncols = 4)

# ╔═╡ c9e54b16-3b65-4124-a6f6-515eaccf8d26
md"
With only 100 simulations per setting this check can find only large miscalibrations. With the chapter's hyperpriors all seven test quantities pass, even though 49% of the fits have divergent transitions; with the tighter hyperpriors (36% of fits with divergences) only ``\mu_\beta`` fails. With 14 checks at the 5% level, about one failure is expected by chance, so this is a reason to run more simulations for ``\mu_\beta``, not yet proof of a problem. The clearest signal here is the sampler diagnostics: many simulated exams give posteriors (hierarchical scales near zero, the funnel of Section 12.3) that the sampler cannot explore without divergences at the default settings. (``\hat{R}`` above 1.01 in 90% of the fits mostly reflects the strict threshold with 250 draws per chain.)
"

# ╔═╡ Cell order:
# ╠═1d174746-ab8b-4663-a1a1-dbc2b2231e83
# ╠═d932468d-6216-437d-9f90-ce68e8698e62
# ╠═70682964-21ba-4262-8bbb-c8275db99edf
# ╟─c561dd13-8340-4663-9bb4-5c597b1287ac
# ╟─910bb0b7-a494-4a55-9864-2345e2f0fefd
# ╠═95c20349-ce9b-4403-89ef-ca96eac056ef
# ╟─e468bb8d-9787-41cd-b7f6-c28e1c7b6836
# ╠═66004aad-55a0-4c85-97db-b58bedb7984c
# ╠═7d2a5e2f-993a-4e2e-92c8-707d5f851a35
# ╟─f2f636bc-07c7-43f5-95d9-bd821896d2d7
# ╠═5178bc8a-30a3-4ef1-8047-13ad75c73d3c
# ╠═c9126659-f499-4b15-9d62-24061e15e649
# ╠═802ee849-818e-47d5-84dd-7f469ccb6e4a
# ╠═eede4654-1e4d-4bed-833a-c75875530c65
# ╟─c9e54b16-3b65-4124-a6f6-515eaccf8d26
