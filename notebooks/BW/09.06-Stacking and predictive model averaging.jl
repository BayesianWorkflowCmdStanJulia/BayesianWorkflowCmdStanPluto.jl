### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 27a951e9-be81-4302-bbe9-f7f2dc45f50a
using Pkg

# ╔═╡ a2fa3b48-dae3-47a9-85b4-456886df6c02
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ dd4e811f-540b-4906-a379-082c64cb3948
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ fe90dba3-e8ab-4008-a2fd-eba9cb29c094
md" ## Chapter 9.6 - Comparing and improving models: stacking and predictive model averaging."

# ╔═╡ 4a88e830-a818-4853-9c05-1a0533c2e412
md" ##### Set page layout for notebook."

# ╔═╡ e68af2a7-8a04-4c1a-858a-e0723c22e553
notebook_layout()

# ╔═╡ e327f599-ebe8-4129-bcd0-a1fbfc0ff5dc
md"""
Section 9.6 of the book: stacking weights computed from leave-one-out predictive densities (Yao et al. 2018), compared with weights based on elpd alone, and a demonstration that marginal likelihoods, unlike predictions, depend strongly on the prior scale. Not in the book's code.
"""

# ╔═╡ 23ef6a0d-a6f7-4db6-9349-c01a335c37d5
md" ### Stacking as pointwise model selection."

# ╔═╡ 819fd7b2-40f2-4d78-a4ea-0619a54793a3
md"
When one model predicts better for 20% of the observations and the other for the remaining 80%, the stacking weights are close to 0.2 and 0.8 (`stacking_weights` maximizes the leave-one-out log score of the weighted mixture of predictive distributions):
"

# ╔═╡ 5df9f8f7-6c27-4775-b039-a3ea28bff7ad
let
	rng = Xoshiro(1)
	first_better = rand(rng, 500) .< 0.2
	lpd = hcat(ifelse.(first_better, -1.0, -4.0), ifelse.(first_better, -4.0, -1.0)) .+ 0.1 .* randn(rng, 500, 2)
	(share_first_better = mean(first_better), stacking = stacking_weights(lpd))
end

# ╔═╡ f65f1e8a-cb65-454b-a247-51e480e6da97
md" ### Stacking the primate milk models."

# ╔═╡ e2f42187-b8b4-4738-8100-8f58aa6ba04d
md"
The four regressions of Section 9.4 (17 species, standardized variables). Pseudo-BMA weights are proportional to ``\exp(\text{elpd}_{\rm LOO})``; stacking weights account for how the models' predictions overlap.
"

# ╔═╡ c5b77a1f-8fdf-494c-bb96-d0181dbb1eee
begin
	milk = dropmissing(CSV.read(bw_datadir("milk", "milk.csv"), DataFrame; delim = ';', missingstring = "NA"), [:kcal_per_g, :neocortex_perc, :mass])
	std_(v) = (v .- mean(v)) ./ std(v)
	kcal, neocortex, logmass = std_(milk.kcal_per_g), std_(milk.neocortex_perc), std_(log.(milk.mass))
end;

# ╔═╡ b7b6fa08-a290-41d4-9b74-3916d59df413
stan_lin_reg = "
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  vector[N] y;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  sigma ~ exponential(1);
  y ~ normal(alpha + X * beta, sigma);
}
generated quantities {
  vector[N] log_lik;
  {
    vector[N] mu = alpha + X * beta;
    for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu[i], sigma);
  }
}
";

# ╔═╡ 37e24fb2-0961-4bc4-b55f-2dc8015294fc
begin
	m_lin = StanModel("lin_reg", stan_lin_reg)
	milk_lpd = reduce(hcat, map([zeros(17, 0), hcat(neocortex), hcat(logmass), hcat(neocortex, logmass)]) do X
		post = posterior_df(stan(m_lin, Sample(); seed = 1, data = (N = 17, K = size(X, 2), X = X, y = kcal)))
		psisloo(Matrix(select(post, r"^log_lik\.")))[2]
	end)
	elpd = vec(sum(milk_lpd; dims = 1))
	DataFrame(model = ["M1: intercept", "M2: neocortex", "M3: log mass", "M4: both"], elpd_loo = elpd,
		pseudo_BMA = exp.(elpd .- maximum(elpd)) ./ sum(exp.(elpd .- maximum(elpd))),
		stacking = stacking_weights(milk_lpd))
end

# ╔═╡ 048008a6-c5f3-4b5a-b6b8-d62c884904d0
md"
M4 gets most of the weight from both methods; stacking gives none to the models that do not add anything that M4 lacks.
"

# ╔═╡ 1d108cf2-aea1-4cad-9078-46ffe61d9624
md" ### Marginal likelihoods depend on the prior scale; predictions do not."

# ╔═╡ f4815686-1a52-40ac-92fb-8eb472565bf3
md"
A linear regression with three standardized predictors, 100 observations and known ``\sigma = 1``, with ``\beta_j \sim \text{normal}(0, \tau)``. Both the marginal likelihood, ``y \sim \text{normal}(0, \sigma^2 I + \tau^2 X X^T)``, and the posterior mean are available in closed form. Changing ``\tau`` from 10 to 100 divides the marginal likelihood by about ``10^3`` (``10^k`` for ``k = 3`` parameters), while the posterior, and therefore every prediction, is essentially unchanged:
"

# ╔═╡ 4f58fe91-cabe-4ad1-a421-ea1f94f58faa
let
	rng = Xoshiro(96)
	n, k = 100, 3
	X = randn(rng, n, k)
	y = X * [0.5, -0.3, 0.2] .+ randn(rng, n)
	res = map([1.0, 10.0, 100.0]) do τ
		logml = logpdf(MvNormal(zeros(n), Symmetric(I + τ^2 .* X * X')), y)
		β = (X' * X + I ./ τ^2) \ (X' * y)
		(prior_sd = τ, log_marginal_likelihood = logml, posterior_mean = round.(β; digits = 4))
	end
	df = DataFrame(res)
	df.log10_ratio_to_tau_10 = (df.log_marginal_likelihood .- df.log_marginal_likelihood[2]) ./ log(10)
	df
end

# ╔═╡ 717eaa44-14d6-4f06-9e79-e9912d5a58b8
md"
Bayesian model averaging with marginal likelihoods would therefore shift weight between models because of prior choices that have no effect on predictions, which is one reason to prefer stacking.
"

# ╔═╡ Cell order:
# ╠═27a951e9-be81-4302-bbe9-f7f2dc45f50a
# ╠═a2fa3b48-dae3-47a9-85b4-456886df6c02
# ╠═dd4e811f-540b-4906-a379-082c64cb3948
# ╟─fe90dba3-e8ab-4008-a2fd-eba9cb29c094
# ╟─4a88e830-a818-4853-9c05-1a0533c2e412
# ╠═e68af2a7-8a04-4c1a-858a-e0723c22e553
# ╟─e327f599-ebe8-4129-bcd0-a1fbfc0ff5dc
# ╟─23ef6a0d-a6f7-4db6-9349-c01a335c37d5
# ╟─819fd7b2-40f2-4d78-a4ea-0619a54793a3
# ╠═5df9f8f7-6c27-4775-b039-a3ea28bff7ad
# ╟─f65f1e8a-cb65-454b-a247-51e480e6da97
# ╟─e2f42187-b8b4-4738-8100-8f58aa6ba04d
# ╠═c5b77a1f-8fdf-494c-bb96-d0181dbb1eee
# ╠═b7b6fa08-a290-41d4-9b74-3916d59df413
# ╠═37e24fb2-0961-4bc4-b55f-2dc8015294fc
# ╟─048008a6-c5f3-4b5a-b6b8-d62c884904d0
# ╟─1d108cf2-aea1-4cad-9078-46ffe61d9624
# ╟─f4815686-1a52-40ac-92fb-8eb472565bf3
# ╠═4f58fe91-cabe-4ad1-a421-ea1f94f58faa
# ╟─717eaa44-14d6-4f06-9e79-e9912d5a58b8
