### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ a15da63d-7caa-4c32-a9f9-8eb127f2d695
using Pkg

# ╔═╡ ed0cae96-4bc0-4afa-88c0-9d7a80fba54d
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ abb1d520-70d9-488a-980a-b088cb1a0794
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 5f68ac57-3f55-46ef-bb1b-7be531005ec7
md" ## Chapter 13.4 - Approximate algorithms: divide-and-conquer algorithms."

# ╔═╡ 51ee62a6-7b0b-4ac3-983f-805151b411f7
md" ##### Set page layout for notebook."

# ╔═╡ 2c6955e1-ec6d-4d80-8ef5-45e038bcc03d
notebook_layout()

# ╔═╡ 743bc541-1e11-4c52-9a4b-400807d6fa04
md"""
Section 13.4 of the book has no code; this notebook illustrates it with a simulated logistic regression: sequential updating of a posterior with Pareto-smoothed importance sampling as new data arrive, and a parallel fit to subsets combined by a simple precision-weighted meta-analysis.
"""

# ╔═╡ 9db22236-c93d-4b1f-9413-aa0474eeb3e5
begin
	rng_l = Xoshiro(140)
	N_all = 4000
	X_all = randn(rng_l, N_all, 3)
	beta_true = [0.5, -1.0, 0.25]
	y_all = Int.(rand(rng_l, N_all) .< logistic.(-0.3 .+ X_all * beta_true))
end;

# ╔═╡ 53ad8169-0c58-4324-8f4a-49257abe5b0a
stan_logit = "
data {
  int<lower=0> N;
  int<lower=0> K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
  real<lower=0> prior_scale;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, prior_scale);
  beta ~ normal(0, prior_scale);
  y ~ bernoulli_logit_glm(X, alpha, beta);
}
";

# ╔═╡ c46706a7-9c92-4119-9544-03a1a473e3b9
begin
	m_logit = StanModel("logit_13", stan_logit)
	fit_logit(idx; prior_scale = 2.5, seed = 8) = posterior_df(stan(m_logit, Sample(); seed,
		data = (N = length(idx), K = 3, X = X_all[idx, :], y = y_all[idx], prior_scale = prior_scale)))
	t_full = @elapsed post_full = fit_logit(1:N_all)
end;

# ╔═╡ 9d2a0ce9-64b9-4b36-9e9a-e0a66ece3206
md" ### Sequential updating with PSIS."

# ╔═╡ 651a46d8-8f90-46ff-b35e-2ea76f8b5675
md"
The posterior from the first 2000 observations is updated with the next ``n_2`` observations by importance weights ``p(y_2|\theta^s)``. The Pareto ``\hat{k}`` grows with the amount of new information:
"

# ╔═╡ 5d679fa6-90dd-4c88-89cf-35e1c55877a7
begin
	post_1 = fit_logit(1:2000)
	loglik(post, idx) = map(eachrow(post)) do r
		η = r.alpha .+ X_all[idx, :] * [r["beta.1"], r["beta.2"], r["beta.3"]]
		sum(@. y_all[idx] * η - log1p(exp(η)))
	end
	DataFrame(map([20, 200, 1000, 2000]) do n2
		idx = 2001:(2000 + n2)
		w, k = importance_weights(loglik(post_1, idx))
		exact = fit_logit(1:(2000 + n2))
		b = post_1[:, "beta.2"]
		(new_observations = n2, pareto_k = k, psis_mean_beta2 = sum(w .* b), refit_mean_beta2 = mean(exact[:, "beta.2"]),
		 psis_sd_beta2 = sqrt(sum(w .* (b .- sum(w .* b)) .^ 2)), refit_sd_beta2 = std(exact[:, "beta.2"]))
	end)
end

# ╔═╡ 28cd2a06-452f-422d-8d44-3e87e52dac4f
md"
The reweighted draws match a full refit in all four cases. ``\hat{k}`` stays near or below 0 for up to 1000 new observations and rises to about 0.5 when the new data are as many as the old: the old draws still cover the new posterior here, but with more new data or a shift between old and new data ``\hat{k}`` would pass 0.7, and a refit (or a parametric prior from the first fit) would be needed.
"

# ╔═╡ 452c1d6c-9472-4f13-a496-3a40256d8c1d
md" ### Parallel computation: consensus by meta-analysis."

# ╔═╡ 587fa457-abfd-4765-bf16-2cfcf139b176
md"
Split the data into ``K = 4`` subsets, fit each with the prior raised to the power ``1/K`` (here: prior scale ``2.5\sqrt{K}``), and combine the normal approximations of the subset posteriors by precision weighting:
"

# ╔═╡ 23ea6a05-3aef-48aa-8a24-38c7db66d489
begin
	K = 4
	t_par = @elapsed subs = [fit_logit((1:N_all)[k:K:end]; prior_scale = 2.5 * sqrt(K), seed = 8 + k) for k in 1:K]
	pars = ["alpha", "beta.1", "beta.2", "beta.3"]
	means = [mean(Matrix(s[:, pars]); dims = 1)' for s in subs]
	precs = [inv(cov(Matrix(s[:, pars]))) for s in subs]
	P = sum(precs)
	consensus_mean = P \ sum(precs[k] * means[k] for k in 1:K)
	consensus_sd = sqrt.(diag(inv(P)))
	DataFrame(parameter = pars, full_mean = vec(mean(Matrix(post_full[:, pars]); dims = 1)), consensus_mean = vec(consensus_mean),
		full_sd = vec(std(Matrix(post_full[:, pars]); dims = 1)), consensus_sd = consensus_sd)
end

# ╔═╡ 04d4a546-0ca1-4ac4-8312-d673704c78b0
md"
For this well-behaved model with plenty of data in each subset, the combination is very close to the full posterior. With hierarchical structure, small subsets or non-normal posteriors such simple combinations fail, and more elaborate algorithms that share information between the parts are needed.
"

# ╔═╡ Cell order:
# ╠═a15da63d-7caa-4c32-a9f9-8eb127f2d695
# ╠═ed0cae96-4bc0-4afa-88c0-9d7a80fba54d
# ╠═abb1d520-70d9-488a-980a-b088cb1a0794
# ╟─5f68ac57-3f55-46ef-bb1b-7be531005ec7
# ╟─51ee62a6-7b0b-4ac3-983f-805151b411f7
# ╠═2c6955e1-ec6d-4d80-8ef5-45e038bcc03d
# ╟─743bc541-1e11-4c52-9a4b-400807d6fa04
# ╠═9db22236-c93d-4b1f-9413-aa0474eeb3e5
# ╠═53ad8169-0c58-4324-8f4a-49257abe5b0a
# ╠═c46706a7-9c92-4119-9544-03a1a473e3b9
# ╟─9d2a0ce9-64b9-4b36-9e9a-e0a66ece3206
# ╟─651a46d8-8f90-46ff-b35e-2ea76f8b5675
# ╠═5d679fa6-90dd-4c88-89cf-35e1c55877a7
# ╟─28cd2a06-452f-422d-8d44-3e87e52dac4f
# ╟─452c1d6c-9472-4f13-a496-3a40256d8c1d
# ╟─587fa457-abfd-4765-bf16-2cfcf139b176
# ╠═23ea6a05-3aef-48aa-8a24-38c7db66d489
# ╟─04d4a546-0ca1-4ac4-8312-d673704c78b0
