### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 491bab30-86c2-4999-87fb-de3036c26fe6
using Pkg

# ╔═╡ 77d74739-14ff-44fc-9919-3ba7c54110cc
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ d046d90f-ab5c-449d-ae06-dd6bf564e5a1
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 90241d6e-9ab1-4030-a615-a9003dfd31d3
md" ## Chapter 13.1 - Approximate algorithms: approximations based on joint and conditional posterior modes."

# ╔═╡ 1acfa191-1d1d-42f3-9c3e-739421382ac6
md" ##### Set page layout for notebook."

# ╔═╡ f7d19bff-8e9b-404f-b6de-52d4b782bf5a
notebook_layout()

# ╔═╡ 5728d070-7199-4647-9e8b-2cdac17774ee
md"""
Section 13.1 of the book has no code; this notebook illustrates it. A Laplace approximation of the bioassay posterior (Section 3.5) is checked with the Pareto ``\hat{k}`` of the importance ratios and improved by Pareto-smoothed importance sampling. For the 8 schools, the joint posterior mode is degenerate, while integrating out the local parameters gives the marginal posterior of the group-level scale.
"""

# ╔═╡ 57c52ce1-9d22-4696-b06e-f33cb0891c2e
md" ### The Laplace approximation for the bioassay model."

# ╔═╡ 5fb7274d-7eab-4f8d-a262-0c4d905d2974
begin
	bioassay = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	bioassay_data = (J = nrow(bioassay), x = bioassay.dose, N = bioassay.batch_size, y = bioassay.deaths)
end;

# ╔═╡ 95bb4d9e-a4b4-4f6c-b741-da522f295522
stan_bioassay = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
}
parameters {
  real alpha;
  real beta;
}
model {
  alpha ~ normal(0, 5);
  beta ~ normal(0, 10);
  y ~ binomial_logit(N, alpha + beta * x);
}
";

# ╔═╡ 8c762ba3-d640-4503-8333-4f6d32a5a074
begin
	m_bio = StanModel("bioassay_13", stan_bioassay)
	fit_nuts = stan(m_bio, Sample(; num_samples = 4000); data = bioassay_data, seed = 1)
	opt_bio = stan(m_bio, Optimize(; jacobian = true); data = bioassay_data, seed = 1)
	lap = DataFrame(stan(m_bio, CmdStan.Laplace(; mode = opt_bio, draws = 4000); data = bioassay_data, seed = 1))
	nuts = posterior_df(fit_nuts)
	log_ratio = lap.log_p__ .- lap.log_q__
	w_lap, k_lap = importance_weights(log_ratio)
	(pareto_k = k_lap, mode = (alpha = DataFrame(opt_bio).alpha[1], beta = DataFrame(opt_bio).beta[1]))
end

# ╔═╡ 475e76da-6f31-4070-a695-b239c1901c48
md"
The mode is taken with `jacobian = true`, on the unconstrained scale where the normal approximation is made. ``\hat{k}`` is about 0.7, at the limit where the importance weights can still correct the approximation. Means, sds and the 5% and 95% quantiles of ``\beta`` under MCMC, the Laplace approximation, and the PSIS-reweighted Laplace draws:
"

# ╔═╡ ee4aca12-49b6-4253-8231-f9d0ae42bd52
let
	wq(x, w, p) = (o = sortperm(x); c = cumsum(w[o]); x[o][findfirst(>=(p), c)])
	b = lap.beta
	DataFrame(method = ["NUTS", "Laplace", "Laplace + PSIS"],
		mean = [mean(nuts.beta), mean(b), sum(w_lap .* b)],
		sd = [std(nuts.beta), std(b), sqrt(sum(w_lap .* (b .- sum(w_lap .* b)) .^ 2))],
		q5 = [quantile(nuts.beta, 0.05), quantile(b, 0.05), wq(b, w_lap, 0.05)],
		q95 = [quantile(nuts.beta, 0.95), quantile(b, 0.95), wq(b, w_lap, 0.95)])
end

# ╔═╡ 0f3d5e06-714a-4026-be82-00ba0ea81dd6
let
	f = Figure(; size = (1000, 400))
	for (j, (label, d)) in enumerate([("NUTS", nuts), ("Laplace approximation", lap)])
		ax = Axis(f[1, j]; title = label, xlabel = "alpha", ylabel = "beta")
		scatter!(ax, d.alpha, d.beta; markersize = 3, color = (:steelblue, 0.4))
		xlims!(ax, -4, 8); ylims!(ax, -10, 40)
	end
	f
end

# ╔═╡ f95ea3af-bf29-4c1d-88d9-1364201bf334
md"
The posterior of ``\beta`` is skewed (it has a long right tail); the normal approximation is symmetric and misses that, and the importance weights correct most of it.
"

# ╔═╡ 4a97dfd5-2dab-46ad-aee4-4a923b653c38
md" ### Hierarchical models: the joint mode is degenerate."

# ╔═╡ 5b766ef8-b30c-4fdf-94fa-7338deca7b52
begin
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	sd = (J = nrow(schools), y = Float64.(schools.y), sigma = Float64.(schools.sigma))
end;

# ╔═╡ 3f2f3742-4fd8-443f-8c02-61414183451e
stan_schools = "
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

# ╔═╡ 3f0a0421-bf1f-457b-90d0-7b9547961c4d
let
	# joint log density (without constants) at theta_j = mu = weighted mean of y, as tau -> 0
	μ = sum(sd.y ./ sd.sigma .^ 2) / sum(1 ./ sd.sigma .^ 2)
	lp(τ) = logpdf(Normal(0, 5), μ) + logpdf(truncated(Normal(0, 5); lower = 0), τ) +
		sum(logpdf.(Normal(μ, τ), fill(μ, sd.J))) + sum(logpdf.(Normal.(fill(μ, sd.J), sd.sigma), sd.y))
	DataFrame(tau = [1.0, 0.1, 0.01, 1e-4, 1e-8], log_joint_density = lp.([1.0, 0.1, 0.01, 1e-4, 1e-8]))
end

# ╔═╡ ec3bd097-7454-4f1c-a02d-36b6dd56693d
let
	fit = stan(StanModel("schools_13", stan_schools), Optimize(); data = sd, seed = 2, throw_on_error = false)
	nrow(DataFrame(fit)) > 0 ? DataFrame(fit)[:, [:mu, :tau]] : "the optimizer stopped with an error (see the run's log)"
end

# ╔═╡ 1df7a089-24cd-442a-baf8-c8df77f91410
md"
The joint density increases without bound as ``\tau \to 0`` with all ``\theta_j = \mu``, so there is no joint mode: L-BFGS heads to ``\tau = 0`` (it stops at ``\tau \approx 10^{-17}``). The joint mode says nothing useful about the group-level variation.

Instead, integrate out the local parameters. With a normal data model this is exact: ``y_j | \mu, \tau \sim \text{normal}(\mu, \sqrt{\sigma_j^2 + \tau^2})``, and ``\mu`` can be integrated out too (BDA, Section 5.4), giving ``p(\tau|y)`` on a grid; then ``\mu`` and ``\theta`` are drawn from their conditional normal posteriors. With the normal(0, 5) prior on ``\mu`` and half-normal(0, 5) on ``\tau``:
"

# ╔═╡ 12c40f9b-a4aa-46c7-9c8d-511984482f45
begin
	function log_p_tau(τ; y = sd.y, σ = sd.sigma, m0 = 0.0, s0 = 5.0)
		v = σ .^ 2 .+ τ^2
		prec = sum(1 ./ v) + 1 / s0^2
		μhat = (sum(y ./ v) + m0 / s0^2) / prec
		logpdf(truncated(Normal(0, 5); lower = 0), τ) - 0.5 * log(prec) - 0.5 * sum(log.(v)) -
			0.5 * (sum((y .- μhat) .^ 2 ./ v) + (μhat - m0)^2 / s0^2)
	end
	τ_grid = range(0.001, 20; length = 2000)
	lp_tau = log_p_tau.(τ_grid)
	p_tau = exp.(lp_tau .- maximum(lp_tau)); p_tau ./= sum(p_tau)
	# exact draws: tau from the grid, then mu | tau, y, then theta | mu, tau, y
	rng = Xoshiro(3)
	draws_tau = τ_grid[rand(rng, Distributions.Categorical(p_tau), 4000)]
	draws_theta1 = map(draws_tau) do τ
		v = sd.sigma .^ 2 .+ τ^2
		prec = sum(1 ./ v) + 1 / 25
		μ = rand(rng, Normal(sum(sd.y ./ v) / prec, sqrt(1 / prec)))
		pθ = 1 / sd.sigma[1]^2 + 1 / τ^2
		rand(rng, Normal((sd.y[1] / sd.sigma[1]^2 + μ / τ^2) / pθ, sqrt(1 / pθ)))
	end
end;

# ╔═╡ dc34c09d-3825-4a89-b180-c45890771c42
stan_schools_nc = "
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

# ╔═╡ 0fc24577-565c-4277-b9c0-f110ee50edab
begin
	post_nc = posterior_df(stan(StanModel("schools_nc_13", stan_schools_nc), Sample(); data = sd, seed = 3))
	DataFrame(quantity = ["tau", "theta[1]"],
		marginalized_mean = [mean(draws_tau), mean(draws_theta1)], mcmc_mean = [mean(post_nc.tau), mean(post_nc[:, "theta.1"])],
		marginalized_q95 = [quantile(draws_tau, 0.95), quantile(draws_theta1, 0.95)],
		mcmc_q95 = [quantile(post_nc.tau, 0.95), quantile(post_nc[:, "theta.1"], 0.95)])
end

# ╔═╡ ccc45b76-7e2a-451b-bbf8-eb0ed7e92ce2
let
	f = Figure(; size = (700, 350))
	ax = Axis(f[1, 1]; xlabel = "τ", ylabel = "density")
	hist!(ax, post_nc.tau; bins = 60, normalization = :pdf, color = (:grey, 0.5), label = "MCMC")
	lines!(ax, τ_grid, p_tau ./ step(τ_grid); color = :red, linewidth = 2, label = "p(τ|y), local parameters integrated out")
	xlims!(ax, 0, 15); axislegend(ax)
	f
end

# ╔═╡ 236acc22-158c-4d35-b234-f64562562150
md"
With a non-normal data model the integral over the local parameters is not available in closed form, and a Laplace approximation of ``p(\theta|\tau, y)`` takes its place: the idea of INLA and TMB (see exercise 13.1).
"

# ╔═╡ Cell order:
# ╠═491bab30-86c2-4999-87fb-de3036c26fe6
# ╠═77d74739-14ff-44fc-9919-3ba7c54110cc
# ╠═d046d90f-ab5c-449d-ae06-dd6bf564e5a1
# ╟─90241d6e-9ab1-4030-a615-a9003dfd31d3
# ╟─1acfa191-1d1d-42f3-9c3e-739421382ac6
# ╠═f7d19bff-8e9b-404f-b6de-52d4b782bf5a
# ╟─5728d070-7199-4647-9e8b-2cdac17774ee
# ╟─57c52ce1-9d22-4696-b06e-f33cb0891c2e
# ╠═5fb7274d-7eab-4f8d-a262-0c4d905d2974
# ╠═95bb4d9e-a4b4-4f6c-b741-da522f295522
# ╠═8c762ba3-d640-4503-8333-4f6d32a5a074
# ╟─475e76da-6f31-4070-a695-b239c1901c48
# ╠═ee4aca12-49b6-4253-8231-f9d0ae42bd52
# ╠═0f3d5e06-714a-4026-be82-00ba0ea81dd6
# ╟─f95ea3af-bf29-4c1d-88d9-1364201bf334
# ╟─4a97dfd5-2dab-46ad-aee4-4a923b653c38
# ╠═5b766ef8-b30c-4fdf-94fa-7338deca7b52
# ╠═3f2f3742-4fd8-443f-8c02-61414183451e
# ╠═3f0a0421-bf1f-457b-90d0-7b9547961c4d
# ╠═ec3bd097-7454-4f1c-a02d-36b6dd56693d
# ╟─1df7a089-24cd-442a-baf8-c8df77f91410
# ╠═12c40f9b-a4aa-46c7-9c8d-511984482f45
# ╠═dc34c09d-3825-4a89-b180-c45890771c42
# ╠═0fc24577-565c-4277-b9c0-f110ee50edab
# ╠═ccc45b76-7e2a-451b-bbf8-eb0ed7e92ce2
# ╟─236acc22-158c-4d35-b234-f64562562150
