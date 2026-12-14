### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ dbeb91dd-9659-4f20-8594-b771d0c67c26
using Pkg

# ╔═╡ eef6298a-71b6-4917-9469-79e0c3341d82
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ bea074e3-525c-4f05-9c6d-71129f45f8e4
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 58dfc607-710c-48c3-91d2-0e5dbbca4d6d
md" ## Chapter 31.1-31.2 - Simulation-based calibration checking in model development workflow: the mixture submodel."

# ╔═╡ 11deeae5-7ea9-4e17-8357-d13d8026da81
md" ##### Set page layout for notebook."

# ╔═╡ b5976069-aecd-4390-911e-6c81411c4ab3
notebook_layout()

# ╔═╡ 110e003f-709d-4287-980a-bc5926402afb
md"""
The target model is a two-component Poisson mixture whose mixing probability depends on predictors through a logistic regression. We build and check the two submodels separately, starting with the mixture with a constant mixing probability, using single fits to simulated data and simulation-based calibration (SBC).
"""

# ╔═╡ bb2e0b1d-c3d1-45d0-8e6f-ad8350c7a968
md" ### 31.2 Developing the mixture submodel."

# ╔═╡ 0fcb3947-b5cc-4689-bb5b-bf70f3ba1a39
md"
The simulator is written in Julia, with an explicit loop, independent of the Stan code (the book uses R). As in the book's code, ``N = 50``.
"

# ╔═╡ 526e84d0-6f84-48de-9354-b50044094d9e
function generate_mixture(rng; N = 50)
	mu1 = 3 + randn(rng); mu2 = 3 + randn(rng); theta = rand(rng)
	y = zeros(Int, N)
	for n in 1:N
		y[n] = rand(rng) < theta ? rand(rng, Poisson(exp(mu1))) : rand(rng, Poisson(exp(mu2)))
	end
	((; mu1, mu2, theta), (; N, y))
end;

# ╔═╡ f7de1dc5-ebea-4811-a2dc-af07f3187a6e
stan_mixture_first = "
data {
  int<lower=0> N;
  array[N] int y;
}
parameters {
  real mu1;
  real mu2;
  real<lower=0, upper=1> theta;
}
model {
  target += log_mix(theta, poisson_log_lpmf(y | mu1), poisson_log_lpmf(y | mu2));
  target += normal_lpdf(mu1 | 3, 1);
  target += normal_lpdf(mu2 | 3, 1);
}
";

# ╔═╡ fafbcca3-b2fa-4622-a1aa-81cf8144a6bd
# pairs plot of the draws, colored by chain
function pairs_plot(post, vars; size = (650, 600))
	f = Figure(; size)
	n = length(vars)
	for i in 1:n, j in 1:n
		ax = Axis(f[i, j]; xlabel = i == n ? vars[j] : "", ylabel = j == 1 ? vars[i] : "")
		if i == j
			hist!(ax, post[:, vars[i]]; bins = 30, color = (:steelblue, 0.7))
		elseif i > j
			for c in sort(unique(post.chain))
				d = post[post.chain .== c, :]
				scatter!(ax, d[:, vars[j]], d[:, vars[i]]; markersize = 3, color = (Makie.wong_colors()[c], 0.5))
			end
		else
			hidedecorations!(ax); hidespines!(ax)
		end
	end
	f
end;

# ╔═╡ 84efd054-6c08-4709-b6d3-78570d874027
begin
	truth_1, data_1 = generate_mixture(Xoshiro(68455554))
	fit_first = stan(StanModel("mixture_first", stan_mixture_first), Sample(); data = data_1, seed = 1)
	post_first = DataFrame(fit_first)
	(truth = truth_1, divergent = sum(sampler_diagnostics(fit_first).divergent),
	 rhat = round.([rhat(draws_matrix(fit_first, v)) for v in ["mu1", "mu2", "theta"]]; digits = 2))
end

# ╔═╡ 54d4ac57-770a-4b27-98a6-2d97d5df72a1
pairs_plot(post_first, ["mu1", "mu2", "theta"])

# ╔═╡ 89cb540b-de08-4052-9a0a-4cb55e03866f
md"
Figure 31.1: pairs plot for the first attempt: either mu1 is determined and mu2 has its prior range, or the other way around (depending on the chain), and theta barely differs from its prior.

The bug: `poisson_log_lpmf(y | mu1)` is the sum of the log probabilities of all elements of ``y``, so the program is a mixture in which all observations come from one component. `log_mix` must be applied to each observation:
"

# ╔═╡ 025e4a3e-d76f-4e74-9fa9-fce91c7308f8
stan_mixture_fixed_log_mix = "
data {
  int<lower=0> N;
  array[N] int y;
}
parameters {
  real mu1;
  real mu2;
  real<lower=0, upper=1> theta;
}
model {
  for(n in 1:N) {
    target += log_mix(theta,
                      poisson_log_lpmf(y[n] | mu1),
                      poisson_log_lpmf(y[n] | mu2));
  }
  target += normal_lpdf(mu1 | 3, 1);
  target += normal_lpdf(mu2 | 3, 1);
}
";

# ╔═╡ 071bc237-91b9-4495-8994-c9c58643dec8
begin
	fits_log_mix = [stan(StanModel("mixture_fixed_log_mix", stan_mixture_fixed_log_mix), Sample(); data = generate_mixture(Xoshiro(s))[2], seed = 1) for s in 1:10]
	diag_log_mix = [(dataset = s, max_rhat = round(maximum(rhat(draws_matrix(f, v)) for v in ["mu1", "mu2", "theta"]); digits = 2),
		divergent = sum(sampler_diagnostics(f).divergent)) for (s, f) in enumerate(fits_log_mix)]
	DataFrame(diag_log_mix)
end

# ╔═╡ dc11d273-cbc4-40e2-b35c-e4d1c10b4134
let i = findmax(d -> d.max_rhat, diag_log_mix)[2]
	pairs_plot(DataFrame(fits_log_mix[i]), ["mu1", "mu2", "theta"])
end

# ╔═╡ 601e741b-d9ce-4a7a-b502-a1d52af76439
md"
Figure 31.2: a pairs plot for a fit (the one with the largest ``\hat{R}`` of 10 simulated datasets) after fixing `log_mix`: two distinct modes. Swapping mu1 and mu2 and changing theta to 1 - theta leaves the posterior unchanged (label switching).

An ordered vector removes this multimodality; the simulator then sorts the two component means.
"

# ╔═╡ 0fd3a71b-db41-4a78-adb7-c0ae7f7ac3c6
stan_mixture_fixed_ordered = "
data {
  int<lower=0> N;
  array[N] int y;
}
parameters {
  ordered[2] mu;
  real<lower=0, upper=1> theta;
}
model {
  for(n in 1:N) {
    target += log_mix(theta,
                      poisson_log_lpmf(y[n] | mu[1]),
                      poisson_log_lpmf(y[n] | mu[2]));
  }
  target += normal_lpdf(mu | 3, 1);
}
";

# ╔═╡ 631525ac-756d-4668-a055-1ac3d83d8016
function generate_ordered(rng; N = 50)
	mu = sort(3 .+ randn(rng, 2)); theta = rand(rng)
	y = zeros(Int, N)
	for n in 1:N
		y[n] = rand(rng) < theta ? rand(rng, Poisson(exp(mu[1]))) : rand(rng, Poisson(exp(mu[2])))
	end
	((; var"mu.1" = mu[1], var"mu.2" = mu[2], theta), (; N, y))
end;

# ╔═╡ 399cba2c-415c-4586-92c5-dea283294a97
begin
	m_ordered = StanModel("mixture_fixed_ordered", stan_mixture_fixed_ordered)
	fits_ordered = [stan(m_ordered, Sample(); data = generate_ordered(Xoshiro(s))[2], seed = 1) for s in 1:10]
	diag_ordered = [(dataset = s, mu = round.(collect(generate_ordered(Xoshiro(s))[1])[1:2]; digits = 2),
		max_rhat = round(maximum(rhat(draws_matrix(f, v)) for v in ["mu.1", "mu.2", "theta"]); digits = 2),
		divergent = sum(sampler_diagnostics(f).divergent)) for (s, f) in enumerate(fits_ordered)]
	DataFrame(diag_ordered)
end

# ╔═╡ ec53955c-802e-4866-b31e-af9c6cadef32
let i = findmax(d -> d.divergent, diag_ordered)[2]
	pairs_plot(DataFrame(fits_ordered[i]), ["mu.1", "mu.2", "theta"])
end

# ╔═╡ 4124bfce-4af1-420f-8994-1cf7a37f0adf
md"
Figure 31.3: a fit that remains problematic with the ordering constraint (the one with the most divergent transitions). When the two simulated means are close, the data cannot separate the components: theta has modes near 0 and 1 and the constrained geometry is hard for HMC.

For SBC we can drop the datasets whose fits had divergent transitions: this depends only on the data, not on the parameters, so the SBC identity still holds for the remaining datasets.
"

# ╔═╡ 8d25ae34-5310-41d0-97f6-e6d12d041d26
begin
	M = 100
	t_sbc_ordered = @elapsed sbc_ordered = sbc_run(m_ordered, generate_ordered, 100; vars = ["mu.1", "mu.2", "theta"], M, ntasks = 5, seed = 2)
	sbc_ordered_ok = sbc_ordered[sbc_ordered.divergent .== 0, :]
	(seconds = round(t_sbc_ordered), datasets = length(unique(sbc_ordered.sim)), with_divergences = length(unique(sbc_ordered.sim[sbc_ordered.divergent .> 0])),
	 kept = length(unique(sbc_ordered_ok.sim)))
end

# ╔═╡ 80e6c03a-0842-40e9-a627-7583d7c6c1e2
let
	f1 = sbc_plot(sbc_ordered_ok; M, kind = :hist, title = "ranks")
	f2 = sbc_plot(sbc_ordered_ok; M, title = "ECDF difference")
	(f1, f2)
end

# ╔═╡ 183b4428-8745-41b3-98d6-87abda1a81fb
md"
Figure 31.4: rank histograms and ECDF difference plots for the ordered mixture submodel, after discarding the fits with divergent transitions (book: roughly 1 in 4 datasets). There are no big problems.
"

# ╔═╡ Cell order:
# ╠═dbeb91dd-9659-4f20-8594-b771d0c67c26
# ╠═eef6298a-71b6-4917-9469-79e0c3341d82
# ╠═bea074e3-525c-4f05-9c6d-71129f45f8e4
# ╟─58dfc607-710c-48c3-91d2-0e5dbbca4d6d
# ╟─11deeae5-7ea9-4e17-8357-d13d8026da81
# ╠═b5976069-aecd-4390-911e-6c81411c4ab3
# ╟─110e003f-709d-4287-980a-bc5926402afb
# ╟─bb2e0b1d-c3d1-45d0-8e6f-ad8350c7a968
# ╟─0fcb3947-b5cc-4689-bb5b-bf70f3ba1a39
# ╠═526e84d0-6f84-48de-9354-b50044094d9e
# ╠═f7de1dc5-ebea-4811-a2dc-af07f3187a6e
# ╠═fafbcca3-b2fa-4622-a1aa-81cf8144a6bd
# ╠═84efd054-6c08-4709-b6d3-78570d874027
# ╠═54d4ac57-770a-4b27-98a6-2d97d5df72a1
# ╟─89cb540b-de08-4052-9a0a-4cb55e03866f
# ╠═025e4a3e-d76f-4e74-9fa9-fce91c7308f8
# ╠═071bc237-91b9-4495-8994-c9c58643dec8
# ╠═dc11d273-cbc4-40e2-b35c-e4d1c10b4134
# ╟─601e741b-d9ce-4a7a-b502-a1d52af76439
# ╠═0fd3a71b-db41-4a78-adb7-c0ae7f7ac3c6
# ╠═631525ac-756d-4668-a055-1ac3d83d8016
# ╠═399cba2c-415c-4586-92c5-dea283294a97
# ╠═ec53955c-802e-4866-b31e-af9c6cadef32
# ╟─4124bfce-4af1-420f-8994-1cf7a37f0adf
# ╠═8d25ae34-5310-41d0-97f6-e6d12d041d26
# ╠═80e6c03a-0842-40e9-a627-7583d7c6c1e2
# ╟─183b4428-8745-41b3-98d6-87abda1a81fb
