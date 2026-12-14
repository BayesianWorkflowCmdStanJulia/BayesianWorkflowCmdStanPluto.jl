### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 61d109e9-cd3a-4c5a-8e26-b7f79d2d0b08
using Pkg

# ╔═╡ 90c40a26-7e3f-498a-88d6-5754f7f9e978
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ e4049c19-d925-4728-9864-5fe660c0c42a
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 1fd9d9c6-41ac-4e06-87dd-f11f962c8946
md" ## Chapter 11.8 - Fitting statistical models: exercises 11.1, 11.2, 11.5 and 11.8."

# ╔═╡ 7557600c-8d06-4db6-8506-2e4eeff64c84
md" ##### Set page layout for notebook."

# ╔═╡ 52bbc40b-f121-44ed-b84f-d389341bfd27
notebook_layout()

# ╔═╡ e684fb4b-6b60-4ec8-b36d-6178fc33b58a
md"""
Worked versions of exercises 11.1 (number of draws for accurate quantiles), 11.2 (a nonlinear regression that is easy or hard to fit), 11.5 (``\hat{R}`` for chains that do not mix) and 11.8 (sampling a Cauchy distribution). Exercises 11.3, 11.4, 11.6 and 11.7 are in the next notebook.
"""

# ╔═╡ ab1449e7-409c-46bc-934e-f1987c66c32f
md" ### Exercise 11.1: draws needed for the 2.5% and 97.5% quantiles."

# ╔═╡ e357b27b-4085-459b-b285-ea5176bd1d6b
md"
(a) For independent draws the sample ``p`` quantile has asymptotic sd ``\sqrt{p(1-p)/n}/\varphi(\Phi^{-1}(p))``, in units of ``\text{sd}(\theta|y)``. For ``p = 0.025`` this is ``2.67/\sqrt{n}``. An accuracy of 0.1 sd as one standard error needs ``n \geq 2.67^2/0.01 \approx 715``; to be within 0.1 sd with 95% probability needs ``n \geq (1.96 \cdot 2.67/0.1)^2 \approx 2740``.
"

# ╔═╡ 814d9179-f8fe-4c9a-83fc-923fb7e2e88d
let
	c = sqrt(0.025 * 0.975) / pdf(Normal(), quantile(Normal(), 0.025))
	(constant = c, n_one_se = ceil(c^2 / 0.01), n_95_percent = ceil((1.96c / 0.1)^2))
end

# ╔═╡ 488d407f-689f-4c89-887c-0cc883cde12e
md" (b) Simulation, 2000 replications for each ``n``:"

# ╔═╡ 1d73f979-7a9f-4012-bf18-599d7a1c2330
let
	rng = Xoshiro(111)
	DataFrame(map([100, 715, 2740, 10_000]) do n
		e = [quantile(randn(rng, n), [0.025, 0.975]) .- [-1.96, 1.96] for _ in 1:2000]
		lo = first.(e)
		(n = n, sd_lower = std(lo), pr_within_0_1 = mean(abs.(lo) .< 0.1), pr_both_within_0_1 = mean(maximum.(map(x -> abs.(x), e)) .< 0.1))
	end)
end

# ╔═╡ fa294fe7-4ac6-48db-92da-e88795c20444
md" ### Exercise 11.2: ``y = a + b \exp(-cx) + \text{error}``."

# ╔═╡ 23302809-c9af-46a1-b01c-98d783d53459
stan_expdecay = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a;
  real b;
  real<lower=0> c;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 10);
  b ~ normal(0, 10);
  c ~ normal(0, 10);
  sigma ~ normal(0, 5);
  y ~ normal(a + b * exp(-c * x), sigma);
}
";

# ╔═╡ 845d26f2-18aa-4ca2-ad5d-fae23170ebb0
begin
	m_exp = StanModel("expdecay", stan_expdecay)
	function exp_fit(a, b, c; seed = 112)
		rng = Xoshiro(seed)
		x = 10 .* rand(rng, 1000)
		y = a .+ b .* exp.(-c .* x) .+ randn(rng, 1000)
		fit = stan(m_exp, Sample(); data = (N = 1000, x = x, y = y), seed)
		map(["a", "b", "c"]) do v
			d = draws_matrix(fit, v)
			(true_a = a, true_b = b, true_c = c, variable = v, mean = mean(d), sd = std(vec(d)),
			 rhat = rhat(d), ess_bulk = ess_bulk(d), divergent = sum(sampler_diagnostics(fit).divergent))
		end
	end
	exp_results = DataFrame(reduce(vcat, [exp_fit(1, 5, 0.5), exp_fit(1, 0.2, 0.5), exp_fit(1, 5, 20)]))
end

# ╔═╡ af7671a3-48fb-4d39-bc19-271dd3324fa0
md"
(a) With ``a = 1``, ``b = 5``, ``c = 0.5`` the curve decays over the range of ``x`` and all three parameters are recovered. (b) With ``b = 0.2`` the decay is buried in noise with ``\sigma = 1``, so ``c`` is not identified: its posterior (10 ± 6) is close to the half-normal(0, 10) prior, and the sampler reports divergent transitions where small ``b`` and large ``c`` meet. With ``c = 20`` the curve has decayed almost at once, so only data with ``x < 0.2`` (about 2% of them) inform ``b`` and ``c``, and ``c`` is poorly determined (21 ± 5). In both cases the data cannot distinguish a small or fast decay from none, the likelihood is flat in some directions, and the posterior is whatever the prior makes of it.
"

# ╔═╡ 24c57c37-f018-40a6-befe-b28ee22ab0a7
md" ### Exercise 11.5: ``\hat{R}`` for chains that do not mix."

# ╔═╡ 7ca24a7f-09e1-4d39-8764-06c5a328a9ae
md"
(a) One chain of unit normal draws and one of ``t_3`` draws, 1000 each. The chains have the same location and almost the same variance, so the classic ``\hat{R}`` cannot see the difference; the rank-normalized ``\hat{R}`` includes the folded (tail) version, ``|\theta - \text{median}|``, which compares the scales of the tails:
"

# ╔═╡ a914353d-bcb5-41a4-aca7-1c1d77753aee
let
	rng = Xoshiro(115)
	x = hcat(randn(rng, 1000), rand(rng, TDist(3), 1000))
	f = Figure(; size = (1000, 300))
	for j in 1:2
		lines!(Axis(f[1, j]; xlabel = "Iteration", title = j == 1 ? "normal" : "t₃"), x[:, j]; linewidth = 0.5)
	end
	linkyaxes!(contents(f[1, :])...)
	f
end

# ╔═╡ 3536e098-5674-440b-b7a2-5de171157c56
let
	rng = Xoshiro(115)
	DataFrame(map([1000, 4000, 16_000]) do n
		r = [(x = hcat(randn(rng, n), rand(rng, TDist(3), n)); (rhat(x), rhat_basic(x))) for _ in 1:200]
		(draws_per_chain = n, median_rhat = median(first.(r)), pr_rhat_above_1_01 = mean(first.(r) .> 1.01),
		 median_classic_rhat = median(last.(r)), pr_classic_above_1_01 = mean(last.(r) .> 1.01))
	end)
end

# ╔═╡ f5beb8ca-1486-4bd4-87b5-d88ad4ae1e4d
md"
With 1000 draws per chain, the rank-normalized ``\hat{R}`` exceeds 1.01 in only about one replication in five; the difference in the tails needs more draws to show reliably. The classic ``\hat{R}`` never sees it.

(b) Two chains that do not mix but have ``\hat{R} < 1.01``: a unit normal chain, and a chain with the same distribution of ``|\theta|`` but asymmetric, ``\theta = |z|`` when ``|z| < 1.18`` and ``-|z|`` otherwise (1.18 makes its mean zero). Location and tails agree, so neither the bulk nor the folded ``\hat{R}`` sees the difference. A localized ``\hat{R}``, the maximum of the ``\hat{R}`` of the indicators ``I(\theta \leq q)`` over a grid of quantiles ``q`` (as Vehtari et al. 2021 propose), compares the whole distributions and catches it:
"

# ╔═╡ 4da9dda9-b11c-4e7e-8a5c-5331c947e0bd
local_rhat(x; qs = 0.05:0.05:0.95) = maximum(rhat_basic(Float64.(x .<= quantile(vec(x), q))) for q in qs);

# ╔═╡ 0dcda59a-777d-4d38-ad40-f7a59d5dccd7
let
	rng = Xoshiro(116)
	r = map(1:200) do _
		w = abs.(randn(rng, 1000))
		x = hcat(randn(rng, 1000), ifelse.(w .< 1.1775, w, -w))
		(rhat(x), local_rhat(x))
	end
	(pr_rhat_below_1_01 = mean(first.(r) .< 1.01), median_rhat = median(first.(r)),
	 median_local_rhat = median(last.(r)), pr_local_above_1_01 = mean(last.(r) .> 1.01))
end

# ╔═╡ 5eebdf78-32f5-4109-83c4-f4cc59babfdc
md" ### Exercise 11.8: the Cauchy distribution."

# ╔═╡ 7cbf2a34-d599-41f0-b345-6101bcc5458d
stan_cauchy = "
parameters {
  real theta;
}
model {
  theta ~ cauchy(0, 1);
}
";

# ╔═╡ 7aeea257-84a8-4baf-814b-dec076fd6726
stan_cauchy_tan = "
parameters {
  real<lower=0, upper=1> phi;
}
transformed parameters {
  real theta = tan(pi() * (phi - 0.5));
}
";

# ╔═╡ fd206909-69b7-4e43-a4c1-2f9dd47350d6
begin
	fit_cauchy = stan(StanModel("cauchy", stan_cauchy), Sample(); seed = 118)
	fit_tan = stan(StanModel("cauchy_tan", stan_cauchy_tan), Sample(); seed = 118)
	DataFrame(map([("direct", fit_cauchy), ("tan(π(φ - 0.5))", fit_tan)]) do (label, fit)
		x = draws_matrix(fit, "theta")
		(model = label, rhat = rhat(x), ess_bulk = ess_bulk(x), ess_tail = ess_tail(x),
		 q05 = quantile(vec(x), 0.05), q95 = quantile(vec(x), 0.95), q99 = quantile(vec(x), 0.99),
		 treedepth_hits = sampler_diagnostics(fit).treedepth_hits)
	end)
end

# ╔═╡ c64a0b4a-450d-45d1-bf22-3e6a07206945
md"
The exact 5%, 95% and 99% quantiles are ``\mp 6.31`` and 31.8.
"

# ╔═╡ 61b17eb1-5b92-4a2b-be81-5a972b682dc5
let
	f = Figure(; size = (1000, 330))
	for (j, (label, fit)) in enumerate([("direct", fit_cauchy), ("tan(π(φ - 0.5))", fit_tan)])
		ax = Axis(f[1, j]; title = label, xlabel = "Iteration", ylabel = j == 1 ? "θ" : "")
		x = draws_matrix(fit, "theta")
		for c in 1:size(x, 2)
			lines!(ax, x[:, c]; linewidth = 0.5)
		end
	end
	f
end

# ╔═╡ 3b9d1869-e2d4-4084-88e2-a6eda33edd1f
md"
(c) HMC uses a single step size and trajectory length adapted to the bulk. In the long tails of the Cauchy the posterior scale grows with ``|\theta|``, so trajectories of fixed length explore the tails slowly (and NUTS hits the maximum tree depth there). The transformed parameter ``\phi`` is uniform on (0, 1), and on Stan's unconstrained scale, ``\text{logit}(\phi)``, it has a logistic distribution: light tails and a single scale, which HMC samples easily. The draws of ``\theta = \tan(\pi(\phi - 0.5))`` are then exact transformations of well-mixing draws.
"

# ╔═╡ Cell order:
# ╠═61d109e9-cd3a-4c5a-8e26-b7f79d2d0b08
# ╠═90c40a26-7e3f-498a-88d6-5754f7f9e978
# ╠═e4049c19-d925-4728-9864-5fe660c0c42a
# ╟─1fd9d9c6-41ac-4e06-87dd-f11f962c8946
# ╟─7557600c-8d06-4db6-8506-2e4eeff64c84
# ╠═52bbc40b-f121-44ed-b84f-d389341bfd27
# ╟─e684fb4b-6b60-4ec8-b36d-6178fc33b58a
# ╟─ab1449e7-409c-46bc-934e-f1987c66c32f
# ╟─e357b27b-4085-459b-b285-ea5176bd1d6b
# ╠═814d9179-f8fe-4c9a-83fc-923fb7e2e88d
# ╟─488d407f-689f-4c89-887c-0cc883cde12e
# ╠═1d73f979-7a9f-4012-bf18-599d7a1c2330
# ╟─fa294fe7-4ac6-48db-92da-e88795c20444
# ╠═23302809-c9af-46a1-b01c-98d783d53459
# ╠═845d26f2-18aa-4ca2-ad5d-fae23170ebb0
# ╟─af7671a3-48fb-4d39-bc19-271dd3324fa0
# ╟─24c57c37-f018-40a6-befe-b28ee22ab0a7
# ╟─7ca24a7f-09e1-4d39-8764-06c5a328a9ae
# ╠═a914353d-bcb5-41a4-aca7-1c1d77753aee
# ╠═3536e098-5674-440b-b7a2-5de171157c56
# ╟─f5beb8ca-1486-4bd4-87b5-d88ad4ae1e4d
# ╠═4da9dda9-b11c-4e7e-8a5c-5331c947e0bd
# ╠═0dcda59a-777d-4d38-ad40-f7a59d5dccd7
# ╟─5eebdf78-32f5-4109-83c4-f4cc59babfdc
# ╠═7cbf2a34-d599-41f0-b345-6101bcc5458d
# ╠═7aeea257-84a8-4baf-814b-dec076fd6726
# ╠═fd206909-69b7-4e43-a4c1-2f9dd47350d6
# ╟─c64a0b4a-450d-45d1-bf22-3e6a07206945
# ╠═61b17eb1-5b92-4a2b-be81-5a972b682dc5
# ╟─3b9d1869-e2d4-4084-88e2-a6eda33edd1f
