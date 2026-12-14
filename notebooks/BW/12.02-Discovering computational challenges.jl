### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 2f98dfc3-6cf1-459c-8bf2-cfc53790773c
using Pkg

# ╔═╡ 796fe08e-8365-437d-9298-552965c312f4
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 66cfe9b9-2d8a-412b-acde-932f19408a3b
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 9759c0f0-4ba2-4902-8493-e0272e89f50e
md" ## Chapter 12.2 - Diagnosing and fixing problems with fitting: discovering computational challenges by experimenting."

# ╔═╡ 806c31c4-ae09-4ade-9428-7d07acfaab5e
md" ##### Set page layout for notebook."

# ╔═╡ 945d777e-fbe7-4885-a9cc-f267212db5b2
notebook_layout()

# ╔═╡ 5f5fb13a-5d7a-4628-8f7e-1dead7226ded
md"""
Section 12.2 of the book, following `misc/chapter_12/section_12_02` (`inits_for_optimization.R`, `logit_0.stan`): the dependence of maximum likelihood estimates of a logistic regression with only an intercept on the starting value, for iteratively weighted least squares (R's `glm`) and for Stan's L-BFGS optimizer (Figures 12.2 and 12.3).
"""

# ╔═╡ b4160857-72c8-459d-948f-17f7dd89ac0a
md"
Ten ones and five zeros; the maximum likelihood estimate is ``\text{logit}(10/15) = 0.693``.
"

# ╔═╡ f589f145-f21f-4195-91fd-64130c11d36c
begin
	y_ones = vcat(ones(Int, 10), zeros(Int, 5))
	clean_estimate = log(10 / 5)
end

# ╔═╡ 1d5602ac-8aef-48ed-83af-bc94c860d9b3
md"
R's `glm` fits by iteratively weighted least squares (Fisher scoring). For an intercept-only logistic regression each step is the weighted mean of the working response ``z = \eta + (y - \mu)/(\mu(1 - \mu))`` with weights ``\mu(1 - \mu)``, and `glm.fit` stops when the relative change of the deviance is below ``10^{-8}`` or after 25 iterations. This is a Julia version of that loop (without `glm.fit`'s step halving, which only applies when the deviance becomes infinite):
"

# ╔═╡ 54b954a3-3152-4e76-89a1-6fdd6efb7968
function irls(y, start; maxit = 25, epsilon = 1e-8)
	a = start
	dev(a) = -2 * sum(@. y * log(logistic(a)) + (1 - y) * log(1 - logistic(a)))
	devold = dev(a)
	for _ in 1:maxit
		mu = logistic(a)
		w = mu * (1 - mu)
		w == 0 && break
		z = a .+ (y .- mu) ./ w
		a = mean(z)                      # all weights are equal with only an intercept
		d = dev(a)
		(isfinite(d) && abs(d - devold) / (abs(d) + 0.1) < epsilon) && break
		devold = d
	end
	a
end;

# ╔═╡ 4b99a4c2-82c3-4967-95fe-ae86acce67b2
(start_0 = irls(y_ones, 0.0), start_2 = irls(y_ones, 2.0), start_minus_2 = irls(y_ones, -2.0), start_5 = irls(y_ones, 5.0))

# ╔═╡ 529f3178-3386-44d8-abca-33d687fbf8f0
md"
The book reports 71.9 from `glm` for start ``-2`` and ``1.5 \times 10^{15}`` for start 5: a bad starting value sends the iterations far away, where the weights are almost zero and the steps huge. Our loop shows the same breakdown; the exact values depend on the details of the implementation.
"

# ╔═╡ 31e27223-8a64-4252-843c-65fabc740374
stan_logit_0 = "
data {
  int<lower=0> N;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real a;
}
model {
  y ~ bernoulli_logit(a);
}
";

# ╔═╡ bcd77782-492d-4310-abe1-ab60d924aef9
begin
	m_logit_0 = StanModel("logit_0", stan_logit_0)
	start_grid = collect(-10:0.1:10)
	est_glm = irls.(Ref(y_ones), start_grid)
	est_stan = map(start_grid) do s
		DataFrame(stan(m_logit_0, Optimize(); data = (N = 15, y = y_ones), init = (a = s,))).a[1]
	end
	(glm_range = extrema(est_glm), stan_range = extrema(est_stan))
end

# ╔═╡ 75fd6844-b4e2-4d8e-9c3f-d5344ad4dab2
md" #### Figures 12.2 and 12.3: the estimates as a function of the starting point, and a close-up."

# ╔═╡ c7e926ac-fe7f-44ca-9cc2-4ba94826a3f7
let
	f = Figure(; size = (1000, 700))
	ax1 = Axis(f[1, 1]; title = "Iteratively weighted least squares", xlabel = "Initial value", ylabel = "Parameter estimate", yscale = log10)
	ok = est_glm .> 0
	lines!(ax1, start_grid[ok], est_glm[ok])
	ax2 = Axis(f[1, 2]; title = "Running Stan's optimizer", xlabel = "Initial value", ylabel = "Parameter estimate")
	lines!(ax2, start_grid, est_stan); ylims!(ax2, clean_estimate - 0.004, clean_estimate + 0.004)
	ax3 = Axis(f[2, 1]; title = "IWLS, close-up", xlabel = "Initial value", ylabel = "Parameter estimate")
	sel = -1.5 .<= start_grid .<= 2.2
	lines!(ax3, start_grid[sel], est_glm[sel]); ylims!(ax3, clean_estimate - 0.004, clean_estimate + 0.004)
	ax4 = Axis(f[2, 2]; title = "Stan's optimizer, close-up", xlabel = "Initial value", ylabel = "Parameter estimate")
	lines!(ax4, start_grid[sel], est_stan[sel]); ylims!(ax4, clean_estimate - 0.004, clean_estimate + 0.004)
	f
end

# ╔═╡ 75e5779b-bb46-49f2-8fa4-564865bff00b
md"
Started close enough to the mode, IWLS converges fast and precisely; from far away it breaks down. Stan's L-BFGS gets the answer to about the third decimal from every starting point in the grid: its default tolerances are looser, as a precise point estimate is not usually needed in Bayesian inference.
"

# ╔═╡ Cell order:
# ╠═2f98dfc3-6cf1-459c-8bf2-cfc53790773c
# ╠═796fe08e-8365-437d-9298-552965c312f4
# ╠═66cfe9b9-2d8a-412b-acde-932f19408a3b
# ╟─9759c0f0-4ba2-4902-8493-e0272e89f50e
# ╟─806c31c4-ae09-4ade-9428-7d07acfaab5e
# ╠═945d777e-fbe7-4885-a9cc-f267212db5b2
# ╟─5f5fb13a-5d7a-4628-8f7e-1dead7226ded
# ╟─b4160857-72c8-459d-948f-17f7dd89ac0a
# ╠═f589f145-f21f-4195-91fd-64130c11d36c
# ╟─1d5602ac-8aef-48ed-83af-bc94c860d9b3
# ╠═54b954a3-3152-4e76-89a1-6fdd6efb7968
# ╠═4b99a4c2-82c3-4967-95fe-ae86acce67b2
# ╟─529f3178-3386-44d8-abca-33d687fbf8f0
# ╠═31e27223-8a64-4252-843c-65fabc740374
# ╠═bcd77782-492d-4310-abe1-ab60d924aef9
# ╟─75fd6844-b4e2-4d8e-9c3f-d5344ad4dab2
# ╠═c7e926ac-fe7f-44ca-9cc2-4ba94826a3f7
# ╟─75e5779b-bb46-49f2-8fa4-564865bff00b
