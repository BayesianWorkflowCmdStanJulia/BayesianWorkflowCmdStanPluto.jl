### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 480abc0b-3df0-477a-be7d-dad5c1df9c29
using Pkg

# ╔═╡ 7ad8cb94-cb1d-4fdf-a91e-9141b9418d2c
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 1d3fe73e-dd13-4b42-8ec4-60eec20364dc
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 3c260dab-9348-4e90-a25b-8349a7c177d9
md" ## Chapter 9.3 - Comparing and improving models: visualizing models in relation to each other."

# ╔═╡ 1e204129-82cc-4946-8a24-7e85f12e0b87
md" ##### Set page layout for notebook."

# ╔═╡ 197efd19-2da7-48c8-b030-1dca1dff2d56
notebook_layout()

# ╔═╡ 521cb372-0b66-4cc7-ac20-4a3114ae28aa
md"""
Section 9.3 of the book: Figure 9.1, the sample and population average treatment effects (SATE and PATE) from a series of logistic regressions fit to the simulated data of Section 7.2 (the book reuses the code of `misc/chapter_07/section_07_02`), and a small multiverse analysis in the spirit of Figure 9.2, whose data are not in the book's repository.
"""

# ╔═╡ d3a6a927-4cab-426c-80fc-8b75fe865248
md"
The data of Figure 7.7: ``x`` uniform on (0, 10), treatment more likely for larger ``x``, and the binary outcome ``y > 0``. The models: (1) ``z``; (2) ``x + z``; (3) ``x * z``; (4) ``(x + x^2) * z``, with `stan_glm`-like priors. SATE and PATE are computed from the draws by averaging ``\text{logit}^{-1}(X_1\beta) - \text{logit}^{-1}(X_0\beta)`` over the sample and over the new population, ``x \sim \text{normal}(6, 2)``.
"

# ╔═╡ a501df7a-f275-4fb9-8a06-f5869f56ecd0
begin
	rng = Xoshiro(123)
	N = 200
	x = 10 .* rand(rng, N)
	z = Float64.(rand(rng, N) .< logistic.(x .- 5))
	y = 0.1 .+ 0.2 .* x .- 3 .* z .+ 0.4 .* x .* z .+ 0.5 .* randn(rng, N)
	y_binary = Int.(y .> 0)
	x_pop = 6 .+ 2 .* randn(rng, 5000)
end;

# ╔═╡ 00630b30-67ea-4f3b-8682-04ef95ef0614
stan_logistic_glm = "
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
  vector<lower=0>[K] prior_scale;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, 2.5);
  beta ~ normal(0, prior_scale);
  y ~ bernoulli_logit(alpha + X * beta);
}
";

# ╔═╡ 46351de0-ef59-4b17-9f43-56320ccc843e
begin
	designs = [
		(xx, zz) -> hcat(zz),
		(xx, zz) -> hcat(xx, zz),
		(xx, zz) -> hcat(xx, zz, xx .* zz),
		(xx, zz) -> hcat(xx, xx .^ 2, zz, xx .* zz, xx .^ 2 .* zz)]
	m_glm = StanModel("logistic_glm", stan_logistic_glm)
	function ate_draws(design, post, xx)
		β = Matrix(select(post, r"^beta\."))
		X1, X0 = design(xx, ones(length(xx))), design(xx, zeros(length(xx)))
		vec(mean(logistic.(post.alpha' .+ X1 * β') .- logistic.(post.alpha' .+ X0 * β'); dims = 1))
	end
	function fit_ate(i; scale = 2.5)
		X = designs[i](x, z)
		post = posterior_df(stan(m_glm, Sample(); seed = i,
			data = (N = N, K = size(X, 2), X = X, y = y_binary, prior_scale = scale ./ vec(std(X; dims = 1)))))
		(sate = ate_draws(designs[i], post, x), pate = ate_draws(designs[i], post, x_pop))
	end
end;

# ╔═╡ 7c22a7cc-bd78-4873-a654-677d7514111a
ates = [fit_ate(i) for i in 1:4];

# ╔═╡ f5f4b7af-9389-4491-8247-2915717d53ed
md" #### Figure 9.1: estimates with ±1 and ±2 posterior standard deviations."

# ╔═╡ 3bd99e2c-f5d1-43c7-ac40-bc6b3f9fc32c
let
	f = Figure(; size = (650, 420))
	ax = Axis(f[1, 1]; xlabel = "Model", ylabel = "Estimated treatment effects", xticks = 1:4)
	for (key, color, shift) in [(:pate, :red, -0.05), (:sate, :blue, 0.05)]
		m = [mean(getfield(a, key)) for a in ates]; s = [std(getfield(a, key)) for a in ates]
		xs = (1:4) .+ shift
		rangebars!(ax, xs, m .- 2s, m .+ 2s; color, linewidth = 1)
		rangebars!(ax, xs, m .- s, m .+ s; color, linewidth = 4)
		scatter!(ax, xs, m; color, label = uppercase(string(key)))
	end
	hlines!(ax, [0]; color = :grey, linestyle = :dash)
	axislegend(ax; position = :rt)
	f
end

# ╔═╡ 6dc0a955-e656-4056-9dc4-3678d5b59bba
DataFrame([(model = i, SATE = mean(a.sate), SATE_sd = std(a.sate), PATE = mean(a.pate), PATE_sd = std(a.pate)) for (i, a) in enumerate(ates)])

# ╔═╡ 329bed39-219f-4634-86c5-e2ee1bc67520
md"
The simple comparison (model 1) is far off, because the treated units have larger ``x``; adjusting for ``x`` (model 2) changes the estimates the most, and further terms change them little. The point of the display is to see how the inference moves as information is added, not to pick a model.
"

# ╔═╡ 1e2a2509-3f01-475d-a419-8589dab7df4f
md" ### A small multiverse."

# ╔═╡ 60b354a5-008e-43f6-8563-aa3ff467c62c
md"
The same four models, each with three prior scales for the coefficients (0.5, 2.5 and 10 divided by the predictor's sd), and the posterior probability that the PATE is negative and its posterior mean. If the conclusion is the same across the reasonable models, choosing the \"best\" one matters less.
"

# ╔═╡ cf6c2e1c-f012-430e-b0fb-1d35ad1a6963
multiverse = DataFrame(reduce(vcat, map(1:4) do i
	map([0.5, 2.5, 10.0]) do s
		a = s == 2.5 ? ates[i] : fit_ate(i; scale = s)
		(model = i, prior_scale = s, PATE = mean(a.pate), pr_PATE_negative = mean(a.pate .< 0))
	end
end))

# ╔═╡ 6616ce3f-15f1-4530-9258-4c61328326a7
let
	f = Figure(; size = (700, 330))
	ax = Axis(f[1, 1]; xlabel = "Model", ylabel = "Prior scale", xticks = 1:4, yticks = (1:3, ["0.5", "2.5", "10"]),
		title = "Pr(PATE < 0)")
	M = reshape(multiverse.pr_PATE_negative, 3, 4)'
	hm = heatmap!(ax, 1:4, 1:3, M; colormap = :viridis, colorrange = (0, 1))
	for i in 1:4, j in 1:3
		text!(ax, i, j; text = string(round(M[i, j]; digits = 2)), align = (:center, :center), color = :white)
	end
	Colorbar(f[1, 2], hm)
	f
end

# ╔═╡ c535b671-abb4-4c35-8fcf-71f7a399bea8
md"
Only the unadjusted comparison disagrees; all the adjusted models, under all three priors, agree that the treatment lowers the probability of a positive outcome in the new population.
"

# ╔═╡ Cell order:
# ╠═480abc0b-3df0-477a-be7d-dad5c1df9c29
# ╠═7ad8cb94-cb1d-4fdf-a91e-9141b9418d2c
# ╠═1d3fe73e-dd13-4b42-8ec4-60eec20364dc
# ╟─3c260dab-9348-4e90-a25b-8349a7c177d9
# ╟─1e204129-82cc-4946-8a24-7e85f12e0b87
# ╠═197efd19-2da7-48c8-b030-1dca1dff2d56
# ╟─521cb372-0b66-4cc7-ac20-4a3114ae28aa
# ╟─d3a6a927-4cab-426c-80fc-8b75fe865248
# ╠═a501df7a-f275-4fb9-8a06-f5869f56ecd0
# ╠═00630b30-67ea-4f3b-8682-04ef95ef0614
# ╠═46351de0-ef59-4b17-9f43-56320ccc843e
# ╠═7c22a7cc-bd78-4873-a654-677d7514111a
# ╟─f5f4b7af-9389-4491-8247-2915717d53ed
# ╠═3bd99e2c-f5d1-43c7-ac40-bc6b3f9fc32c
# ╠═6dc0a955-e656-4056-9dc4-3678d5b59bba
# ╟─329bed39-219f-4634-86c5-e2ee1bc67520
# ╟─1e2a2509-3f01-475d-a419-8589dab7df4f
# ╟─60b354a5-008e-43f6-8563-aa3ff467c62c
# ╠═cf6c2e1c-f012-430e-b0fb-1d35ad1a6963
# ╠═6616ce3f-15f1-4530-9258-4c61328326a7
# ╟─c535b671-abb4-4c35-8fcf-71f7a399bea8
