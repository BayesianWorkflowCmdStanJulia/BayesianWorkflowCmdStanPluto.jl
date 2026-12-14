### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ a3c6fb36-879d-42a3-949b-456cee577bc1
using Pkg

# ╔═╡ 184fe139-517b-43a7-94d3-668ca3cd3ac3
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 35b3a313-74c4-44d4-bd11-652644506ea4
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ fca5778d-c56f-4140-85f0-e7f106ad9222
md" ## Chapter 5.10 - Building statistical models: tail behavior and how the prior and likelihood combine."

# ╔═╡ ef65357b-79cc-4980-b760-37264fd26cfb
md" ##### Set page layout for notebook."

# ╔═╡ 7d493d00-19bd-4cb0-9e23-38b14b316946
notebook_layout()

# ╔═╡ c12032f7-9b7e-41ec-91cf-7657396c9229
md"""
Section 5.10 of the book, following `misc/chapter_05/section_05_10` and its three Stan programs: logistic priors on the logit scale (Figure 5.9), prior-likelihood conflict with a normal prior (Figure 5.10), a Cauchy prior (Figures 5.11 and 5.12), and a model with a bias term (Figure 5.13).
"""

# ╔═╡ 178797a6-b9b3-4cdc-8d65-ae217e85e87b
md" ### Priors under transformation of parameters: Figure 5.9."

# ╔═╡ bf2de9a1-adb9-4c16-9614-977e3f126a47
md"
A logistic(0, ``\sigma``) prior on ``\phi = \text{logit}(p)`` and the implied prior on ``p``. ``\sigma = 1`` gives a uniform prior on ``p``; for ``\sigma = 4`` the prior looks weak on the logit scale but piles up its mass near 0 and 1 on the probability scale.
"

# ╔═╡ 59c7e230-669e-41a9-b5db-87e855c6d1ff
let
	φ = range(-20, 20; length = 2000)
	p = range(0.01, 0.99; length = 500)
	f = Figure(; size = (900, 900))
	Label(f[0, 1], "Logit scale"); Label(f[0, 2], "Probability scale")
	for (i, σ) in enumerate((0.25, 0.5, 1, 2, 4))
		ax = Axis(f[i, 1]; ylabel = "σ = $σ", xlabel = i == 5 ? "φ" : "")
		hideydecorations!(ax; label = false)
		lines!(ax, φ, pdf.(Logistic(0, σ), φ); color = :black)
		ax = Axis(f[i, 2]; xlabel = i == 5 ? "p" : "")
		hideydecorations!(ax)
		lines!(ax, p, pdf.(Logistic(0, σ), log.(p ./ (1 .- p))) ./ (p .* (1 .- p)); color = :black)
	end
	f
end

# ╔═╡ add23d5a-4e96-46d6-b93a-c28cbaee678b
md" ### Prior-likelihood conflict in a simple linear model."

# ╔═╡ daf73e65-490b-4305-a12e-d7b2ef4d6f05
md"
``N = 100`` observations ``y_i \sim \text{normal}(\theta, \sigma)`` with ``\sigma = 10``, so that ``\sigma / \sqrt{N} = 1`` and prior and data carry equal information, and ``\theta \sim \text{normal}(0, 1)``. As in the book's code the simulated data are shifted to have mean exactly 2, and later 10.
"

# ╔═╡ cfc2fb17-d26c-4df2-a4cc-c8ab943e0fb3
begin
	y_sim = let y = 2 .+ 10 .* randn(Xoshiro(123), 100)
		(y .- mean(y)) ./ std(y) .* 10
	end
	with_mean(ybar) = (N = 100, y = y_sim .+ ybar)
end;

# ╔═╡ 15cf13cc-97a7-4367-a751-8cefc829970b
stan_normal = "
data {
  int N;
  vector[N] y;
}
parameters {
  real theta;
  real<lower=0> sigma;
}
model {
  theta ~ normal(0, 1);
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 088af6a3-8509-4748-ab7c-f0515116bccf
stan_cauchy = "
data {
  int N;
  vector[N] y;
}
parameters {
  real theta;
  real<lower=0> sigma;
}
model {
  theta ~ cauchy(0, 1);
  y ~ normal(theta, sigma);
}
";

# ╔═╡ eb9d368a-ff78-48ed-a99f-05871fbabf02
stan_bias = "
data {
  int N;
  vector[N] y;
}
parameters {
  real theta, bias;
  real<lower=0> sigma;
}
model {
  theta ~ normal(0, 1);
  y ~ normal(theta + bias, sigma);
  bias ~ cauchy(0, 0.1);
}
";

# ╔═╡ dac43816-8784-4f36-86ed-1abd8a61a78a
begin
	m_normal = StanModel("normal_prior", stan_normal)
	m_cauchy = StanModel("cauchy_prior", stan_cauchy)
	m_bias = StanModel("bias", stan_bias)
end;

# ╔═╡ df441ab5-249e-49c7-905c-a0c029bc6ced
summ(fit, pars) = fit_summary(fit, pars)[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%")]];

# ╔═╡ d59ae882-6419-4ff3-a510-8f9ae09c4ac6
let
	rows = map((2, 10)) do ybar
		post = posterior_df(stan(m_normal, Sample(); data = with_mean(ybar), seed = 1)).theta
		(ybar = ybar, mean = mean(post), sd = std(post), analytic_mean = ybar / 2, analytic_sd = sqrt(0.5))
	end
	DataFrame(rows)
end

# ╔═╡ 8dea5ee9-ec48-4f8a-bb42-bac8cea7173c
md"
The posterior is normal(``0.5 \bar{y}, 0.71``) in both cases. For ``\bar{y} = 10`` the posterior, centered at 5, contradicts both the prior and the likelihood, but nothing in the posterior itself signals the conflict.
"

# ╔═╡ cb96a46f-9531-431c-b533-3c49ef43746a
function conflict_plot(prior, ybar, title; xr = (-4.1, ybar + 4.1))
	θ = range(xr...; length = 1000)
	post = pdf.(prior, θ) .* pdf.(Normal(ybar, 1), θ)
	post ./= sum(post) * step(θ)
	ax_fig = Figure(; size = (650, 280))
	ax = Axis(ax_fig[1, 1]; title, xlabel = "θ")
	hideydecorations!(ax)
	lines!(ax, θ, pdf.(prior, θ); color = :black, label = "prior")
	lines!(ax, θ, pdf.(Normal(ybar, 1), θ); color = :grey, label = "likelihood")
	lines!(ax, θ, post; color = :red, label = "posterior")
	axislegend(ax; position = :lt)
	ax_fig
end;

# ╔═╡ 182e6686-0828-49be-b0c2-b4716bd752e5
md" #### Figure 5.10: normal prior, ``\bar{y} = 2`` and ``\bar{y} = 10``."

# ╔═╡ ecb4b440-d051-4ea6-bc32-0ecae0a9d329
conflict_plot(Normal(0, 1), 2, "(a) normal prior, ȳ = 2")

# ╔═╡ 8ce44bd1-17cb-482e-b6fc-43d3253deb15
conflict_plot(Normal(0, 1), 10, "(b) normal prior, ȳ = 10")

# ╔═╡ 98e66d52-8155-47c3-9ad1-14eca935ed3f
md"
With a Cauchy(0, 1) prior, the book gives posterior mean 1.3 and sd 0.9 for ``\bar{y} = 2``, and mean 9.8 and sd 1.0 for ``\bar{y} = 10``: when the data conflict with the prior, the long-tailed prior gives way.
"

# ╔═╡ bb94d489-448b-4182-a57f-6ec6d4047254
vcat([insertcols!(summ(stan(m_cauchy, Sample(); data = with_mean(ybar), seed = 1), [:theta]), 1, :ybar => ybar)
	for ybar in (2, 10)]...)

# ╔═╡ 6f21b5a4-3f5c-449a-8262-c3ba3cc96aac
md" #### Figure 5.11: Cauchy prior, ``\bar{y} = 2`` and ``\bar{y} = 10``."

# ╔═╡ e49fa47e-c174-410f-a31f-39d5c43fd02d
conflict_plot(Cauchy(0, 1), 2, "(a) Cauchy prior, ȳ = 2")

# ╔═╡ 2c345bec-edc4-4201-abbb-eaf8d9f7bff5
conflict_plot(Cauchy(0, 1), 10, "(b) Cauchy prior, ȳ = 10")

# ╔═╡ 3867c341-054f-442a-af57-b3e9ef44c4bc
md" #### Figure 5.12: the shrinkage factor ``1 - E(\theta|y)/\bar{y}``, computed on a grid as in the book's code."

# ╔═╡ b6d786fd-26a1-462d-b943-5f662a825318
function post_mean_cauchy(ybar)
	θ = range(-5, ybar + 5; step = 0.01)
	w = pdf.(Cauchy(0, 1), θ) .* pdf.(Normal(ybar, 1), θ)
	sum(w .* θ) / sum(w)
end;

# ╔═╡ ff87b7fc-8a7e-484f-ab37-67a70200baa6
let
	ys = range(0.05, 10; step = 0.05)
	f = Figure(; size = (700, 330))
	ax = Axis(f[1, 1]; xlabel = "ȳ", ylabel = "Shrinkage factor")
	hlines!(ax, [0.5]; color = :black)
	lines!(ax, ys, 1 .- post_mean_cauchy.(ys) ./ ys; color = :red)
	text!(ax, 7, 0.45; text = "normal-normal model")
	text!(ax, 7, 0.1; text = "normal-Cauchy model", color = :red)
	ylims!(ax, 0, 0.55)
	f
end

# ╔═╡ 9ba5cf4e-2d9b-4af2-8f48-c7699ecde81c
md" ### Adding a bias term."

# ╔═╡ a0d4a8c6-9cc0-42af-8381-4a72106e37df
md"
``y \sim \text{normal}(\theta + \text{bias}, \sigma)`` with ``\theta \sim \text{normal}(0, 1)`` and ``\text{bias} \sim \text{Cauchy}(0, 0.1)``. The book gives, for ``\bar{y} = 2``, posterior means 0.9 for ``\theta`` and 0.2 for the bias (sd 0.6); for ``\bar{y} = 10``, 0.2 and 9.6.
"

# ╔═╡ ad8bd7bb-f9e8-44cc-bc7d-5ecbcac19529
vcat([insertcols!(summ(stan(m_bias, Sample(); data = with_mean(ybar), seed = 1), [:theta, :bias]), 1, :ybar => ybar)
	for ybar in (2, 10)]...)

# ╔═╡ 63835038-d0ea-4ff7-8e0d-04b2e9d1d126
md" #### Figure 5.13: posterior means of ``\theta`` and the bias as functions of ``\bar{y}``."

# ╔═╡ 8f5b716d-457a-4acd-a065-d2430bbd3d11
bias_grid = let
	rows = map(0.5:0.5:10) do ybar
		post = posterior_df(stan(m_bias, Sample(; num_samples = 2500); data = with_mean(ybar), seed = 1))
		(ybar = ybar, theta = mean(post.theta), bias = mean(post.bias))
	end
	DataFrame(rows)
end;

# ╔═╡ 463977fe-280e-4cd4-84ed-8b704b7d10c3
let
	f = Figure(; size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "ȳ", ylabel = "Posterior mean")
	lines!(ax, [0; bias_grid.ybar], [0; bias_grid.theta]; color = :black, label = "θ")
	lines!(ax, [0; bias_grid.ybar], [0; bias_grid.bias]; color = :red, label = "bias")
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 36cbcb14-b785-42e2-9dc8-fe0c92d0ebeb
md"
``E(\theta | y)`` first grows with ``\bar{y}`` and then falls back toward 0: once the data are far from the prior, the discrepancy is attributed to the bias.
"

# ╔═╡ Cell order:
# ╠═a3c6fb36-879d-42a3-949b-456cee577bc1
# ╠═184fe139-517b-43a7-94d3-668ca3cd3ac3
# ╠═35b3a313-74c4-44d4-bd11-652644506ea4
# ╟─fca5778d-c56f-4140-85f0-e7f106ad9222
# ╟─ef65357b-79cc-4980-b760-37264fd26cfb
# ╠═7d493d00-19bd-4cb0-9e23-38b14b316946
# ╟─c12032f7-9b7e-41ec-91cf-7657396c9229
# ╟─178797a6-b9b3-4cdc-8d65-ae217e85e87b
# ╟─bf2de9a1-adb9-4c16-9614-977e3f126a47
# ╠═59c7e230-669e-41a9-b5db-87e855c6d1ff
# ╟─add23d5a-4e96-46d6-b93a-c28cbaee678b
# ╟─daf73e65-490b-4305-a12e-d7b2ef4d6f05
# ╠═cfc2fb17-d26c-4df2-a4cc-c8ab943e0fb3
# ╠═15cf13cc-97a7-4367-a751-8cefc829970b
# ╠═088af6a3-8509-4748-ab7c-f0515116bccf
# ╠═eb9d368a-ff78-48ed-a99f-05871fbabf02
# ╠═dac43816-8784-4f36-86ed-1abd8a61a78a
# ╠═df441ab5-249e-49c7-905c-a0c029bc6ced
# ╠═d59ae882-6419-4ff3-a510-8f9ae09c4ac6
# ╟─8dea5ee9-ec48-4f8a-bb42-bac8cea7173c
# ╠═cb96a46f-9531-431c-b533-3c49ef43746a
# ╟─182e6686-0828-49be-b0c2-b4716bd752e5
# ╠═ecb4b440-d051-4ea6-bc32-0ecae0a9d329
# ╠═8ce44bd1-17cb-482e-b6fc-43d3253deb15
# ╟─98e66d52-8155-47c3-9ad1-14eca935ed3f
# ╠═bb94d489-448b-4182-a57f-6ec6d4047254
# ╟─6f21b5a4-3f5c-449a-8262-c3ba3cc96aac
# ╠═e49fa47e-c174-410f-a31f-39d5c43fd02d
# ╠═2c345bec-edc4-4201-abbb-eaf8d9f7bff5
# ╟─3867c341-054f-442a-af57-b3e9ef44c4bc
# ╠═b6d786fd-26a1-462d-b943-5f662a825318
# ╠═ff87b7fc-8a7e-484f-ab37-67a70200baa6
# ╟─9ba5cf4e-2d9b-4af2-8f48-c7699ecde81c
# ╟─a0d4a8c6-9cc0-42af-8381-4a72106e37df
# ╠═ad8bd7bb-f9e8-44cc-bc7d-5ecbcac19529
# ╟─63835038-d0ea-4ff7-8e0d-04b2e9d1d126
# ╠═8f5b716d-457a-4acd-a065-d2430bbd3d11
# ╠═463977fe-280e-4cd4-84ed-8b704b7d10c3
# ╟─36cbcb14-b785-42e2-9dc8-fe0c92d0ebeb
