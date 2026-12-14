### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 5dce6e5d-a471-4356-b16a-ce7231f41e49
using Pkg

# ╔═╡ a1274018-017d-4580-8617-6d4761cd7f0f
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ e0f455e0-e544-414f-a43a-5f84b0a41402
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 2e40b40d-3369-4e3b-8c82-435ef5b0d0c5
md" ## Chapter 8.5 - Visualizing and checking fitted models: influence of likelihood and prior information."

# ╔═╡ 4acf7abc-d906-4160-8e15-243aad62aded
md" ##### Set page layout for notebook."

# ╔═╡ cf14590e-03c7-41a7-b5a5-98fbace25248
notebook_layout()

# ╔═╡ 5843381e-d952-473d-b171-3fe35e322283
md"""
Section 8.5 of the book: power-scaling prior and likelihood sensitivity (Figure 8.11) for a linear regression of the sleep study data, a static sensitivity analysis with importance reweighting, the implied prior on ``R^2`` (Figure 8.13), and the scale of a t distribution. The book uses the `priorsense` R package; the power scaling is done here directly with `importance_weights`. The sensitivity measure is a simpler one than `priorsense`'s.
"""

# ╔═╡ 5032670d-f77f-4b58-83ee-92796d5ae67e
md" ### Power-scaling sensitivity (Figure 8.11)."

# ╔═╡ b25c254e-6120-4f0d-80bd-23d74b9a36af
md"
As in the book's sleep study case (Chapter 17): reaction times from day 2 on, with days counted from day 2, and a linear regression with priors normal(250, 100) on the intercept at the mean number of days, exponential(0.02) on ``\sigma``, and either normal(0, 20) (weakly informative) or normal(0, 1) (narrow) on the slope. `b_Intercept` is the intercept at day 0, as in `brms`.
"

# ╔═╡ 06fac826-2707-4238-a458-530a76c96a5d
begin
	sleep = filter(:days => >=(2), CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame))
	sleep.days .-= 2
	nrow(sleep)
end

# ╔═╡ 066ea46e-bdef-41ca-a305-706a9ed15b1e
stan_sleep_lin = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
  real<lower=0> slope_sd;
}
transformed data {
  real x_mean = mean(x);
}
parameters {
  real Intercept;          // at the mean of x
  real b_Days;
  real<lower=0> sigma;
}
model {
  target += normal_lpdf(Intercept | 250, 100) + normal_lpdf(b_Days | 0, slope_sd) + exponential_lpdf(sigma | 0.02);
  y ~ normal(Intercept + b_Days * (x - x_mean), sigma);
}
generated quantities {
  real b_Intercept = Intercept - b_Days * x_mean;
  real log_prior = normal_lpdf(Intercept | 250, 100) + normal_lpdf(b_Days | 0, slope_sd) + exponential_lpdf(sigma | 0.02);
  real log_lik = normal_lpdf(y | Intercept + b_Days * (x - x_mean), sigma);
}
";

# ╔═╡ ef45ba2f-7a1b-40fe-8df9-1918e0c34bba
begin
	m_sleep = StanModel("sleep_lin", stan_sleep_lin)
	sleep_fits = Dict(label => posterior_df(stan(m_sleep, Sample(); seed = 1,
			data = (N = nrow(sleep), x = Float64.(sleep.days), y = Float64.(sleep.reaction), slope_sd = sd)))
		for (label, sd) in [("weakly informative", 20.0), ("narrow", 1.0)])
	DataFrame([(prior = l, b_Intercept = mean(p.b_Intercept), b_Days = mean(p.b_Days), b_Days_sd = std(p.b_Days),
		sigma = mean(p.sigma)) for (l, p) in sleep_fits])
end

# ╔═╡ 9cd1fb85-9adc-4f74-81ad-bdc4689365eb
md"
Power scaling a component by ``\alpha`` multiplies the posterior by that component to the power ``\alpha - 1``, so the draws can be reweighted with log ratios ``(\alpha - 1) \log p(\theta)`` for the prior and ``(\alpha - 1) \log p(y | \theta)`` for the likelihood. Pareto smoothing stabilizes the weights, and its k tells whether the reweighting can be trusted (k < 0.7).
"

# ╔═╡ 26ccc211-d3f9-402d-bc09-c12d765f8756
powerscale(post, component, α) = importance_weights((α - 1) .* (component == :prior ? post.log_prior : post.log_lik));

# ╔═╡ 54eb6b61-be1f-48ba-8b60-94e3c58c7f32
let
	vars = [:b_Days, :b_Intercept, :sigma]
	f = Figure(; size = (1100, 620))
	for (row, label) in enumerate(["weakly informative", "narrow"])
		post = sleep_fits[label]
		Label(f[row, 0], label; rotation = π / 2, tellheight = false)
		for (j, v) in enumerate(vars)
			ax = Axis(f[row, j]; title = row == 1 ? string(v) : "")
			hideydecorations!(ax)
			for (α, color) in [(0.8, :red), (1.0, :black), (1.25, :blue)]
				w, k = powerscale(post, :prior, α)
				d = kde(post[:, v]; weights = Weights(w))
				lines!(ax, d.x, d.density; color, label = "α = $α" * (α == 1 ? "" : ", k = $(round(k; digits = 2))"))
			end
			axislegend(ax; position = :rt, labelsize = 10)
		end
	end
	f
end

# ╔═╡ 2e69ff86-5c6a-4bb4-9234-358befbc4e61
md"
A simple numerical summary: the change in the posterior mean between ``\alpha = 0.8`` and ``\alpha = 1.25``, in posterior standard deviations, for prior and for likelihood power scaling. Sensitivity to both suggests prior-data conflict.
"

# ╔═╡ 1436804f-6428-4cf6-b29b-e6deed258d46
DataFrame(reduce(vcat, map(collect(sleep_fits)) do (label, post)
	map([:b_Intercept, :b_Days, :sigma]) do v
		shift(c) = (sum(powerscale(post, c, 1.25)[1] .* post[:, v]) - sum(powerscale(post, c, 0.8)[1] .* post[:, v])) / std(post[:, v])
		ps, ls = shift(:prior), shift(:likelihood)
		(prior = label, variable = v, prior_sensitivity = round(ps; digits = 3), likelihood_sensitivity = round(ls; digits = 3),
		 diagnosis = abs(ps) > 0.1 && abs(ls) > 0.1 ? "possible prior-data conflict" : abs(ps) > 0.1 ? "prior sensitive" : "-")
	end
end))

# ╔═╡ bf76aa84-cc65-41bb-8821-fb5aadd5cdbb
md"
With the weakly informative prior the posterior hardly changes. With the narrow normal(0, 1) prior on the slope (the data say about 11 ms per day), the posterior slope is pulled to about 2, and the slope, the intercept and ``\sigma`` (which absorbs the misfit) are all sensitive to both prior and likelihood: a prior-data conflict.
"

# ╔═╡ 11e51b09-da40-4a9b-8b34-738ae310f20e
md" ### Static sensitivity analysis and reweighting."

# ╔═╡ 827bdd99-7e67-49d0-bed7-0764a18a66e7
md"
Plotting a quantity of interest against a parameter shows how a change in the prior for that parameter would move the inference: a new prior reweights the points. For the 8 schools with a flat prior on ``\tau``, the effects in schools A and C against ``\tau``; then the weights for two other priors on ``\tau``.
"

# ╔═╡ 181f70f1-603d-487b-9281-0617c573e11a
stan_schools = "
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
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 13989205-46ee-4f95-9bab-56b699021be0
begin
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	post_s = posterior_df(stan(StanModel("schools", stan_schools), Sample(; num_samples = 4000, delta = 0.95); seed = 1,
		data = (J = 8, y = schools.y, sigma = schools.sigma)))
	let
		f = Figure(; size = (1000, 400))
		for (j, s) in enumerate([1, 3])
			ax = Axis(f[1, j]; xlabel = "τ", ylabel = "θ$(s) (school $(schools.school[s]))")
			scatter!(ax, post_s.tau, post_s[:, "theta.$s"]; markersize = 2, color = (:black, 0.3))
			xlims!(ax, 0, 40)
		end
		f
	end
end

# ╔═╡ 7fcca878-b345-4f8b-986a-26449fb28ea7
DataFrame(map([("flat (as fitted)", τ -> 0.0), ("half-normal(0, 5)", τ -> logpdf(Normal(0, 5), τ)),
		("half-Cauchy(0, 25)", τ -> logpdf(Cauchy(0, 25), τ))]) do (prior, logp)
	w, k = importance_weights(logp.(post_s.tau))
	(prior_on_tau = prior, E_tau = sum(w .* post_s.tau), E_theta_A = sum(w .* post_s[:, "theta.1"]),
	 E_theta_C = sum(w .* post_s[:, "theta.3"]), pareto_k = k)
end)

# ╔═╡ 1953cfdf-6349-4cdf-996a-a9a06e3c0212
md"
A tighter prior on ``\tau`` pulls school A down toward the average and school C up, as the scatterplots predict: the estimates depend on ``\tau`` in opposite directions.
"

# ╔═╡ 61b6fa43-064c-43de-94de-5b80eb7946d3
md" ### Weak priors on coefficients can be a strong prior on ``R^2`` (Figure 8.13)."

# ╔═╡ d5c2f68d-e347-4ee9-8fff-96fc927bafdd
md"
Prior predictive simulation of the Bayesian ``R^2 = \text{var}(X\beta) / (\text{var}(X\beta) + \sigma^2)`` for 26 standardized predictors and 300 observations, with the outcome on a unit scale and ``\sigma \sim \text{exponential}(1)``: (a) independent normal(0, 2.5) priors, like the default of `stan_glm`; (b) normal priors scaled with the number of predictors, sd ``\sqrt{0.3/26}``; (c) a regularized horseshoe with 6 expected relevant predictors. (The book also shows the posteriors for the student grades data of Chapter 28.)
"

# ╔═╡ 0f9d6c2d-6706-441a-9533-509dfc6d7403
function prior_R2(draw_beta; n = 300, p = 26, S = 4000, rng = Xoshiro(4))
	X = randn(rng, n, p)
	map(1:S) do _
		σ = rand(rng, Exponential(1))
		μ = X * draw_beta(rng, p, σ, n)
		var(μ) / (var(μ) + σ^2)
	end
end;

# ╔═╡ cbf32828-6717-48b2-bfa6-9613120cf873
begin
	horseshoe(rng, p, σ, n; p0 = 6) = begin
		τ = p0 / (p - p0) * σ / sqrt(n) * abs(rand(rng, Cauchy()))
		λ = abs.(rand(rng, Cauchy(), p))
		c2 = 2.5^2 * rand(rng, InverseGamma(2, 2))
		λt = sqrt.(c2 .* λ .^ 2 ./ (c2 .+ τ^2 .* λ .^ 2))
		τ .* λt .* randn(rng, p)
	end
	priors_R2 = [("(a) normal(0, 2.5)", (rng, p, σ, n) -> 2.5 .* randn(rng, p)),
		("(b) normal(0, √(0.3/26))", (rng, p, σ, n) -> sqrt(0.3 / p) .* randn(rng, p)),
		("(c) regularized horseshoe", horseshoe)]
	let
		f = Figure(; size = (1000, 320))
		for (j, (label, draw)) in enumerate(priors_R2)
			ax = Axis(f[1, j]; title = label, xlabel = "Bayesian R²")
			hist!(ax, prior_R2(draw); bins = 40, color = (:steelblue, 0.7))
			hideydecorations!(ax); xlims!(ax, 0, 1)
		end
		f
	end
end

# ╔═╡ 381e82f4-a628-4853-8193-d0d5a1029d5c
md"
Each coefficient's normal(0, 2.5) prior looks weak, but together they say that ``R^2`` is almost certainly close to 1. Scaling the priors with the number of predictors, or a horseshoe, gives a prior on ``R^2`` that leaves room for a weak fit.
"

# ╔═╡ 0213e0d5-aba4-44f5-a6f9-7b7fcf3f82f9
md" ### Priors need to be understood jointly: the scale of a t distribution."

# ╔═╡ 60d8aa6f-2f33-4a6a-ab27-b4d22469c8b1
md"
For ``t_\nu(\mu, \sigma)`` the standard deviation is ``\sigma \sqrt{\nu/(\nu - 2)}``, so for small ``\nu`` the same prior on ``\sigma`` means larger residual variation than in a normal model:
"

# ╔═╡ bdd943ef-4946-40ba-88ac-101704bd4adb
DataFrame(nu = [3, 4, 5, 10, 30], sd_over_sigma = round.(sqrt.([3, 4, 5, 10, 30] ./ ([3, 4, 5, 10, 30] .- 2)); digits = 2))

# ╔═╡ Cell order:
# ╠═5dce6e5d-a471-4356-b16a-ce7231f41e49
# ╠═a1274018-017d-4580-8617-6d4761cd7f0f
# ╠═e0f455e0-e544-414f-a43a-5f84b0a41402
# ╟─2e40b40d-3369-4e3b-8c82-435ef5b0d0c5
# ╟─4acf7abc-d906-4160-8e15-243aad62aded
# ╠═cf14590e-03c7-41a7-b5a5-98fbace25248
# ╟─5843381e-d952-473d-b171-3fe35e322283
# ╟─5032670d-f77f-4b58-83ee-92796d5ae67e
# ╟─b25c254e-6120-4f0d-80bd-23d74b9a36af
# ╠═06fac826-2707-4238-a458-530a76c96a5d
# ╠═066ea46e-bdef-41ca-a305-706a9ed15b1e
# ╠═ef45ba2f-7a1b-40fe-8df9-1918e0c34bba
# ╟─9cd1fb85-9adc-4f74-81ad-bdc4689365eb
# ╠═26ccc211-d3f9-402d-bc09-c12d765f8756
# ╠═54eb6b61-be1f-48ba-8b60-94e3c58c7f32
# ╟─2e69ff86-5c6a-4bb4-9234-358befbc4e61
# ╠═1436804f-6428-4cf6-b29b-e6deed258d46
# ╟─bf76aa84-cc65-41bb-8821-fb5aadd5cdbb
# ╟─11e51b09-da40-4a9b-8b34-738ae310f20e
# ╟─827bdd99-7e67-49d0-bed7-0764a18a66e7
# ╠═181f70f1-603d-487b-9281-0617c573e11a
# ╠═13989205-46ee-4f95-9bab-56b699021be0
# ╠═7fcca878-b345-4f8b-986a-26449fb28ea7
# ╟─1953cfdf-6349-4cdf-996a-a9a06e3c0212
# ╟─61b6fa43-064c-43de-94de-5b80eb7946d3
# ╟─d5c2f68d-e347-4ee9-8fff-96fc927bafdd
# ╠═0f9d6c2d-6706-441a-9533-509dfc6d7403
# ╠═cbf32828-6717-48b2-bfa6-9613120cf873
# ╟─381e82f4-a628-4853-8193-d0d5a1029d5c
# ╟─0213e0d5-aba4-44f5-a6f9-7b7fcf3f82f9
# ╟─60d8aa6f-2f33-4a6a-ab27-b4d22469c8b1
# ╠═bdd943ef-4946-40ba-88ac-101704bd4adb
