### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ f4220bf0-3787-469d-9bd6-8c7a1b33f8fd
using Pkg

# ╔═╡ e110482a-1751-4b5d-a1a5-fd770eec4319
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ a4434205-5591-45b4-826e-6d8d87a65c80
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 8b9a16fd-99b0-4662-ac61-5df84a92bfa2
md" ## Chapter 8.4 - Visualizing and checking fitted models: the influence of individual data points."

# ╔═╡ 93813b85-22b1-4a9d-82ad-7ce7b2dbef30
md" ##### Set page layout for notebook."

# ╔═╡ a7559ccc-0420-48de-9832-fd300a93fc75
notebook_layout()

# ╔═╡ 16be13a8-e0ba-4eed-a194-afee1def0ee5
md"""
Section 8.4 of the book: pointwise LOO comparison of two logistic regressions for the arsenic wells data (Figure 8.10), following `misc/chapter_08/section_08_04/arsenic_loo.R`, and a simulated example of the influence of moving and of removing a data point in a linear regression, written from the text.
"""

# ╔═╡ b0531164-ab52-4993-b937-63d3db5d914f
md" ### Pointwise LOO comparison: switching wells in Bangladesh."

# ╔═╡ 4b447ac3-1b2e-4785-b591-90382606bdaa
begin
	wells = CSV.read(bw_datadir("arsenic", "wells.csv"), DataFrame)
	first(wells, 4)
end

# ╔═╡ 048fd083-94f9-4df9-b60c-87b9282703ca
md"
Model 1: `switch ~ dist100 + arsenic`; model 2: `switch ~ dist100 + log10(arsenic)`, logistic regressions with priors like those of `stan_glm`. The log likelihood matrix (4000 draws × 3020 households) is computed in Julia from the draws.
"

# ╔═╡ e5efb215-39ab-4b64-ad26-24b9ae3fb19f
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

# ╔═╡ 52ae1243-4491-4f55-9401-a620acc0547e
function fit_logistic(X, y; seed = 1)
	post = posterior_df(stan(StanModel("logistic_glm", stan_logistic_glm), Sample(); seed,
		data = (N = length(y), K = size(X, 2), X = X, y = y, prior_scale = 2.5 ./ vec(std(X; dims = 1)))))
	β = Matrix(select(post, r"^beta\."))
	η = post.alpha' .+ X * β'                       # observations × draws
	ll = permutedims(@. ifelse($(y) == 1, -log1p(exp(-η)), -log1p(exp(η))))
	(post = post, log_lik = ll)
end;

# ╔═╡ 5b7a8a3e-5531-4090-b4f8-368ba433d23a
begin
	fit1 = fit_logistic(hcat(wells.dist100, wells.arsenic), wells.switch)
	fit2 = fit_logistic(hcat(wells.dist100, log10.(wells.arsenic)), wells.switch)
	loo1, loo2 = psisloo(fit1.log_lik), psisloo(fit2.log_lik)
	d = loo2[2] .- loo1[2]
	(elpd_loo_1 = loo1[1], elpd_loo_2 = loo2[1], elpd_diff = sum(d), se_diff = sqrt(length(d)) * std(d),
	 pareto_k_1 = pk_qualify(loo1[3]), pareto_k_2 = pk_qualify(loo2[3]))
end

# ╔═╡ a4bcd330-2778-45fd-958e-240cc82042cd
md"
The book gets a difference of 16.4 with standard error 4.4 in favor of the log model.
"

# ╔═╡ f9984782-dac3-46d7-a114-9bd7a1e881f8
md" #### Figure 8.10: pointwise LOO log predictive densities."

# ╔═╡ 710840da-a0a5-45dd-a14f-b4b52aa4b43e
let
	f = Figure(; size = (1000, 450))
	sw = wells.switch .== 1
	ax = Axis(f[1, 1]; xlabel = "LOO₁ (arsenic)", ylabel = "LOO₂ (log10 arsenic)", aspect = 1)
	ablines!(ax, 0, 1; color = :grey)
	scatter!(ax, loo1[2][.!sw], loo2[2][.!sw]; color = :transparent, strokecolor = :blue, strokewidth = 1, label = "Didn't switch")
	scatter!(ax, loo1[2][sw], loo2[2][sw]; marker = '+', color = :red, label = "Switched")
	axislegend(ax; position = :rb)
	ax = Axis(f[1, 2]; xlabel = "log10(arsenic)", ylabel = "LOO₁ − LOO₂")
	hlines!(ax, [0]; color = :grey)
	scatter!(ax, log10.(wells.arsenic[.!sw]), (loo1[2] .- loo2[2])[.!sw]; color = :transparent, strokecolor = :blue, strokewidth = 1)
	scatter!(ax, log10.(wells.arsenic[sw]), (loo1[2] .- loo2[2])[sw]; marker = '+', color = :red)
	f
end

# ╔═╡ 6ba10f56-ae20-4eb1-ba35-081d75beef8b
let
	worst = sortperm(loo1[2] .- loo2[2])[1:12]
	DataFrame(household = worst, switch = wells.switch[worst], arsenic = wells.arsenic[worst],
		dist = round.(wells.dist[worst]; digits = 1), loo_1 = loo1[2][worst], loo_2 = loo2[2][worst])
end

# ╔═╡ 78425ea3-4f99-408a-a26d-ccfdb6444cfb
md"
The points that drive the difference are non-switchers with very high arsenic levels: model 1, linear in arsenic, predicts that they almost surely switch, so it pays a high price for each of them. (The book's caption attributes the poor predictions to model 2; with the models labeled as in the book's code, it is the linear-arsenic model.)
"

# ╔═╡ e8730764-0ae6-4468-93ee-c8de1e8f95e6
md" ### Influence of moving or removing a data point."

# ╔═╡ 1e912b22-9704-4869-8931-437e0aebeca4
md"
A least squares regression ``y = a + bx`` with ``x`` spread evenly over 0 to 10. The influence of moving point ``i``, ``d\hat{b}/dy_i = (x_i - \bar{x})/\sum_j (x_j - \bar{x})^2``, does not depend on ``y_i``; the effect of removing it, ``\hat{b} - \hat{b}_{(-i)}``, does.
"

# ╔═╡ b228ef5e-1ac6-44d3-bd45-8e89765c70b0
begin
	rng_r = Xoshiro(10)
	x_r = collect(0:0.5:10)
	n_r = length(x_r)
	y_r = 1 .+ 0.5 .* x_r .+ randn(rng_r, n_r)
	X_r = hcat(ones(n_r), x_r)
	b_hat = (X_r \ y_r)[2]
	move = (x_r .- mean(x_r)) ./ sum(abs2, x_r .- mean(x_r))
	remove = [b_hat - (X_r[Not(i), :] \ y_r[Not(i)])[2] for i in 1:n_r]
	residual = y_r .- X_r * (X_r \ y_r)
end;

# ╔═╡ 9d86230b-b0cc-414f-8d1f-58fbda3105db
md"
In a Bayesian fit, the effect of removing a point on the posterior mean can be estimated without refitting, with leave-one-out importance weights, or with the derivative with respect to a weight ``\alpha_i`` on that point's log likelihood (the approach of Giordano, Broderick and Jordan): ``d \, E(b)/d\alpha_i = \text{cov}(b, \log p(y_i | \theta))``. With flat priors the posterior mean of ``b`` equals the least squares estimate, so the exact answer is known.
"

# ╔═╡ f2216a65-5218-4007-beee-aaff9b3cb177
stan_linreg_flat = "
data {
  int<lower=0> N;
  vector[N] x, y;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  y ~ normal(a + b * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | a + b * x[i], sigma);
}
";

# ╔═╡ a55d0803-e097-42b8-926f-120d445d7c96
begin
	post_r = posterior_df(stan(StanModel("linreg_flat", stan_linreg_flat), Sample(; num_samples = 4000); seed = 1,
		data = (N = n_r, x = x_r, y = y_r)))
	ll_r = Matrix(select(post_r, r"^log_lik\."))
	w_r, k_r = psis_weights(ll_r)
	remove_psis = mean(post_r.b) .- vec(sum(w_r .* post_r.b; dims = 1))
	remove_gradient = [cov(post_r.b, ll_r[:, i]) for i in 1:n_r]
	(max_pareto_k = maximum(k_r), posterior_mean_b = mean(post_r.b), least_squares_b = b_hat)
end

# ╔═╡ 8ea2374e-0b1c-4a55-9ccd-ba95ace81b44
let
	f = Figure(; size = (1000, 420))
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "d b̂ / d yᵢ", title = "Moving a point")
	scatter!(ax, x_r, move; color = :black)
	ax = Axis(f[1, 2]; xlabel = "x", ylabel = "b̂ − b̂₍₋ᵢ₎", title = "Removing a point")
	hlines!(ax, [0]; color = :grey)
	scatter!(ax, x_r, remove; color = :black, markersize = 12, label = "exact (least squares)")
	scatter!(ax, x_r, remove_psis; color = :red, marker = :x, markersize = 12, label = "PSIS-LOO")
	scatter!(ax, x_r, remove_gradient; color = :blue, marker = :diamond, markersize = 8, label = "cov(b, log lik)")
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 29329bf9-ffda-408a-af8c-8996de00e900
md"
The effect of removal is the product of leverage and residual: points at the ends of the range with large residuals matter, while a point near the line has little effect wherever it is. The importance-sampling and gradient approximations follow the exact values closely here; they are less reliable for points with large Pareto k.
"

# ╔═╡ Cell order:
# ╠═f4220bf0-3787-469d-9bd6-8c7a1b33f8fd
# ╠═e110482a-1751-4b5d-a1a5-fd770eec4319
# ╠═a4434205-5591-45b4-826e-6d8d87a65c80
# ╟─8b9a16fd-99b0-4662-ac61-5df84a92bfa2
# ╟─93813b85-22b1-4a9d-82ad-7ce7b2dbef30
# ╠═a7559ccc-0420-48de-9832-fd300a93fc75
# ╟─16be13a8-e0ba-4eed-a194-afee1def0ee5
# ╟─b0531164-ab52-4993-b937-63d3db5d914f
# ╠═4b447ac3-1b2e-4785-b591-90382606bdaa
# ╟─048fd083-94f9-4df9-b60c-87b9282703ca
# ╠═e5efb215-39ab-4b64-ad26-24b9ae3fb19f
# ╠═52ae1243-4491-4f55-9401-a620acc0547e
# ╠═5b7a8a3e-5531-4090-b4f8-368ba433d23a
# ╟─a4bcd330-2778-45fd-958e-240cc82042cd
# ╟─f9984782-dac3-46d7-a114-9bd7a1e881f8
# ╠═710840da-a0a5-45dd-a14f-b4b52aa4b43e
# ╠═6ba10f56-ae20-4eb1-ba35-081d75beef8b
# ╟─78425ea3-4f99-408a-a26d-ccfdb6444cfb
# ╟─e8730764-0ae6-4468-93ee-c8de1e8f95e6
# ╟─1e912b22-9704-4869-8931-437e0aebeca4
# ╠═b228ef5e-1ac6-44d3-bd45-8e89765c70b0
# ╟─9d86230b-b0cc-414f-8d1f-58fbda3105db
# ╠═f2216a65-5218-4007-beee-aaff9b3cb177
# ╠═a55d0803-e097-42b8-926f-120d445d7c96
# ╠═8ea2374e-0b1c-4a55-9ccd-ba95ace81b44
# ╟─29329bf9-ffda-408a-af8c-8996de00e900
