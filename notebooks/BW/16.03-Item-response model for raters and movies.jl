### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ e383a8c0-4aa8-4677-b9f9-369a178aeba6
using Pkg

# ╔═╡ 71ce14be-463f-40a8-ab0d-5a6c49da0f9b
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ a4f73154-14e6-4e67-ae53-f32e2dad170f
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 4edba596-6114-4530-b619-5dce8fb7ef30
md" ## Chapter 16.3 - Coding a series of models, simulated movie ratings: item-response model with parameters for raters and for movies."

# ╔═╡ 78098623-9bbb-4f0f-b674-53d326d48f7a
md" ##### Set page layout for notebook."

# ╔═╡ 1004ec9d-1be1-40b4-a767-12759f1dbf7a
notebook_layout()

# ╔═╡ ba86613f-cbf9-4967-ac34-1006579db40a
md"""
Section 16.3 of the book (`ratings_3.stan`): each rating depends on the movie (``a_j = \mu + \sigma_a \alpha_j``) and on the rater (``\sigma_b \beta_k``, positive ``\beta_k`` for difficult raters), first with every rater rating every movie (balanced, Figure 16.3), then with difficult raters more likely to rate crime movies and nice raters more likely to rate romantic comedies (Figures 16.4 and 16.5).
"""

# ╔═╡ 6c12a1cd-211c-4b44-8426-870009eb59e8
# true values against posterior medians with 50% (thick) and 95% (thin) intervals
function calibration_axis!(ax, draws::AbstractMatrix, truth; groups = nothing, markers = (:circle, :circle), labels = nothing)
	q = [quantile(draws[:, j], p) for j in axes(draws, 2), p in (0.025, 0.25, 0.5, 0.75, 0.975)]
	lo, hi = extrema([vec(q[:, [1, 5]]); truth])
	lines!(ax, [lo, hi], [lo, hi]; color = :grey)
	for j in eachindex(truth)
		lines!(ax, [q[j, 2], q[j, 4]], [truth[j], truth[j]]; color = :black, linewidth = 2)
		lines!(ax, [q[j, 1], q[j, 5]], [truth[j], truth[j]]; color = :black, linewidth = 0.5)
	end
	if groups === nothing
		scatter!(ax, q[:, 3], truth; color = :black, markersize = 6)
	else
		for (g, m, l) in zip((false, true), markers, labels)
			idx = groups .== g
			scatter!(ax, q[idx, 3], truth[idx]; marker = m, color = g ? :black : :white, strokecolor = :black, strokewidth = 1, markersize = 8, label = l)
		end
		axislegend(ax; position = :rb, framevisible = false)
	end
	ax
end;

# ╔═╡ 3ce2670e-17ef-4a3e-9d48-4655426753d2
coverage(draws, truth) = (cover_50 = mean([quantile(draws[:, j], 0.25) <= truth[j] <= quantile(draws[:, j], 0.75) for j in eachindex(truth)]),
	cover_95 = mean([quantile(draws[:, j], 0.025) <= truth[j] <= quantile(draws[:, j], 0.975) for j in eachindex(truth)]));

# ╔═╡ 72d9823c-4127-48d5-9b01-01e437dec436
stan_ratings_3 = "
data {
  int N;
  vector[N] y;
  int J;
  int K;
  array[N] int<lower=1, upper=J> movie;
  array[N] int<lower=1, upper=K> rater;
}
parameters {
  vector[J] alpha;
  vector[K] beta;
  real mu;
  real<lower=0> sigma_a;
  real<lower=0> sigma_b;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[J] a = mu + sigma_a * alpha;
}
model {
  y ~ normal(a[movie] - sigma_b * beta[rater], sigma_y);
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  mu ~ normal(3, 5);
  sigma_a ~ normal(0, 5);
  sigma_b ~ normal(0, 5);
  sigma_y ~ normal(0, 5);
}
";

# ╔═╡ ebf80fa1-e492-4048-a2dc-7873e054a205
md" ### Balanced data."

# ╔═╡ 96e7fd1a-ce88-4da7-92ea-1a38eb0bf7b1
begin
	rng = Xoshiro(1234)
	J, K = 40, 100
	movie = repeat(1:J; inner = K)
	rater = repeat(1:K; outer = J)
	mu, sigma_a, sigma_b, sigma_y = 3.0, 0.5, 0.5, 2.0
	alpha = randn(rng, J)
	beta = randn(rng, K)
	y = mu .+ sigma_a .* alpha[movie] .- sigma_b .* beta[rater] .+ sigma_y .* randn(rng, J * K)
	m_3 = StanModel("ratings_3", stan_ratings_3)
	fit_3 = stan(m_3, Sample(); data = (N = J * K, J = J, K = K, movie = movie, rater = rater, y = y), seed = 1234)
	fit_summary(fit_3, [:mu, :sigma_a, :sigma_b, :sigma_y])
end

# ╔═╡ ab7e8cba-e60e-4fcc-95d3-99bc2fc2de3b
md"
The book reports ``\mu`` 3.19 (sd 0.11), ``\sigma_a`` 0.54, ``\sigma_b`` 0.52, ``\sigma_y`` 2.03, for true values 3, 0.5, 0.5 and 2. The scale parameters are estimated accurately; the mean level ``\mu`` is harder to pin down, because it depends on the average of only 40 movies and 100 raters.
"

# ╔═╡ 3e88c4b2-ea3f-46a3-97b1-052285a720d0
md" #### Figure 16.3: checking the ``\alpha_j``s and ``\beta_k``s."

# ╔═╡ 40cdbd85-b10b-4f84-b829-566452fc0b7a
begin
	alpha_post = Matrix(posterior_df(fit_3)[:, ["alpha.$j" for j in 1:J]])
	beta_post = Matrix(posterior_df(fit_3)[:, ["beta.$k" for k in 1:K]])
	f = Figure(; size = (1000, 480))
	calibration_axis!(Axis(f[1, 1]; xlabel = "Posterior median, 50%, and 95% interval", ylabel = "True parameter value", title = "Checking the αⱼ's", aspect = 1), alpha_post, alpha)
	calibration_axis!(Axis(f[1, 2]; xlabel = "Posterior median, 50%, and 95% interval", ylabel = "True parameter value", title = "Checking the βₖ's", aspect = 1), beta_post, beta)
	f
end

# ╔═╡ 9c500a4a-a68f-42ba-8d28-a6e6f0c43036
DataFrame([(parameters = "alpha", coverage(alpha_post, alpha)...), (parameters = "beta", coverage(beta_post, beta)...)])

# ╔═╡ d5981f84-fea2-4c3d-aeca-b705ef1edc0b
md" ### Unbalanced data: difficult raters prefer crime movies."

# ╔═╡ d867a394-5586-4ec3-aa9d-b2e776a4c7db
md"
Half the movies are romantic comedies, half crime movies. A difficult rater (``\beta_k > 0``) rates a crime movie with probability 0.7 and a romantic comedy with probability 0.2; for a nice rater it is the other way around. The ratings themselves are those of the balanced simulation.
"

# ╔═╡ 9f676cc1-46ad-4d5c-87b4-bebfedad4a22
begin
	genre = [fill("romantic", J ÷ 2); fill("crime", J - J ÷ 2)]
	prob_rated = ifelse.(beta[rater] .> 0, ifelse.(genre[movie] .== "romantic", 0.2, 0.7), ifelse.(genre[movie] .== "romantic", 0.7, 0.2))
	rated = rand(rng, J * K) .< prob_rated
	fit_3a = stan(m_3, Sample(); data = (N = sum(rated), J = J, K = K, movie = movie[rated], rater = rater[rated], y = y[rated]), seed = 1234)
	(ratings = sum(rated), summary = fit_summary(fit_3a, [:mu, :sigma_a, :sigma_b, :sigma_y]))
end

# ╔═╡ 87a101ce-ae71-4837-9e25-9e944f1f6080
md"
The book reports ``\mu`` 3.19, ``\sigma_a`` 0.55, ``\sigma_b`` 0.61 and ``\sigma_y`` 2.01 for its simulation.
"

# ╔═╡ 5d6b71ae-bdad-400e-9bea-785603b52d13
md" #### Figure 16.4: checking the fit with unbalanced data."

# ╔═╡ 21619815-175a-4f7e-9704-79a3ea0fb4dc
begin
	alpha_post_a = Matrix(posterior_df(fit_3a)[:, ["alpha.$j" for j in 1:J]])
	beta_post_a = Matrix(posterior_df(fit_3a)[:, ["beta.$k" for k in 1:K]])
	f4 = Figure(; size = (1000, 500))
	Label(f4[0, 1:2], "Checking fits for model when difficult reviewers were more likely to rate certain genres"; fontsize = 15)
	calibration_axis!(Axis(f4[1, 1]; xlabel = "Posterior median, 50%, and 95% interval", ylabel = "True parameter value", title = "Checking the αⱼ's", aspect = 1),
		alpha_post_a, alpha; groups = genre .== "crime", labels = ("Romantic comedies", "Crime movies"))
	calibration_axis!(Axis(f4[1, 2]; xlabel = "Posterior median, 50%, and 95% interval", ylabel = "True parameter value", title = "Checking the βₖ's", aspect = 1),
		beta_post_a, beta; groups = beta .> 0, labels = ("Nice raters", "Difficult raters"))
	f4
end

# ╔═╡ ef39bec1-d7df-40c8-8502-8f712e72c13f
DataFrame([(parameters = "alpha", coverage(alpha_post_a, alpha)...), (parameters = "beta", coverage(beta_post_a, beta)...)])

# ╔═╡ 575d866b-3a6f-4331-878f-9f85624d3cec
md"
The intervals still cover most true values, but less well than with balanced data, and the scale estimates have moved: in this simulation ``\sigma_a`` is overestimated and ``\sigma_b`` underestimated (true values 0.5 and 0.5; the book's run gave 0.55 and 0.61). Each rater now rates mostly one genre, so a rater's severity and the quality of the genre's movies are partly confounded: the data separate them only through the minority of ratings that cross genres, and part of the rater differences ends up in the movie parameters.
"

# ╔═╡ eec5ab4b-6221-4466-891f-a831b8b46a8c
md" #### Figure 16.5: raw averages against model-based estimates."

# ╔═╡ 21968a2e-667e-41dc-93f4-d3afbd082e5d
begin
	ybar = [mean(y[(movie .== j) .& rated]) for j in 1:J]
	a_true = mu .+ sigma_a .* alpha
	a_post_median = [median(posterior_df(fit_3a)[:, "a.$j"]) for j in 1:J]
	f5 = Figure(; size = (1000, 500))
	Label(f5[0, 1:2], "Problems with raw averages when difficult reviewers were more likely to rate certain genres"; fontsize = 15)
	lo, hi = extrema([a_post_median; ybar; a_true])
	for (i, (x, xl, t)) in enumerate([(ybar, "Raw average rating for movie j", "Problems with raw averaging"),
			(a_post_median, "Posterior median estimate for movie j", "Model-based estimates do better")])
		ax = Axis(f5[1, i]; xlabel = xl, ylabel = "True aⱼ", title = t, aspect = 1)
		lines!(ax, [lo, hi], [lo, hi]; color = :grey)
		r = genre .== "romantic"
		scatter!(ax, x[r], a_true[r]; color = :white, strokecolor = :black, strokewidth = 1, label = "Romantic comedies")
		scatter!(ax, x[.!r], a_true[.!r]; color = :black, label = "Crime movies")
		axislegend(ax; position = :rb, framevisible = false)
	end
	f5
end

# ╔═╡ 9209d739-5c09-4b7c-a18f-08f591ab7eba
DataFrame(estimate = ["raw average", "posterior median"],
	mean_error_romantic = [mean((ybar .- a_true)[genre .== "romantic"]), mean((a_post_median .- a_true)[genre .== "romantic"])],
	mean_error_crime = [mean((ybar .- a_true)[genre .== "crime"]), mean((a_post_median .- a_true)[genre .== "crime"])],
	rmse = [sqrt(mean((ybar .- a_true) .^ 2)), sqrt(mean((a_post_median .- a_true) .^ 2))])

# ╔═╡ c076b635-3559-4301-8f06-bc7e4359194b
md"
The raw averages overrate romantic comedies (rated mostly by nice raters) and underrate crime movies (rated mostly by difficult raters). The model estimates each rater's severity from all the movies they rated and does better: it reduces the genre bias by roughly 40% and the root mean squared error from 0.42 to 0.31. It does not remove the bias completely here, for the confounding described above; with more ratings per rater, or more ratings across genres, it would.
"

# ╔═╡ Cell order:
# ╠═e383a8c0-4aa8-4677-b9f9-369a178aeba6
# ╠═71ce14be-463f-40a8-ab0d-5a6c49da0f9b
# ╠═a4f73154-14e6-4e67-ae53-f32e2dad170f
# ╟─4edba596-6114-4530-b619-5dce8fb7ef30
# ╟─78098623-9bbb-4f0f-b674-53d326d48f7a
# ╠═1004ec9d-1be1-40b4-a767-12759f1dbf7a
# ╟─ba86613f-cbf9-4967-ac34-1006579db40a
# ╠═6c12a1cd-211c-4b44-8426-870009eb59e8
# ╠═3ce2670e-17ef-4a3e-9d48-4655426753d2
# ╠═72d9823c-4127-48d5-9b01-01e437dec436
# ╟─ebf80fa1-e492-4048-a2dc-7873e054a205
# ╠═96e7fd1a-ce88-4da7-92ea-1a38eb0bf7b1
# ╟─ab7e8cba-e60e-4fcc-95d3-99bc2fc2de3b
# ╟─3e88c4b2-ea3f-46a3-97b1-052285a720d0
# ╠═40cdbd85-b10b-4f84-b829-566452fc0b7a
# ╠═9c500a4a-a68f-42ba-8d28-a6e6f0c43036
# ╟─d5981f84-fea2-4c3d-aeca-b705ef1edc0b
# ╟─d867a394-5586-4ec3-aa9d-b2e776a4c7db
# ╠═9f676cc1-46ad-4d5c-87b4-bebfedad4a22
# ╟─87a101ce-ae71-4837-9e25-9e944f1f6080
# ╟─5d6b71ae-bdad-400e-9bea-785603b52d13
# ╠═21619815-175a-4f7e-9704-79a3ea0fb4dc
# ╠═ef39bec1-d7df-40c8-8502-8f712e72c13f
# ╟─575d866b-3a6f-4331-878f-9f85624d3cec
# ╟─eec5ab4b-6221-4466-891f-a831b8b46a8c
# ╠═21968a2e-667e-41dc-93f4-d3afbd082e5d
# ╠═9209d739-5c09-4b7c-a18f-08f591ab7eba
# ╟─c076b635-3559-4301-8f06-bc7e4359194b
