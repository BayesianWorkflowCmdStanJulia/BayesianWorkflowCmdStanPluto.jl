### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c3a12a51-694b-469a-9dfc-6a76b6b4dfb9
using Pkg

# ╔═╡ 2c31afa3-1bed-48af-b57b-8e4bd5ebf6d5
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 2694aa56-ca99-4cf2-98fc-1c651a49fee0
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ cceddfc4-65b8-424a-bc23-5e5285196d1c
md" ## Chapter 16.2 - Coding a series of models, simulated movie ratings: extending the model to J movies."

# ╔═╡ 3785825d-8585-4dff-af30-aa8599dbee12
md" ##### Set page layout for notebook."

# ╔═╡ 9a14876e-faf5-42cc-8395-9be08e014d1d
notebook_layout()

# ╔═╡ e17b0514-8f10-426d-b903-5f4f7f040e61
md"""
Section 16.2 of the book (`ratings_2.stan`): 40 movies with between 0 and 100 ratings each, simulated with true popularities ``\theta_j \sim \text{normal}(3, 0.5)`` and rating noise ``\sigma_y = 2``, then a check of the fit against the true values (Figures 16.1 and 16.2).
"""

# ╔═╡ 58876044-5a29-4aba-81fa-aa542750b31f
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

# ╔═╡ 78ed7650-b701-4472-823c-55beb848ad9a
coverage(draws, truth) = (cover_50 = mean([quantile(draws[:, j], 0.25) <= truth[j] <= quantile(draws[:, j], 0.75) for j in eachindex(truth)]),
	cover_95 = mean([quantile(draws[:, j], 0.025) <= truth[j] <= quantile(draws[:, j], 0.975) for j in eachindex(truth)]));

# ╔═╡ 5b15d19e-1507-4c10-85ef-4754515353d1
begin
	rng = Xoshiro(1234)
	J = 40
	N_ratings = rand(rng, 0:100, J)
	movie = vcat([fill(j, N_ratings[j]) for j in 1:J]...)
	theta = 3.0 .+ 0.5 .* randn(rng, J)
	y = theta[movie] .+ 2.0 .* randn(rng, length(movie))
	movie_data = (N = length(y), y = y, J = J, movie = movie)
	(N = length(y), movies_without_ratings = count(==(0), N_ratings))
end

# ╔═╡ 14e4e146-3f94-4bd6-b029-e6f5b11b302a
stan_ratings_2 = "
data {
  int N;
  vector[N] y;
  int J;
  array[N] int<lower=1, upper=J> movie;
}
parameters {
  vector<lower=0, upper=5>[J] theta;
  real<lower=0> sigma_y;
}
model {
  theta ~ normal(3, 1);
  sigma_y ~ normal(0, 2.5);
  y ~ normal(theta[movie], sigma_y);
}
";

# ╔═╡ 61d7de77-43ac-41f6-a62a-1ab5201b697c
begin
	fit_2 = stan(StanModel("ratings_2", stan_ratings_2), Sample(); data = movie_data, seed = 1234)
	theta_post = Matrix(posterior_df(fit_2)[:, ["theta.$j" for j in 1:J]])
	merge(fit_summary(fit_2, [:sigma_y])[1, [:Mean, :R_hat]] |> NamedTuple, coverage(theta_post, theta))
end

# ╔═╡ 0979e664-1020-4361-9291-54c17a1c06c3
md" #### Figure 16.1: true values against posterior medians, 50% and 95% intervals."

# ╔═╡ a0aa62b5-1122-4bb4-8f6d-ffb3cf97b697
let
	f = Figure(; size = (520, 500))
	ax = Axis(f[1, 1]; xlabel = "Posterior median, 50%, and 95% interval", ylabel = "True parameter value",
		title = "Comparing parameters θⱼ to their posterior inferences", aspect = 1)
	calibration_axis!(ax, theta_post, theta)
	f
end

# ╔═╡ 3c30f931-9eef-4e3d-ab8c-e1fcb3f2d71e
md"
Roughly half the 50% intervals and 95% of the 95% intervals contain the true values, as they should (the fractions are above).
"

# ╔═╡ c820ff20-b41d-49e8-86b4-3c3480893315
md" #### Figure 16.2: posterior uncertainty against the number of ratings."

# ╔═╡ e8faf076-0d08-4069-b462-6d29868809a7
let
	width = [quantile(theta_post[:, j], 0.75) - quantile(theta_post[:, j], 0.25) for j in 1:J]
	f = Figure(; size = (650, 400))
	ax = Axis(f[1, 1]; xlabel = "Number of ratings", ylabel = "Width of 50% posterior interval",
		title = "Where you have more data, you have less uncertainty")
	scatter!(ax, N_ratings, width; color = :black)
	ylims!(ax, 0, nothing)
	f
end

# ╔═╡ 497bb826-0aac-4563-a82b-f9af7bdda343
md"
Movies without ratings have the width of the prior (truncated to ``[0, 5]``); the width falls roughly as ``1/\sqrt{n}``.
"

# ╔═╡ Cell order:
# ╠═c3a12a51-694b-469a-9dfc-6a76b6b4dfb9
# ╠═2c31afa3-1bed-48af-b57b-8e4bd5ebf6d5
# ╠═2694aa56-ca99-4cf2-98fc-1c651a49fee0
# ╟─cceddfc4-65b8-424a-bc23-5e5285196d1c
# ╟─3785825d-8585-4dff-af30-aa8599dbee12
# ╠═9a14876e-faf5-42cc-8395-9be08e014d1d
# ╟─e17b0514-8f10-426d-b903-5f4f7f040e61
# ╠═58876044-5a29-4aba-81fa-aa542750b31f
# ╠═78ed7650-b701-4472-823c-55beb848ad9a
# ╠═5b15d19e-1507-4c10-85ef-4754515353d1
# ╠═14e4e146-3f94-4bd6-b029-e6f5b11b302a
# ╠═61d7de77-43ac-41f6-a62a-1ab5201b697c
# ╟─0979e664-1020-4361-9291-54c17a1c06c3
# ╠═a0aa62b5-1122-4bb4-8f6d-ffb3cf97b697
# ╟─3c30f931-9eef-4e3d-ab8c-e1fcb3f2d71e
# ╟─c820ff20-b41d-49e8-86b4-3c3480893315
# ╠═e8faf076-0d08-4069-b462-6d29868809a7
# ╟─497bb826-0aac-4563-a82b-f9af7bdda343
