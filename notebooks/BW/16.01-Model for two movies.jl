### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ cb7c7b90-1e2c-4841-b57e-4a6fc0c08e59
using Pkg

# ╔═╡ 8862d874-715c-4a11-995f-92ad3589a6ca
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ e840c4e1-76a7-449a-9685-7022b916d01a
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ b8715b02-97a1-42f1-af11-a2c1f4aa5872
md" ## Chapter 16.1 - Coding a series of models, simulated movie ratings: model for two movies."

# ╔═╡ 0ef07441-439f-4b25-8835-1b3fa0168feb
md" ##### Set page layout for notebook."

# ╔═╡ f56729e1-b7b8-4e18-b9d0-c903a22b8530
notebook_layout()

# ╔═╡ 480aeb89-ce6d-4d9b-bfe1-9736eb5b2517
md"""
Section 16.1 of the book (`movies/movies.R`, `ratings_1.stan`). Two movies both have average ratings of 4 stars: one from 2 ratings, the other from 100. Which should you go to see?
"""

# ╔═╡ 3994e180-77cc-44c6-b574-1a784545b889
begin
	y_1 = [3.0, 5.0]
	y_2 = vcat(fill.(2.0:5.0, [10, 20, 30, 40])...)
	y = [y_1; y_2]
	movie = [fill(1, length(y_1)); fill(2, length(y_2))]
	movie_data = (N = length(y), y = y, movie = movie)
	(mean_movie_1 = mean(y_1), mean_movie_2 = mean(y_2), N = length(y))
end

# ╔═╡ 53521173-33b2-43dd-8597-cfe17d98557c
md"
The Stan program as printed in the book; the file `ratings_1.stan` of the book's repository leaves out the ``\text{normal}^+(0, 2.5)`` prior on ``\sigma_y``, which the text includes.
"

# ╔═╡ 27ec7e13-cbe8-43bd-a271-93f58aba0c02
stan_ratings_1 = "
data {
  int N;
  vector[N] y;
  array[N] int<lower=1, upper=2> movie;
}
parameters {
  vector<lower=0, upper=5>[2] theta;
  real<lower=0> sigma_y;
}
model {
  theta ~ normal(3, 1);
  sigma_y ~ normal(0, 2.5);
  y ~ normal(theta[movie], sigma_y);
}
";

# ╔═╡ 81b5dcbb-eac6-4da8-b400-fc1378f2ead6
begin
	fit_1 = stan(StanModel("ratings_1", stan_ratings_1), Sample(); data = movie_data, seed = 1234)
	filter(r -> !endswith(r.name, "__"), fit_summary(fit_1))
end

# ╔═╡ a31901f8-f6b2-4bef-ae0f-7732b0ec46e1
md"
The book reports ``\theta_1`` 3.63 (sd 0.55), ``\theta_2`` 3.99 (sd 0.10) and ``\sigma_y`` 1.02. With only two ratings, the estimate for movie 1 is pulled from its average of 4 toward the prior mean of 3, and it is much more uncertain. The probability that movie 2 is the better one:
"

# ╔═╡ a8a2e741-080a-49b4-8bc0-e14e5032b4cc
let p = posterior_df(fit_1)
	(pr_movie_2_better = mean(p[:, "theta.2"] .> p[:, "theta.1"]),)
end

# ╔═╡ ad044c84-53d9-4b02-a86d-4d860f014d4b
md"
The vectorized statement `y ~ normal(theta[movie], sigma_y)` is equivalent to a loop over `y[n] ~ normal(theta[movie[n]], sigma_y)` or `target += normal_lpdf(...)`, but faster: a smaller expression graph and shared computations such as ``\log \sigma_y``. A quick check that the loop gives the same posterior:
"

# ╔═╡ 42fdf66f-9f98-4907-a590-16db459b85ed
stan_ratings_1_loop = "
data {
  int N;
  vector[N] y;
  array[N] int<lower=1, upper=2> movie;
}
parameters {
  vector<lower=0, upper=5>[2] theta;
  real<lower=0> sigma_y;
}
model {
  theta ~ normal(3, 1);
  sigma_y ~ normal(0, 2.5);
  for (n in 1:N) {
    target += normal_lpdf(y[n] | theta[movie[n]], sigma_y);
  }
}
";

# ╔═╡ 29259ab7-1c31-4aa8-b7de-e7343fba45d5
let
	p1 = posterior_df(fit_1)
	p2 = posterior_df(stan(StanModel("ratings_1_loop", stan_ratings_1_loop), Sample(); data = movie_data, seed = 1234))
	DataFrame(version = ["vectorized", "loop"], theta_1 = [mean(p1[:, "theta.1"]), mean(p2[:, "theta.1"])],
		theta_2 = [mean(p1[:, "theta.2"]), mean(p2[:, "theta.2"])], sigma_y = [mean(p1.sigma_y), mean(p2.sigma_y)])
end

# ╔═╡ Cell order:
# ╠═cb7c7b90-1e2c-4841-b57e-4a6fc0c08e59
# ╠═8862d874-715c-4a11-995f-92ad3589a6ca
# ╠═e840c4e1-76a7-449a-9685-7022b916d01a
# ╟─b8715b02-97a1-42f1-af11-a2c1f4aa5872
# ╟─0ef07441-439f-4b25-8835-1b3fa0168feb
# ╠═f56729e1-b7b8-4e18-b9d0-c903a22b8530
# ╟─480aeb89-ce6d-4d9b-bfe1-9736eb5b2517
# ╠═3994e180-77cc-44c6-b574-1a784545b889
# ╟─53521173-33b2-43dd-8597-cfe17d98557c
# ╠═27ec7e13-cbe8-43bd-a271-93f58aba0c02
# ╠═81b5dcbb-eac6-4da8-b400-fc1378f2ead6
# ╟─a31901f8-f6b2-4bef-ae0f-7732b0ec46e1
# ╠═a8a2e741-080a-49b4-8bc0-e14e5032b4cc
# ╟─ad044c84-53d9-4b02-a86d-4d860f014d4b
# ╠═42fdf66f-9f98-4907-a590-16db459b85ed
# ╠═29259ab7-1c31-4aa8-b7de-e7343fba45d5
