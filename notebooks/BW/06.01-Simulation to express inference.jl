### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 9f201b2c-6cfc-4db6-9462-f95d32332644
using Pkg

# ╔═╡ 919641c6-3109-4adc-9f0b-2b86b5384725
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 4954158c-e6e5-4c1c-a6e1-56db024e8199
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 929f3a09-0269-46b2-8560-b24b15399d72
md" ## Chapter 6.1 - Using simulations: simulation to express modeling and inference."

# ╔═╡ cb3fafd2-ae86-447a-a22f-def3b0d31b0d
md" ##### Set page layout for notebook."

# ╔═╡ 3d2fee92-be60-40c9-90a1-9f7ef4730c9a
notebook_layout()

# ╔═╡ cfb2eaff-54bc-4236-a9ea-4b0d8e752a52
md"""
Section 6.1 of the book, following `misc/chapter_06/section_06_01`: propagating uncertainty with posterior draws for a linear regression fit to simulated data (Figure 6.1), and the three ways to simulate new data from a hierarchical model, for the 8 schools. The 8 schools simulations are not in the book's code; they are written here from the text.
"""

# ╔═╡ ceb1e0f5-6a1d-4fa3-80b6-c1f3a25b01d9
md" ### Using simulations to propagate uncertainty."

# ╔═╡ 58064ca0-66c3-42d3-84ec-be3f4023ece8
md"
100 data points simulated from ``y = 50 + 2x + \text{error}``, with ``x`` uniform on (0, 10) and error sd 10, fit with the book's `linear.stan` (flat priors).
"

# ╔═╡ daae34e7-bafc-42b3-b534-c1bd2bb2f08a
begin
	rng = Xoshiro(123)
	N = 100
	x = 10 .* rand(rng, N)
	y = 50 .+ 2 .* x .+ 10 .* randn(rng, N)
	fake = (N = N, x = x, y = y)
end;

# ╔═╡ 73a2b2f6-870d-454d-ada1-ee1cc7257025
stan_linear = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  y ~ normal(a + b*x, sigma);
}
";

# ╔═╡ feb9cdf3-5d86-4211-a44a-d52604f2f716
begin
	m_linear = StanModel("linear", stan_linear)
	fit = stan(m_linear, Sample(); data = fake, seed = 1)
	sims = posterior_df(fit)
	fit_summary(fit, [:a, :b, :sigma])
end

# ╔═╡ 239496bd-d437-4535-b448-8bb6177b0b9d
md"
80% intervals for ``a``, ``b`` and their ratio ``a/b``, each computed from the draws. The book gets (47.6, 52.3), (1.5, 2.3) and (20.6, 34.8) for its simulated data:
"

# ╔═╡ a6775d41-26c4-404d-9279-c3354586a963
DataFrame(quantity = ["a", "b", "a/b"],
	q10 = [quantile(v, 0.1) for v in (sims.a, sims.b, sims.a ./ sims.b)],
	q90 = [quantile(v, 0.9) for v in (sims.a, sims.b, sims.a ./ sims.b)])

# ╔═╡ 98fdd809-85d9-4edb-83d9-92d9c20c75da
md"
The ratio of the posterior means is not the posterior mean of the ratio:
"

# ╔═╡ 22a79a7a-f28c-4f48-a727-a855614c3148
(ratio_of_means = mean(sims.a) / mean(sims.b), mean_of_ratio = mean(sims.a ./ sims.b),
	cor_a_b = cor(sims.a, sims.b))

# ╔═╡ aa5e1f3f-5164-4ec4-88fa-d999e9a557c9
md"
Predicting a new outcome at ``\tilde{x} = 20``, one draw of ``\tilde{y}`` per posterior draw:
"

# ╔═╡ a1499ccc-b8fa-4a02-88b2-ea46ef9b7e79
let
	rng = Xoshiro(2)
	y_tilde = sims.a .+ sims.b .* 20 .+ sims.sigma .* randn(rng, nrow(sims))
	quantile(y_tilde, [0.1, 0.9])
end

# ╔═╡ 50f585e8-d1bf-49c3-898b-14420e66b9fb
md"
Or inside Stan, in the generated quantities block of `linear_with_pred.stan`:
"

# ╔═╡ 986cdbb7-d029-4fce-a38e-e216c06e28ce
stan_linear_with_pred = "
data {
  int N;
  vector[N] x;
  vector[N] y;
  int N_tilde;
  vector[N_tilde] x_tilde;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  y ~ normal(a + b*x, sigma); 
}
generated quantities {
  array[N_tilde] real y_tilde = normal_rng(a + b*x_tilde, sigma);
}
";

# ╔═╡ 50f4beca-065b-4d83-9b07-1bb301865ee7
begin
	m_pred = StanModel("linear_with_pred", stan_linear_with_pred)
	fit_2 = stan(m_pred, Sample(); data = merge(fake, (N_tilde = 1, x_tilde = [20.0])), seed = 2)
	quantile(posterior_df(fit_2)[:, "y_tilde.1"], [0.1, 0.9])
end

# ╔═╡ a3aa9d3c-b10f-4b3e-9a7a-1c09900f210d
md" #### Figure 6.1: (a) the data and 50 posterior draws of the regression line; (b) 80% predictive intervals for ``\tilde{x}`` from -20 to 20."

# ╔═╡ 7973b87e-3320-43a9-b486-5168c81aa546
begin
	x_tilde = collect(range(-20, 20; length = 100))
	fit_3 = stan(m_pred, Sample(); data = merge(fake, (N_tilde = 100, x_tilde = x_tilde)), seed = 3)
	sims_3 = posterior_df(fit_3)
end;

# ╔═╡ 3345e07a-2cbb-451a-9b40-26d714397fa9
let
	f = Figure(; size = (1100, 420))
	ax = Axis(f[1, 1]; title = "Data and posterior draws of fitted regression line", xlabel = "x", ylabel = "y")
	for s in rand(Xoshiro(4), 1:nrow(sims), 50)
		lines!(ax, [0, 10], sims.a[s] .+ sims.b[s] .* [0, 10]; color = (:blue, 0.4), linewidth = 0.5)
	end
	scatter!(ax, x, y; color = :black, markersize = 5)
	ax = Axis(f[1, 2]; title = "Data and 80% predictive intervals", xlabel = "x̃", ylabel = "Simulated 80% predictive intervals for ỹ")
	q = [quantile(sims_3[:, "y_tilde.$i"], [0.1, 0.9]) for i in 1:100]
	lines!(ax, x_tilde, getindex.(q, 1); color = :red)
	lines!(ax, x_tilde, getindex.(q, 2); color = :red)
	scatter!(ax, x, y; color = :black, markersize = 5)
	f
end

# ╔═╡ 9fb6a9ef-9bef-44f4-bce3-285cae8d9b52
md" ### Uncertainty and variation in hierarchical models: three kinds of replication."

# ╔═╡ 9d2ba1a2-ac8d-4dcb-8b9c-f50dc8e448d2
md"
For the 8 schools: new data from the existing schools (posterior predictive), new data from new schools in the same population (partial predictive), and new data from a new population (prior predictive). The last needs a proper prior for ``\mu`` and ``\tau``, so here the model gets weak priors ``\mu \sim \text{normal}(0, 50)`` and ``\tau \sim \text{normal}^+(0, 25)``. A new school also needs a standard error, unmodeled data; here ``\tilde{\sigma} = 12``, about the average in the data.
"

# ╔═╡ 7c30e200-dd7a-4333-af47-8d62eae48fbd
schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame);

# ╔═╡ 81d5534b-4167-4fa4-9070-204864c7390a
stan_schools_pred = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
  real<lower=0> sigma_new;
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
  mu ~ normal(0, 50);
  tau ~ normal(0, 25);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
generated quantities {
  // new data from the existing schools
  array[J] real y_rep = normal_rng(theta, sigma);
  // a new school from the existing population
  real theta_new = normal_rng(mu, tau);
  real y_new = normal_rng(theta_new, sigma_new);
  // a new school from a new population, drawn from the prior
  real mu_prior = normal_rng(0, 50);
  real tau_prior = abs(normal_rng(0, 25));
  real y_prior = normal_rng(normal_rng(mu_prior, tau_prior), sigma_new);
}
";

# ╔═╡ a14380f6-f8d1-457a-90fb-cec20cb70974
begin
	fit_schools = stan(StanModel("schools_pred", stan_schools_pred), Sample(; delta = 0.95); seed = 1,
		data = (J = 8, y = schools.y, sigma = schools.sigma, sigma_new = 12.0))
	post_schools = posterior_df(fit_schools)
	DataFrame(simulation = ["school A again", "new school, same population", "new school, new population"],
		median = [median(post_schools[:, c]) for c in ("y_rep.1", "y_new", "y_prior")],
		q05 = [quantile(post_schools[:, c], 0.05) for c in ("y_rep.1", "y_new", "y_prior")],
		q95 = [quantile(post_schools[:, c], 0.95) for c in ("y_rep.1", "y_new", "y_prior")])
end

# ╔═╡ 150b0e7f-dff2-4d22-9db0-1ecb7061fbff
let
	f = Figure(; size = (800, 350))
	ax = Axis(f[1, 1]; xlabel = "Simulated estimated treatment effect")
	hideydecorations!(ax)
	density!(ax, post_schools[:, "y_rep.1"]; color = (:red, 0.4), label = "school A again")
	density!(ax, post_schools.y_new; color = (:blue, 0.4), label = "new school, same population")
	density!(ax, filter(v -> abs(v) < 150, post_schools.y_prior); color = (:grey, 0.4), label = "new school, new population")
	axislegend(ax)
	f
end

# ╔═╡ ecb787fc-ae72-4c2b-a9db-c1a6b18e7392
md"
None of the three is right or wrong: they answer different questions about hypothetical replications.
"

# ╔═╡ Cell order:
# ╠═9f201b2c-6cfc-4db6-9462-f95d32332644
# ╠═919641c6-3109-4adc-9f0b-2b86b5384725
# ╠═4954158c-e6e5-4c1c-a6e1-56db024e8199
# ╟─929f3a09-0269-46b2-8560-b24b15399d72
# ╟─cb3fafd2-ae86-447a-a22f-def3b0d31b0d
# ╠═3d2fee92-be60-40c9-90a1-9f7ef4730c9a
# ╟─cfb2eaff-54bc-4236-a9ea-4b0d8e752a52
# ╟─ceb1e0f5-6a1d-4fa3-80b6-c1f3a25b01d9
# ╟─58064ca0-66c3-42d3-84ec-be3f4023ece8
# ╠═daae34e7-bafc-42b3-b534-c1bd2bb2f08a
# ╠═73a2b2f6-870d-454d-ada1-ee1cc7257025
# ╠═feb9cdf3-5d86-4211-a44a-d52604f2f716
# ╟─239496bd-d437-4535-b448-8bb6177b0b9d
# ╠═a6775d41-26c4-404d-9279-c3354586a963
# ╟─98fdd809-85d9-4edb-83d9-92d9c20c75da
# ╠═22a79a7a-f28c-4f48-a727-a855614c3148
# ╟─aa5e1f3f-5164-4ec4-88fa-d999e9a557c9
# ╠═a1499ccc-b8fa-4a02-88b2-ea46ef9b7e79
# ╟─50f585e8-d1bf-49c3-898b-14420e66b9fb
# ╠═986cdbb7-d029-4fce-a38e-e216c06e28ce
# ╠═50f4beca-065b-4d83-9b07-1bb301865ee7
# ╟─a3aa9d3c-b10f-4b3e-9a7a-1c09900f210d
# ╠═7973b87e-3320-43a9-b486-5168c81aa546
# ╠═3345e07a-2cbb-451a-9b40-26d714397fa9
# ╟─9fb6a9ef-9bef-44f4-bce3-285cae8d9b52
# ╟─9d2ba1a2-ac8d-4dcb-8b9c-f50dc8e448d2
# ╠═7c30e200-dd7a-4333-af47-8d62eae48fbd
# ╠═81d5534b-4167-4fa4-9070-204864c7390a
# ╠═a14380f6-f8d1-457a-90fb-cec20cb70974
# ╠═150b0e7f-dff2-4d22-9db0-1ecb7061fbff
# ╟─ecb787fc-ae72-4c2b-a9db-c1a6b18e7392
