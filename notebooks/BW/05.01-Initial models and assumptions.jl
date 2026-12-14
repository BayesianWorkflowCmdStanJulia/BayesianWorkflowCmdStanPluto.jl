### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ cd121122-f25f-497f-8401-65c581bbd8d4
using Pkg

# ╔═╡ 3083eb97-a3c1-417c-b18b-52b716eb6a53
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 16c5e656-125b-4ad4-a6cb-5d152510994b
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 842be103-6d13-4a8b-a1dd-1e23e8af1a8d
md" ## Chapter 5.1-5.5 - Building statistical models: initial models and their assumptions."

# ╔═╡ 2275af7d-cd08-459e-a8ce-ebf8dec4112e
md" ##### Set page layout for notebook."

# ╔═╡ d30f90a2-d528-4d1a-b1f8-df6943782aff
notebook_layout()

# ╔═╡ 88a6f443-3a75-4b64-a75a-6e5803ffdd2f
md"""
Chapter 5 has code in several sections, so it is split over several notebooks. This one covers Sections 5.1 to 5.5: a first linear model for the Kilpisjärvi summer temperatures (Figure 5.1), the assumptions of the 8 schools model, how Stan adds up `~` statements, and data models beyond the likelihood (censoring, binomial versus negative-binomial sampling). The censoring and sampling simulations are not in the book's code; they are written here from the text.
"""

# ╔═╡ 4c65aa4e-7c3e-472e-be0f-7e17af3b81ff
md" ### 5.1 Choosing an initial model."

# ╔═╡ d278c005-92ab-4f77-a00b-31a7567e83d3
md"
Average summer (June-August) temperature at Kilpisjärvi in northwestern Finland, 1952-2013, from the Finnish Meteorological Institute (CC BY 4.0).
"

# ╔═╡ c019e4c8-c51c-4581-a736-75c3cc1da5a0
kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';')

# ╔═╡ 94efbb3d-de30-4811-929b-d42387cbeabd
md"
The linear model ``y_i \sim \text{normal}(\alpha + \beta x_i, \sigma)``, with the year centered inside the Stan program. The program is `digits/linear.stan` of the book; its weakly informative priors say the average temperature is around 10 degrees, and that it is unlikely to change by more than a degree in 10 years (``\beta \sim \text{normal}(0, 0.1/3)``).
"

# ╔═╡ d9459cb5-ef78-41c1-a34f-c46d041f6710
stan_linear = "
// Gaussian linear model with adjustable priors
data {
  int<lower=0> N; // number of data points
  vector[N] x;    // covariate / predictor
  vector[N] y;    // target
  real pmualpha_c;// prior mean for alpha_c
  real psalpha;   // prior std for alpha
  real pmubeta;   // prior mean for beta
  real psbeta;    // prior std for beta
  real pssigma;   // prior std for half-normal prior for sigma
}
transformed data {
  // centering the predictor makes the posterior easier to sample
  real xmean = mean(x);
  vector[N] x_c = x - xmean;
}
parameters {
  real alpha_c;        // intercept for centered x
  real beta;           // slope
  real<lower=0> sigma; // standard deviation is constrained to be positive
}
model {
  alpha_c ~ normal(pmualpha_c, psalpha);   // prior
  beta ~ normal(pmubeta, psbeta);          // prior
  sigma ~ normal(0, pssigma);              // as sigma is constrained to be positive,
                                           // this is same as half-normal prior
  y ~ normal(alpha_c + beta*x_c, sigma);   // data model
}
";

# ╔═╡ 0c704586-03c0-45b6-a222-e7a0830f178c
begin
	m_linear = StanModel("linear", stan_linear)
	kilpis_data = (N = nrow(kilpis), x = Float64.(kilpis.year), y = kilpis[:, "temp.summer"],
		pmualpha_c = 10.0, psalpha = 10.0, pmubeta = 0.0, psbeta = 0.1 / 3, pssigma = 1.0)
	fit_kilpis = stan(m_linear, Sample(); data = kilpis_data, seed = 1)
	fit_summary(fit_kilpis, [:alpha_c, :beta, :sigma])
end

# ╔═╡ 2cb3f1d1-15c8-4fc0-b61b-3e2d425b5734
let
	b = posterior_df(fit_kilpis).beta .* 100
	(warming_per_century = median(b), interval_90 = quantile(b, [0.05, 0.95]), pr_warming = mean(b .> 0))
end

# ╔═╡ 43bed269-40d4-43d5-bbd6-fb32fa41336d
md" #### Figure 5.1: the data and the linear fit with its 90% posterior interval."

# ╔═╡ 6d273b05-76f2-40be-8049-9e3c7da8f472
let
	post = posterior_df(fit_kilpis)
	xs = kilpis.year
	mu = [post.alpha_c .+ post.beta .* (x - mean(xs)) for x in xs]
	q = [quantile(m, [0.05, 0.5, 0.95]) for m in mu]
	f = Figure(; size = (800, 400))
	ax = Axis(f[1, 1]; xlabel = "Year", ylabel = "Summer temperature\nat Kilpisjärvi (°C)")
	band!(ax, xs, getindex.(q, 1), getindex.(q, 3); color = (:steelblue, 0.3))
	lines!(ax, xs, getindex.(q, 2); color = :steelblue, linewidth = 2)
	scatter!(ax, xs, kilpis_data.y; color = :black, markersize = 6)
	f
end

# ╔═╡ f3affdca-11a9-422c-b35d-6accd1d1b6fc
md" ### 5.2 Relating a statistical model to subject-matter assumptions."

# ╔═╡ a1ff75b6-7056-4163-a5af-10ccdc18179b
md"
Figure 5.2: summary statistics of the 8 schools coaching experiments (Alderman and Powers, 1980).
"

# ╔═╡ ef1a6db9-b945-4679-a284-8bf42e546838
schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)

# ╔═╡ d589f06c-72a9-47cf-8682-9dc3b9d3eb58
md"
The standard deviation of the eight estimates is about the same as their standard errors, so the data show no evidence of variation in the underlying effects:
"

# ╔═╡ b0700f3d-c529-47cf-9b71-4e04f7ec4fed
(sd_estimates = std(schools.y), rms_standard_errors = sqrt(mean(schools.sigma .^ 2)))

# ╔═╡ e45ba05f-e3e0-4a00-a1e7-994126e6d1ed
md"
Rubin's model, ``y_j \sim \text{normal}(\theta_j, \sigma_j)``, ``\theta_j \sim \text{normal}(\mu, \tau)``, ``p(\mu, \tau) \propto 1``, here in the non-centered parameterization ``\theta_j = \mu + \tau \eta_j``. The generated quantities give the proportion of pooling of each school toward the mean, ``\sigma_j^2 / (\sigma_j^2 + \tau^2)``.
"

# ╔═╡ d84b78c8-12e7-4634-b3c0-407bd3b0122b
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
generated quantities {
  vector[J] pooling = square(sigma) ./ (square(sigma) + square(tau));
}
";

# ╔═╡ 6b0141d2-8ddb-409f-8cc9-104b98877492
begin
	m_schools = StanModel("eight_schools", stan_schools)
	schools_data = (J = 8, y = schools.y, sigma = schools.sigma)
	fit_schools = stan(m_schools, Sample(; delta = 0.95); data = schools_data, seed = 1)
	fit_summary(fit_schools, [:mu, :tau])
end

# ╔═╡ fd20c6a2-6d7d-4024-9f11-00759a53325b
sampler_diagnostics(fit_schools)

# ╔═╡ ac058db0-1b6a-47a8-a82c-74d51f4aede8
post_schools = posterior_df(fit_schools);

# ╔═╡ 6c98f2e8-5b85-4da2-856d-4526da8b87e4
md"
The book gives a 95% posterior interval of approximately (0, 16) for ``\mu``. With the uniform prior on ``\tau`` the interval comes out somewhat wider, about (-2, 19):
"

# ╔═╡ e818d423-033d-4592-a6e1-b67c39f154a3
quantile(post_schools.mu, [0.025, 0.975])

# ╔═╡ fbed3370-d400-4f71-9396-e5a7494a95bb
DataFrame(school = schools.school, y = schools.y, sigma = schools.sigma,
	theta_median = [median(post_schools[:, "theta.$j"]) for j in 1:8],
	theta_mad_sd = [mad(post_schools[:, "theta.$j"]) for j in 1:8],
	pooling = [mean(post_schools[:, "pooling.$j"]) for j in 1:8])

# ╔═╡ 5324afe0-35fe-4aaf-b727-7fd14a5ff6a9
md"
School C (``\sigma_j = 16.3``) is pooled more toward the mean than school E (``\sigma_j = 9.4``). The raw estimates and the partially pooled estimates with their 50% intervals:
"

# ╔═╡ 0a067fab-7510-4f19-a9af-48e30296c022
let
	f = Figure(; size = (800, 400))
	ax = Axis(f[1, 1]; xticks = (1:8, schools.school), xlabel = "School", ylabel = "Treatment effect")
	for j in 1:8
		t = post_schools[:, "theta.$j"]
		lines!(ax, [j, j] .+ 0.1, quantile(t, [0.25, 0.75]); color = :red, linewidth = 3)
		lines!(ax, [j, j] .- 0.1, schools.y[j] .+ [-0.6745, 0.6745] .* schools.sigma[j]; color = :grey, linewidth = 3)
	end
	scatter!(ax, (1:8) .- 0.1, schools.y; color = :black, label = "estimate y_j (± 0.67 σ_j)")
	scatter!(ax, (1:8) .+ 0.1, [median(post_schools[:, "theta.$j"]) for j in 1:8]; color = :red, label = "posterior θ_j (50% interval)")
	hlines!(ax, [median(post_schools.mu)]; color = :red, linestyle = :dash)
	axislegend(ax; position = :rt)
	f
end

# ╔═╡ 4d7ee898-51e6-4971-b754-6cd548481414
md"
Expanding the model for the school effects (assumption 4 in the book): ``\theta_j \sim \text{normal}(a + b u_j, \tau)``, with ``u_j = 1`` for the private schools. With only 8 schools and no evidence of variation, the difference between public and private schools is poorly estimated:
"

# ╔═╡ 366adeda-7964-48be-84b7-3754e4ae17a4
stan_schools_type = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
  vector[J] u;
}
parameters {
  real a;
  real b;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = a + b * u + tau * eta;
}
model {
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
";

# ╔═╡ cfa488a5-6718-43ee-bb7c-1b7e01f638cf
begin
	m_schools_type = StanModel("eight_schools_type", stan_schools_type)
	fit_schools_type = stan(m_schools_type, Sample(; delta = 0.95); seed = 1,
		data = merge(schools_data, (u = Float64.(schools.type .== "Private"),)))
	fit_summary(fit_schools_type, [:a, :b, :tau])
end

# ╔═╡ f99e2987-9326-42b0-a9a6-0b642dce4d3d
md" ### 5.3 Expressing a Bayesian model using probability distributions."

# ╔═╡ 547e2056-1a51-40c4-a6ff-2a6b043da611
md"
Each `~` statement adds a term to the target, the log posterior density. Writing the same prior twice is not redundant: the two lines multiply to a normal(0, ``1/\sqrt{2}``) density.
"

# ╔═╡ 6b6a7f93-01d3-45ff-a2c5-d9504b8e16ef
stan_twice = "
parameters {
  real theta;
}
model {
  theta ~ normal(0, 1);
  theta ~ normal(0, 1);
}
";

# ╔═╡ 7bb71157-8634-4402-b650-55324321619e
begin
	m_twice = StanModel("twice", stan_twice)
	fit_twice = stan(m_twice, Sample(; num_samples = 5000); seed = 1)
	(sd_theta = std(posterior_df(fit_twice).theta), expected = 1 / sqrt(2))
end

# ╔═╡ 3e059ac4-4009-4982-b83e-809dbe106904
md" ### 5.4 A data model is not just a likelihood: censored data."

# ╔═╡ ade522f2-2539-465e-91a8-559cb7018d66
md"
Observations above a threshold ``U`` are only known to be above ``U``. The censored values can be kept in the model as parameters constrained to be above ``U`` (the generative data model), or integrated out, leaving only the likelihood term ``\Pr(y_{\text{cens}} > U \mid \mu, \sigma)`` for each. The two programs give the same posterior for ``\mu`` and ``\sigma``. Here 100 values are simulated from normal(5, 2) and censored at 7.
"

# ╔═╡ 4bc57461-7131-4c4f-a6e8-5fbcfd916d9d
begin
	rng_cens = Xoshiro(1)
	y_all = 5 .+ 2 .* randn(rng_cens, 100)
	U = 7.0
	y_obs = y_all[y_all .<= U]
	cens_data = (N_obs = length(y_obs), N_cens = count(>(U), y_all), y_obs = y_obs, U = U)
end

# ╔═╡ 86647f91-206f-4cd6-9a9b-d021ae89874d
stan_censored_latent = "
data {
  int<lower=0> N_obs;
  int<lower=0> N_cens;
  vector[N_obs] y_obs;
  real U;
}
parameters {
  real mu;
  real<lower=0> sigma;
  vector<lower=U>[N_cens] y_cens;
}
model {
  mu ~ normal(0, 10);
  sigma ~ normal(0, 10);
  y_obs ~ normal(mu, sigma);
  y_cens ~ normal(mu, sigma);
}
";

# ╔═╡ 06fb48c7-4c45-4123-81db-a7515adfe401
stan_censored_integrated = "
data {
  int<lower=0> N_obs;
  int<lower=0> N_cens;
  vector[N_obs] y_obs;
  real U;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  sigma ~ normal(0, 10);
  y_obs ~ normal(mu, sigma);
  target += N_cens * normal_lccdf(U | mu, sigma);
}
";

# ╔═╡ 73c3da6e-9aec-4f64-a920-73b54e73a8fb
begin
	fit_latent = stan(StanModel("censored_latent", stan_censored_latent), Sample(); data = cens_data, seed = 1)
	fit_integrated = stan(StanModel("censored_integrated", stan_censored_integrated), Sample(); data = cens_data, seed = 1)
	fit_dropped = stan(StanModel("censored_integrated", stan_censored_integrated), Sample();
		data = merge(cens_data, (N_cens = 0,)), seed = 1)
	vcat([insertcols!(fit_summary(f, [:mu, :sigma])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%")]], 1, :model => m)
		for (m, f) in ["latent y_cens" => fit_latent, "integrated out" => fit_integrated,
			"censored values dropped" => fit_dropped]]...)
end

# ╔═╡ aeafb7d1-9a63-41f5-8eea-e9c65c21ba19
md"
The latent and integrated models agree (true values 5 and 2); dropping the censored values biases both parameters down. In the latent version, the posterior draws of `y_cens` are imputations of the censored values, which the integrated version does not provide.
"

# ╔═╡ 913f60d6-4317-47cf-b273-dea29432d519
md" ### 5.5 Generative and partially generative models: binomial or negative-binomial sampling."

# ╔═╡ b74b35e2-580c-4f1f-9778-27137da3a2dd
md"
Suppose 7 successes were seen in 20 trials. Whether the number of trials was fixed (binomial) or sampling continued until the 7th success (negative binomial), the likelihoods are proportional, and with a uniform prior the posterior is beta(8, 14) either way. The replicated data differ, though: the binomial model replicates datasets with 20 trials, the negative-binomial model datasets with 7 successes.
"

# ╔═╡ e8fad455-53f1-4ff4-9050-b95334cf3823
let
	rng = Xoshiro(2)
	θ = rand(rng, Beta(8, 14), 10_000)
	y_rep = rand.(rng, Binomial.(20, θ))
	n_rep = 7 .+ rand.(rng, NegativeBinomial.(7, θ))
	f = Figure(; size = (900, 350))
	ax1 = Axis(f[1, 1]; title = "Binomial: successes in 20 trials", xlabel = "y_rep")
	hist!(ax1, y_rep; bins = -0.5:1:20.5, color = :steelblue)
	ax2 = Axis(f[1, 2]; title = "Negative binomial: trials until 7 successes", xlabel = "n_rep")
	hist!(ax2, n_rep[n_rep .<= 60]; bins = 6.5:1:60.5, color = :steelblue)
	ax3 = Axis(f[1, 3]; title = "Proportion of successes", xlabel = "y_rep / n_rep")
	density!(ax3, y_rep ./ 20; color = (:steelblue, 0.4), label = "binomial")
	density!(ax3, 7 ./ n_rep; color = (:red, 0.4), label = "negative binomial")
	axislegend(ax3)
	f
end

# ╔═╡ Cell order:
# ╠═cd121122-f25f-497f-8401-65c581bbd8d4
# ╠═3083eb97-a3c1-417c-b18b-52b716eb6a53
# ╠═16c5e656-125b-4ad4-a6cb-5d152510994b
# ╟─842be103-6d13-4a8b-a1dd-1e23e8af1a8d
# ╟─2275af7d-cd08-459e-a8ce-ebf8dec4112e
# ╠═d30f90a2-d528-4d1a-b1f8-df6943782aff
# ╟─88a6f443-3a75-4b64-a75a-6e5803ffdd2f
# ╟─4c65aa4e-7c3e-472e-be0f-7e17af3b81ff
# ╟─d278c005-92ab-4f77-a00b-31a7567e83d3
# ╠═c019e4c8-c51c-4581-a736-75c3cc1da5a0
# ╟─94efbb3d-de30-4811-929b-d42387cbeabd
# ╠═d9459cb5-ef78-41c1-a34f-c46d041f6710
# ╠═0c704586-03c0-45b6-a222-e7a0830f178c
# ╠═2cb3f1d1-15c8-4fc0-b61b-3e2d425b5734
# ╟─43bed269-40d4-43d5-bbd6-fb32fa41336d
# ╠═6d273b05-76f2-40be-8049-9e3c7da8f472
# ╟─f3affdca-11a9-422c-b35d-6accd1d1b6fc
# ╟─a1ff75b6-7056-4163-a5af-10ccdc18179b
# ╠═ef1a6db9-b945-4679-a284-8bf42e546838
# ╟─d589f06c-72a9-47cf-8682-9dc3b9d3eb58
# ╠═b0700f3d-c529-47cf-9b71-4e04f7ec4fed
# ╟─e45ba05f-e3e0-4a00-a1e7-994126e6d1ed
# ╠═d84b78c8-12e7-4634-b3c0-407bd3b0122b
# ╠═6b0141d2-8ddb-409f-8cc9-104b98877492
# ╠═fd20c6a2-6d7d-4024-9f11-00759a53325b
# ╠═ac058db0-1b6a-47a8-a82c-74d51f4aede8
# ╟─6c98f2e8-5b85-4da2-856d-4526da8b87e4
# ╠═e818d423-033d-4592-a6e1-b67c39f154a3
# ╠═fbed3370-d400-4f71-9396-e5a7494a95bb
# ╟─5324afe0-35fe-4aaf-b727-7fd14a5ff6a9
# ╠═0a067fab-7510-4f19-a9af-48e30296c022
# ╟─4d7ee898-51e6-4971-b754-6cd548481414
# ╠═366adeda-7964-48be-84b7-3754e4ae17a4
# ╠═cfa488a5-6718-43ee-bb7c-1b7e01f638cf
# ╟─f99e2987-9326-42b0-a9a6-0b642dce4d3d
# ╟─547e2056-1a51-40c4-a6ff-2a6b043da611
# ╠═6b6a7f93-01d3-45ff-a2c5-d9504b8e16ef
# ╠═7bb71157-8634-4402-b650-55324321619e
# ╟─3e059ac4-4009-4982-b83e-809dbe106904
# ╟─ade522f2-2539-465e-91a8-559cb7018d66
# ╠═4bc57461-7131-4c4f-a6e8-5fbcfd916d9d
# ╠═86647f91-206f-4cd6-9a9b-d021ae89874d
# ╠═06fb48c7-4c45-4123-81db-a7515adfe401
# ╠═73c3da6e-9aec-4f64-a920-73b54e73a8fb
# ╟─aeafb7d1-9a63-41f5-8eea-e9c65c21ba19
# ╟─913f60d6-4317-47cf-b273-dea29432d519
# ╟─b74b35e2-580c-4f1f-9778-27137da3a2dd
# ╠═e8fad455-53f1-4ff4-9050-b95334cf3823
