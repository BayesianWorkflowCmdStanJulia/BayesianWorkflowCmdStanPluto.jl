### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ efc7025e-e9c4-4b75-93b5-acef83ffd0b3
using Pkg

# ╔═╡ b3e4a8bd-e809-4978-8fff-bf897543001f
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ e7d00dd5-c24d-49e8-984c-afa68ce9710c
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ a9273414-3a0c-4357-be94-a6ab272d69ff
md" ## Chapter 2 - Statistical modeling and workflow."

# ╔═╡ 0f0676ea-0fd0-4bed-a71f-b41f30294c84
md" ##### Set page layout for notebook."

# ╔═╡ b4adce15-9450-45c4-abfb-4e71a1660618
notebook_layout()

# ╔═╡ cef982ee-f7d2-465f-b7c7-e5d56f06a9c0
md"
Chapter 2 has no code or data in the book's repository. This notebook illustrates three of its ideas with simulated data:

* Section 2.1: a joint distribution of predictions, as a matrix of simulations, answers questions that separate predictions cannot.
* Section 2.3: the four modeling scenarios, from a model that contains the true process to a model with a programming error.
* Exercise 2.4: the cell cultures in dishes, analysed with 30 or with 5 observations per treatment, and with a hierarchical model.
"

# ╔═╡ be3195aa-8eec-4969-b431-6e218357aeed
md" ### 2.1 A joint distribution as a matrix of simulations."

# ╔═╡ a40d6c07-1c1f-4a8f-8240-15cbdcff26af
md"
The book's example is a forecast of the electoral votes in a U.S. presidential election. The state outcomes are dependent, so the national result cannot be built from 50 separate state forecasts. The numbers below are **invented** (50 imaginary states); only the structure matters.

The forecast vote share in state ``j`` is ``\tilde{y}_j = \mu_j + \delta + \epsilon_j``, with a national error ``\delta`` shared by all states and a state error ``\epsilon_j``. Each row of the matrix of simulations is one draw of all 50 state outcomes, and the electoral votes of the candidate are ``\sum_j E_j \, 1(\tilde{y}_j > 0.5)``.
"

# ╔═╡ 16fa302a-0766-465c-a397-07aca708b310
begin
	Random.seed!(2)
	n_states = 50
	E = rand(3:40, n_states)                      # invented electoral votes
	μ = clamp.(0.5 .+ 0.08 .* randn(n_states), 0.3, 0.7)    # invented forecast means
	σ_national, σ_state = 0.025, 0.025
	n_draws = 10_000
end;

# ╔═╡ f70163e4-1a2f-48eb-943a-7adada664b95
begin
	# Joint simulations: one shared national error per draw
	δ = σ_national .* randn(n_draws)
	y_joint = μ' .+ δ .+ σ_state .* randn(n_draws, n_states)

	# Wrong: the same marginal uncertainty for every state, but independent states
	σ_total = sqrt(σ_national^2 + σ_state^2)
	y_indep = μ' .+ σ_total .* randn(n_draws, n_states)

	ev_joint = vec(sum((y_joint .> 0.5) .* E'; dims = 2))
	ev_indep = vec(sum((y_indep .> 0.5) .* E'; dims = 2))
	majority = sum(E) ÷ 2 + 1
end;

# ╔═╡ d0c17fa9-8fb0-41af-b3bd-217af7830f67
DataFrame(
	simulation = ["joint", "independent states"],
	mean_ev = [mean(ev_joint), mean(ev_indep)],
	sd_ev = [std(ev_joint), std(ev_indep)],
	pr_majority = [mean(ev_joint .>= majority), mean(ev_indep .>= majority)])

# ╔═╡ 89ac7cb6-5c08-4b78-86b9-ad4177dd8fb5
let
	f = Figure(; size = default_figure_resolution)
	for (i, (ev, title)) in enumerate([(ev_joint, "Joint simulations of the 50 states"),
			(ev_indep, "Treating the states as independent")])
		ax = Axis(f[1, i]; title, xlabel = "Electoral votes", ylabel = "Draws")
		xlims!(ax, extrema(vcat(ev_joint, ev_indep))...)
		hist!(ax, ev; bins = 50, color = :lightgrey, strokewidth = 1, strokecolor = :grey)
		vlines!(ax, [majority]; color = :red)
	end
	f
end

# ╔═╡ 3a89a7e3-e3fe-4c1a-bb6d-ee6d1d52575b
md"
Both sets of simulations have the same forecast for every single state, but ignoring the shared national error makes the forecast of the total far too certain.
"

# ╔═╡ de3370f5-d90a-4c11-8ed2-b8e7b4879d07
md" ### 2.3 Four modeling scenarios."

# ╔═╡ 24fc58c5-4f1b-425d-bab7-d4654fad4d9e
md"
All four scenarios use the same kind of data: ``y`` depends on ``x`` through a quadratic curve. The truth is known because we simulate it.

1. The model includes the process that generated the data.
2. The model does not contain the true process, but reproduces the important aspects of the data.
3. The model misses an important aspect of the data.
4. The coded model is not the model we meant to fit.
"

# ╔═╡ 7d1884c0-0fa5-41e1-97d1-72731980756c
true_pars = (a = 1.0, b = 2.0, c = -0.8, sigma = 0.5);

# ╔═╡ 54a26421-95c4-4eec-b863-0887f5a72bd4
function simulate_data(n; noise = :normal, seed = 1)
	rng = Xoshiro(seed)
	x = sort(4 .* rand(rng, n) .- 2)
	e = noise === :normal ? randn(rng, n) : rand(rng, TDist(4), n) ./ sqrt(2)
	y = true_pars.a .+ true_pars.b .* x .+ true_pars.c .* x .^ 2 .+ true_pars.sigma .* e
	DataFrame(; x, y)
end

# ╔═╡ ea592280-1985-4624-a2bc-60a2e4926baa
md" ##### The Stan models: a quadratic and a linear regression."

# ╔═╡ c76fa745-b5d6-4a20-919f-ec04d05bde4e
stan_quadratic = "
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b, c;
  real<lower=0> sigma;
}
model {
  {a, b, c} ~ normal(0, 5);
  sigma ~ exponential(1);
  y ~ normal(a + b * x + c * square(x), sigma);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    real mu_i = a + b * x[i] + c * square(x[i]);
    log_lik[i] = normal_lpdf(y[i] | mu_i, sigma);
    y_rep[i] = normal_rng(mu_i, sigma);
  }
}
";

# ╔═╡ add90a36-3c52-4651-942a-080d912727f6
stan_linear = "
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  {a, b} ~ normal(0, 5);
  sigma ~ exponential(1);
  y ~ normal(a + b * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    log_lik[i] = normal_lpdf(y[i] | a + b * x[i], sigma);
    y_rep[i] = normal_rng(a + b * x[i], sigma);
  }
}
";

# ╔═╡ 1bd77c16-5450-4167-844f-13050778dc99
md"
The model for scenario 4 is the quadratic model with a typical slip: the scale of the normal distribution is written as ``\sigma^2``, as in the ``\text{normal}(\mu, \sigma^2)`` notation of many textbooks, while Stan expects the standard deviation.
"

# ╔═╡ 59b49061-51c4-4537-b065-905fa7c4156e
stan_buggy = replace(stan_quadratic, "c * square(x), sigma);" => "c * square(x), sigma^2);");

# ╔═╡ 5bd35735-c74c-40a6-b8e8-c68bc6b613e5
begin
	m_quadratic = StanModel("quadratic", stan_quadratic)
	m_linear = StanModel("linear", stan_linear)
	m_buggy = StanModel("quadratic_buggy", stan_buggy)
end;

# ╔═╡ 15347348-5076-424e-9b94-4e0df9708430
function fit_model(m, df; seed = 1)
	fit = stan(m, Sample(); data = (N = nrow(df), x = df.x, y = df.y), seed)
	post = posterior_df(fit)
	log_lik = Matrix(select(post, r"^log_lik"))
	y_rep = Matrix(select(post, r"^y_rep"))
	pars = select(post, Not(r"^log_lik|^y_rep"))
	(; fit, pars, log_lik, y_rep, loo = psisloo(log_lik))
end

# ╔═╡ 60b5a35f-fc98-48f3-949d-dfe3e001b6db
function recovery(pars)
	df = model_summary(pars, names(pars))
	truth = [getproperty(true_pars, Symbol(p)) for p in df.parameters]
	lower = [quantile(pars[:, p], 0.05) for p in df.parameters]
	upper = [quantile(pars[:, p], 0.95) for p in df.parameters]
	DataFrame(parameter = df.parameters, truth = truth, median = df.median,
		q05 = lower, q95 = upper, covered = lower .<= truth .<= upper)
end

# ╔═╡ 34c08e8a-dd33-472c-98c5-ac70ca35c6e8
md" #### Scenario 1: the model includes the process that generated the data."

# ╔═╡ 0f0039b9-3396-4964-8e47-5941feb6a99f
begin
	d1 = simulate_data(100; noise = :normal, seed = 1)
	s1 = fit_model(m_quadratic, d1)
	recovery(s1.pars)
end

# ╔═╡ 111f0a2e-9411-47df-847c-3c1f80e719b6
md"
All 90% intervals cover the values used to simulate the data. This is the only scenario in which we can check that directly, which is why simulated-data experiments are so useful for building trust in a model and its computation.
"

# ╔═╡ dfb4f79d-5757-4b06-9abd-30c7f0eea08b
md" #### Scenario 2: a good model that is not the true model."

# ╔═╡ 1e109361-5456-4d6e-b0cb-9effdada42e0
md"
Now the errors come from a Student-t distribution with 4 degrees of freedom, scaled so that their standard deviation is ``\sigma`` again. The quadratic model with normal errors does not contain this process.
"

# ╔═╡ 92878686-3f8e-4d2e-9ca2-498356263c8f
begin
	d2 = simulate_data(100; noise = :t, seed = 2)
	s2 = fit_model(m_quadratic, d2)
	recovery(s2.pars)
end

# ╔═╡ cbd48dfa-52c0-402a-9e2c-29c120f2e63c
md" #### Scenario 3: a model that misses an important aspect of the data."

# ╔═╡ 7fd29371-b59b-49fc-9f7b-6293989c564c
begin
	s3 = fit_model(m_linear, d1)
	model_summary(s3.pars, names(s3.pars))
end

# ╔═╡ 5a69d546-6b82-4a37-b80a-67ae21dbe138
md"
The linear model fits without any computational problem, so the fit alone tells us nothing. A posterior predictive check shows the misfit: the replicated data from the linear model cannot reproduce the curvature in the data.
"

# ╔═╡ 18e44b40-f75b-4ce6-b3c6-3a4b63e0897a
function ppc_plot!(f, pos, d, s, title)
	ax = Axis(f[pos...]; title, xlabel = "x", ylabel = "y")
	for i in 1:25
		scatter!(ax, d.x, s.y_rep[i, :]; color = (:grey, 0.15), markersize = 4)
	end
	scatter!(ax, d.x, d.y; color = :black, markersize = 6)
	ax
end

# ╔═╡ 8edbf99e-f80f-412c-b82f-4f0528fe2f96
let
	f = Figure(; size = default_figure_resolution)
	ppc_plot!(f, (1, 1), d1, s1, "Scenario 1: quadratic model")
	ppc_plot!(f, (1, 2), d2, s2, "Scenario 2: quadratic model, t errors")
	ppc_plot!(f, (1, 3), d1, s3, "Scenario 3: linear model")
	f
end

# ╔═╡ eaf7a5d3-4cea-4ffa-9d8b-4fa3d2539d40
md"
A numerical check: the mean of ``y`` among the 20% of observations with the largest ``|x|``, for the data and for each replicated dataset. The posterior predictive p-value is the share of replications with a smaller value than the data.
"

# ╔═╡ 261b0bbb-ab15-4d24-9524-4ca4d86676c0
let
	idx(d) = sortperm(abs.(d.x); rev = true)[1:20]
	T(d, yy) = mean(yy[idx(d)])
	rows = map([("scenario 1", d1, s1), ("scenario 2", d2, s2), ("scenario 3", d1, s3)]) do (name, d, s)
		t_rep = [T(d, s.y_rep[i, :]) for i in 1:size(s.y_rep, 1)]
		(scenario = name, T_data = T(d, d.y), T_rep_mean = mean(t_rep), p_value = mean(t_rep .< T(d, d.y)))
	end
	DataFrame(rows)
end

# ╔═╡ dede8dc9-fdfe-4445-895f-0f2668fd6be5
md"
Leave-one-out cross validation (PSIS-LOO) of the two models fitted to the same data says the same thing in terms of predictive performance:
"

# ╔═╡ 9665629b-da5b-47ff-ab06-402ca4143cf0
DataFrame(model = ["quadratic", "linear"],
	elpd_loo = [s1.loo[1], s3.loo[1]],
	pareto_k = [pk_qualify(s1.loo[3]), pk_qualify(s3.loo[3])])

# ╔═╡ 3d3bd647-6867-4428-a889-d7efec8a00cb
md" #### Scenario 4: the coded model is not the model we meant to fit."

# ╔═╡ 6940531a-d0f9-4cec-aab6-ef3026b9a98e
begin
	s4 = fit_model(m_buggy, d1)
	recovery(s4.pars)
end

# ╔═╡ 35c089be-25a7-44ed-b70f-77aff71bf3f6
md"
Again the fit runs without any warning, and a posterior predictive check would even look fine, as the model still fits the data (with ``\sigma^2`` playing the role of the standard deviation). Only the comparison with the known value used to simulate the data shows the problem: the interval for ``\sigma`` does not contain 0.5, because the posterior of ``\sigma`` is near ``\sqrt{0.5} \approx 0.71``. This is the reason to fit a new model to simulated data first.
"

# ╔═╡ 76903f25-fb5f-4bd1-bfd9-b8c3ce865233
md" ### Exercise 2.4: cell cultures in dishes."

# ╔═╡ 0ab89d9b-b27f-4705-8430-2dda73391280
md"
Two treatments, five dishes per treatment and six cultures per dish. The classical estimate of the treatment effect is the difference of the two averages under either analysis; only its standard error differs:

1. ``n = 30`` per treatment, treating all cultures as independent.
2. ``n = 5`` per treatment, using the dish means.

Simulate the experiment many times, with and without dish effects (standard deviation ``\tau`` of the dish effects), and count how often the 95% interval of each analysis covers the true effect.
"

# ╔═╡ 0b8ef93c-788d-4e14-8927-d5b413719cc9
function simulate_dishes(; effect = 1.0, tau = 0.0, sigma = 1.0, n_dish = 5, n_cult = 6, rng = Random.default_rng())
	dish_effects = tau .* randn(rng, 2n_dish)
	treat = repeat([0, 1]; inner = n_dish)
	rows = [(dish = j, treat = treat[j], y = effect * treat[j] + dish_effects[j] + sigma * randn(rng))
		for j in 1:2n_dish for _ in 1:n_cult]
	DataFrame(rows)
end

# ╔═╡ ff325c04-dbf8-4358-a829-1e9bce49d9a1
function classical(df)
	y0, y1 = df.y[df.treat .== 0], df.y[df.treat .== 1]
	est = mean(y1) - mean(y0)
	se_30 = sqrt(var(y1) / length(y1) + var(y0) / length(y0))
	dm = combine(groupby(df, [:dish, :treat]), :y => mean => :y)
	m0, m1 = dm.y[dm.treat .== 0], dm.y[dm.treat .== 1]
	se_5 = sqrt(var(m1) / length(m1) + var(m0) / length(m0))
	(; est, se_30, se_5)
end

# ╔═╡ b4f35c5f-a4ac-40c8-865a-cc6aaa988593
dish_coverage = let
	rng = Xoshiro(24)
	rows = []
	for tau in [0.0, 0.25, 0.5, 1.0]
		res = [classical(simulate_dishes(; tau, rng)) for _ in 1:2000]
		cover(se, q) = mean(abs(r.est - 1.0) <= q * getproperty(r, se) for r in res)
		push!(rows, (tau = tau,
			mean_se_n30 = mean(r.se_30 for r in res), mean_se_n5 = mean(r.se_5 for r in res),
			sd_estimate = std([r.est for r in res]),
			coverage_n30 = cover(:se_30, quantile(TDist(58), 0.975)),
			coverage_n5 = cover(:se_5, quantile(TDist(8), 0.975))))
	end
	DataFrame(rows)
end

# ╔═╡ dc406a9f-96fb-412b-8ba5-28820f3a7fe2
md"
Without dish effects both analyses give about 95% coverage, and the dish-mean analysis loses little: its standard error is close to that of the 30-observation analysis. With dish effects, the analysis that treats the 30 cultures as independent gives standard errors that are too small, and its intervals undercover. Analysis (ii) is the safer one and costs little when there are no dish effects.
"

# ╔═╡ 7774faa9-0e3a-4c5a-9cd8-3bdf0d63fc0a
md" #### A Bayesian model: dish effects as part of the model (exercise 2.4(b))."

# ╔═╡ 72abccca-0043-4c19-8fe8-8232360b260c
md"
``y_{ij} \sim \text{normal}(\mu + \theta \, \text{treat}_j + \alpha_j, \sigma)``, ``\alpha_j \sim \text{normal}(0, \tau)``, written with a non-centered parameterization of the dish effects. The data tell us how large ``\tau`` is, instead of us choosing between ``\tau = 0`` (analysis i) and leaving ``\tau`` unconstrained (analysis ii).
"

# ╔═╡ 03b1800e-6530-4dbd-8f10-d990723de449
stan_dishes = "
data {
  int N;
  int J;
  array[N] int<lower=1, upper=J> dish;
  vector[J] treat;
  vector[N] y;
}
parameters {
  real mu;
  real theta;
  real<lower=0> tau;
  real<lower=0> sigma;
  vector[J] z;
}
transformed parameters {
  vector[J] alpha = tau * z;
}
model {
  mu ~ normal(0, 5);
  theta ~ normal(0, 5);
  tau ~ normal(0, 1);
  sigma ~ exponential(1);
  z ~ std_normal();
  y ~ normal(mu + theta * treat[dish] + alpha[dish], sigma);
}
";

# ╔═╡ 0ecf8df2-c09c-4e9a-8145-b47d8c2d5d9c
begin
	dishes = simulate_dishes(; tau = 0.5, rng = Xoshiro(3))
	m_dishes = StanModel("dishes", stan_dishes)
	dish_data = (N = nrow(dishes), J = 10, dish = dishes.dish,
		treat = Float64.(repeat([0, 1]; inner = 5)), y = dishes.y)
	fit_dishes = stan(m_dishes, Sample(); data = dish_data, seed = 3)
	fit_summary(fit_dishes, [:mu, :theta, :tau, :sigma])
end

# ╔═╡ 5463c0dc-1b05-4cdf-91dd-a81a17a8ef08
let
	c = classical(dishes)
	post = posterior_df(fit_dishes)
	DataFrame(analysis = ["(i) n = 30", "(ii) n = 5", "hierarchical model"],
		estimate = [c.est, c.est, mean(post.theta)],
		std_err = [c.se_30, c.se_5, std(post.theta)])
end

# ╔═╡ Cell order:
# ╠═efc7025e-e9c4-4b75-93b5-acef83ffd0b3
# ╠═b3e4a8bd-e809-4978-8fff-bf897543001f
# ╠═e7d00dd5-c24d-49e8-984c-afa68ce9710c
# ╟─a9273414-3a0c-4357-be94-a6ab272d69ff
# ╟─0f0676ea-0fd0-4bed-a71f-b41f30294c84
# ╠═b4adce15-9450-45c4-abfb-4e71a1660618
# ╟─cef982ee-f7d2-465f-b7c7-e5d56f06a9c0
# ╟─be3195aa-8eec-4969-b431-6e218357aeed
# ╟─a40d6c07-1c1f-4a8f-8240-15cbdcff26af
# ╠═16fa302a-0766-465c-a397-07aca708b310
# ╠═f70163e4-1a2f-48eb-943a-7adada664b95
# ╠═d0c17fa9-8fb0-41af-b3bd-217af7830f67
# ╠═89ac7cb6-5c08-4b78-86b9-ad4177dd8fb5
# ╟─3a89a7e3-e3fe-4c1a-bb6d-ee6d1d52575b
# ╟─de3370f5-d90a-4c11-8ed2-b8e7b4879d07
# ╟─24fc58c5-4f1b-425d-bab7-d4654fad4d9e
# ╠═7d1884c0-0fa5-41e1-97d1-72731980756c
# ╠═54a26421-95c4-4eec-b863-0887f5a72bd4
# ╟─ea592280-1985-4624-a2bc-60a2e4926baa
# ╠═c76fa745-b5d6-4a20-919f-ec04d05bde4e
# ╠═add90a36-3c52-4651-942a-080d912727f6
# ╟─1bd77c16-5450-4167-844f-13050778dc99
# ╠═59b49061-51c4-4537-b065-905fa7c4156e
# ╠═5bd35735-c74c-40a6-b8e8-c68bc6b613e5
# ╠═15347348-5076-424e-9b94-4e0df9708430
# ╠═60b5a35f-fc98-48f3-949d-dfe3e001b6db
# ╟─34c08e8a-dd33-472c-98c5-ac70ca35c6e8
# ╠═0f0039b9-3396-4964-8e47-5941feb6a99f
# ╟─111f0a2e-9411-47df-847c-3c1f80e719b6
# ╟─dfb4f79d-5757-4b06-9abd-30c7f0eea08b
# ╟─1e109361-5456-4d6e-b0cb-9effdada42e0
# ╠═92878686-3f8e-4d2e-9ca2-498356263c8f
# ╟─cbd48dfa-52c0-402a-9e2c-29c120f2e63c
# ╠═7fd29371-b59b-49fc-9f7b-6293989c564c
# ╟─5a69d546-6b82-4a37-b80a-67ae21dbe138
# ╠═18e44b40-f75b-4ce6-b3c6-3a4b63e0897a
# ╠═8edbf99e-f80f-412c-b82f-4f0528fe2f96
# ╟─eaf7a5d3-4cea-4ffa-9d8b-4fa3d2539d40
# ╠═261b0bbb-ab15-4d24-9524-4ca4d86676c0
# ╟─dede8dc9-fdfe-4445-895f-0f2668fd6be5
# ╠═9665629b-da5b-47ff-ab06-402ca4143cf0
# ╟─3d3bd647-6867-4428-a889-d7efec8a00cb
# ╠═6940531a-d0f9-4cec-aab6-ef3026b9a98e
# ╟─35c089be-25a7-44ed-b70f-77aff71bf3f6
# ╟─76903f25-fb5f-4bd1-bfd9-b8c3ce865233
# ╟─0ab89d9b-b27f-4705-8430-2dda73391280
# ╠═0b8ef93c-788d-4e14-8927-d5b413719cc9
# ╠═ff325c04-dbf8-4358-a829-1e9bce49d9a1
# ╠═b4f35c5f-a4ac-40c8-865a-cc6aaa988593
# ╟─dc406a9f-96fb-412b-8ba5-28820f3a7fe2
# ╟─7774faa9-0e3a-4c5a-9cd8-3bdf0d63fc0a
# ╟─72abccca-0043-4c19-8fe8-8232360b260c
# ╠═03b1800e-6530-4dbd-8f10-d990723de449
# ╠═0ecf8df2-c09c-4e9a-8145-b47d8c2d5d9c
# ╠═5463c0dc-1b05-4cdf-91dd-a81a17a8ef08
