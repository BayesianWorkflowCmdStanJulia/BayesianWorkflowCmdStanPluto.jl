### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 82860160-9075-4837-b6d1-fc53f17c7542
using Pkg

# ╔═╡ 6dc86fda-2c38-40ad-9ae2-7f9fcf375da8
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ aec7e216-3190-4996-beb8-8c8896a42f71
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ b7578778-e2b3-4301-ad08-682c9f902c9b
md" ## Chapter 7.5 - Prediction, generalization, and causal inference: exercises."

# ╔═╡ 58902756-0688-4265-96a0-db49383322db
md" ##### Set page layout for notebook."

# ╔═╡ c5d571c1-5bce-49c9-b4ac-3ce13d97642d
notebook_layout()

# ╔═╡ 3d228d0a-4499-4fea-a25d-f20c4054d2df
md"""
Worked versions of exercise 7.2 (type S and type M errors under selection on statistical significance) and exercise 7.4 (survey incentives, data from Singer et al. via the book's `exercises/chapter_07`). These are not in the book's code.
"""

# ╔═╡ 593d28da-ba4e-439a-a53f-5831e2eed293
md" ### Exercise 7.2: selection on statistical significance."

# ╔═╡ 8b1e90d0-8504-447d-ba42-ad329d96c373
md"
True effects ``\theta_j \sim \text{normal}(\mu, \sigma)``, estimates ``\hat{\theta}_j \sim \text{normal}(\theta_j, 1)`` (so the estimate is the z-score), two-sided p-values. (a) The distributions of z-scores and p-values for a few ``(\mu, \sigma)``:
"

# ╔═╡ 39e5d04b-5395-41f3-9e3f-71ec129ede23
let
	rng = Xoshiro(1)
	settings = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.5), (2.0, 2.0)]
	f = Figure(; size = (1100, 480))
	for (i, (μ, σ)) in enumerate(settings)
		zs = μ .+ σ .* randn(rng, 100_000) .+ randn(rng, 100_000)
		p = 2 .* ccdf.(Normal(), abs.(zs))
		ax = Axis(f[1, i]; title = "μ = $μ, σ = $σ", xlabel = "z")
		hist!(ax, clamp.(zs, -8, 8); bins = 60, color = :steelblue)
		hideydecorations!(ax)
		ax = Axis(f[2, i]; xlabel = "p-value")
		hist!(ax, p; bins = 20, color = :grey)
		hideydecorations!(ax)
	end
	f
end

# ╔═╡ 68907479-ae14-4592-9ce3-c37e27c36eb1
md"
(b) Publish only the results with ``|z| > 1.96``. Type S error: the probability that a published estimate has the wrong sign. Type M error: the exaggeration factor, here the average ``|\hat{\theta}|`` over the average ``|\theta|`` among published results (the average of the ratios is unstable when ``\theta`` is near zero).
"

# ╔═╡ 77a5d781-697e-41ee-b7c1-deb991eefef6
function type_s_m(μ, σ; S = 200_000, rng = Xoshiro(2))
	θ = μ .+ σ .* randn(rng, S)
	est = θ .+ randn(rng, S)
	pub = abs.(est) .> 1.96
	(published = mean(pub), type_S = mean(sign.(est[pub]) .!= sign.(θ[pub])),
	 type_M = mean(abs.(est[pub])) / mean(abs.(θ[pub])))
end;

# ╔═╡ 441846cf-bc33-4ad4-98e0-305a97ea71a2
let
	σs = 0.1:0.1:3
	f = Figure(; size = (1000, 400))
	axS = Axis(f[1, 1]; xlabel = "σ (sd of true effects)", ylabel = "type S error")
	axM = Axis(f[1, 2]; xlabel = "σ (sd of true effects)", ylabel = "exaggeration (type M)", yscale = log10)
	for μ in (0.0, 0.5, 1.0, 2.0)
		r = type_s_m.(μ, σs)
		lines!(axS, σs, getfield.(r, :type_S); label = "μ = $μ")
		lines!(axM, σs, getfield.(r, :type_M); label = "μ = $μ")
	end
	axislegend(axS)
	f
end

# ╔═╡ cf6dde38-617e-46b7-a145-8a12ccfdf68d
md"
When true effects are small compared with the standard error, the published estimates are badly exaggerated, and a sizable share has the wrong sign.
"

# ╔═╡ 34909992-9cc4-4303-ac3e-ea5bec51e4d3
md" ### Exercise 7.4: the effects of survey incentives."

# ╔═╡ 043c1dce-00b9-4680-b9f8-824d9022b498
begin
	incentives = CSV.read(bw_datadir("incentives", "incentives.csv"), DataFrame)
	incentives.survey = groupindices(groupby(incentives, :sid))
	(conditions = nrow(incentives), surveys = maximum(incentives.survey))
end

# ╔═╡ f71b3ca5-1b0e-49b3-95b8-401cc973dd84
md"
(a) The increase in response rate over the lowest-value condition in the same survey, against the increase in incentive value, by mode:
"

# ╔═╡ 72879c3e-c83e-4b7c-bac1-f5b06e41b56f
let
	d = dropmissing(incentives, [:r_dif, :v_dif])
	f = Figure(; size = (750, 420))
	ax = Axis(f[1, 1]; xlabel = "Increase in incentive value (1999 dollars)", ylabel = "Increase in response rate")
	for (m, label, color) in [(-0.5, "telephone", :blue), (0.5, "face-to-face", :red)]
		s = d[d.m .== m, :]
		scatter!(ax, s.v_dif, s.r_dif; color, label)
	end
	hlines!(ax, [0]; color = :grey)
	axislegend(ax; position = :rb)
	f
end

# ╔═╡ 9b3a8585-0241-48f7-8ec2-b7c05a7da1e2
md"
(b) A hierarchical linear model for all 101 conditions: a varying intercept for each survey and an incentive effect that depends on value (per \$10), timing, form, mode and burden, plus the value × mode interaction. The data-level sd combines the binomial sampling variance ``r(1-r)/n`` with extra variation ``\sigma``. Strong priors, normal(0, 0.1) on all effects (response rates change by a few percentage points), keep the estimates stable.
"

# ╔═╡ 9708f769-957e-4d3e-bccc-bec545388896
stan_incentives_linear = "
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> survey;
  vector[N] r, n, I, v, t, f, m, b;
}
transformed data {
  vector[N] se = sqrt(r .* (1 - r) ./ n);
  matrix[N, 7] X = append_col(append_col(append_col(I, I .* v / 10), append_col(I .* t, I .* f)),
                              append_col(append_col(I .* m, I .* b), I .* v / 10 .* m));
}
parameters {
  real mu_a;
  real<lower=0> tau_a;
  vector[J] z_a;
  vector[7] beta;
  real<lower=0> sigma;
}
transformed parameters {
  vector[J] a = mu_a + tau_a * z_a;
}
model {
  mu_a ~ normal(0.5, 0.3);
  tau_a ~ normal(0, 0.3);
  z_a ~ std_normal();
  beta ~ normal(0, 0.1);
  sigma ~ normal(0, 0.1);
  r ~ normal(a[survey] + X * beta, sqrt(square(sigma) + square(se)));
}
";

# ╔═╡ fdac135f-b1ef-4906-aff9-8f30a1a98e31
incentive_data = (N = nrow(incentives), J = maximum(incentives.survey), survey = incentives.survey,
	r = incentives.r, n = Float64.(incentives.basen), I = Float64.(incentives.I), v = incentives.v,
	t = incentives.t, f = incentives.f, m = incentives.m, b = incentives.b);

# ╔═╡ a16f38e1-d2c3-474d-8351-945d3003b985
begin
	fit_inc = stan(StanModel("incentives_linear", stan_incentives_linear), Sample(; delta = 0.95); data = incentive_data, seed = 1)
	names_beta = ["incentive", "value per \$10", "timing (before − after)", "form (cash − gift)",
		"mode (face-to-face − phone)", "burden (high − low)", "value × mode"]
	s = fit_summary(fit_inc, [:beta])
	DataFrame(effect = names_beta, mean = s.Mean, sd = s.StdDev, q05 = s[:, "5%"], q95 = s[:, "95%"], R_hat = s.R_hat)
end

# ╔═╡ 08c872eb-e866-4097-afc6-7031e0c20f5d
sampler_diagnostics(fit_inc)

# ╔═╡ f5ebebd1-d5ca-4f5a-97bf-6d4565738f3b
md"
Incentives raise response rates by a few percentage points, more for higher values (about 1.4 points per \$10) and when given before the survey rather than promised. The estimates for form (cash versus gift) and mode are uncertain even in sign. Gelman, Stevens and Chan (2003) found cash better than gifts; with these strong priors and this simple model the data do not settle it. The priors keep the interactions from producing wild estimates.

(c) A nonlinear version: the number of respondents (``r \times n``, rounded) is binomial on the logit scale, with a normal error term per condition for overdispersion. The incentive effect on the probability scale depends on the baseline response rate, so it is summarized as an average predictive comparison over the incentive conditions (Section 7.1):
"

# ╔═╡ 1f56be69-e3e0-4370-aeb1-db8bb2ac86cd
stan_incentives_logit = "
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> survey;
  array[N] int<lower=0> n, y;
  vector[N] I, v, t, f, m, b;
}
transformed data {
  matrix[N, 7] X = append_col(append_col(append_col(I, I .* v / 10), append_col(I .* t, I .* f)),
                              append_col(append_col(I .* m, I .* b), I .* v / 10 .* m));
}
parameters {
  real mu_a;
  real<lower=0> tau_a;
  vector[J] z_a;
  vector[7] beta;
  real<lower=0> sigma;
  vector[N] eps;
}
transformed parameters {
  vector[J] a = mu_a + tau_a * z_a;
  vector[N] eta = a[survey] + X * beta + sigma * eps;
}
model {
  mu_a ~ normal(0, 1.5);
  tau_a ~ normal(0, 1.5);
  z_a ~ std_normal();
  beta ~ normal(0, 0.5);
  sigma ~ normal(0, 0.5);
  eps ~ std_normal();
  y ~ binomial_logit(n, eta);
}
generated quantities {
  real apc_incentive;
  {
    vector[N] diff = inv_logit(eta) - inv_logit(eta - X * beta);
    apc_incentive = dot_product(diff, I) / sum(I);
  }
}
";

# ╔═╡ e0c2cd67-89dd-463d-b78a-2e8ace72aa81
begin
	logit_data = (N = incentive_data.N, J = incentive_data.J, survey = incentives.survey, n = incentives.basen,
		y = round.(Int, incentives.r .* incentives.basen), I = incentive_data.I, v = incentives.v,
		t = incentives.t, f = incentives.f, m = incentives.m, b = incentives.b)
	fit_inc_logit = stan(StanModel("incentives_logit", stan_incentives_logit), Sample(; delta = 0.95); data = logit_data, seed = 1)
	fit_summary(fit_inc_logit, [:beta, :sigma, :apc_incentive])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%"), :R_hat]]
end

# ╔═╡ 4c4ba11a-5038-4a47-8cc2-eceddfaa85df
md"
`apc_incentive` is the average increase in response probability due to the incentives as given, over the 65 incentive conditions; it is close to the linear model's estimates, while the logit model keeps every prediction between 0 and 1.
"

# ╔═╡ Cell order:
# ╠═82860160-9075-4837-b6d1-fc53f17c7542
# ╠═6dc86fda-2c38-40ad-9ae2-7f9fcf375da8
# ╠═aec7e216-3190-4996-beb8-8c8896a42f71
# ╟─b7578778-e2b3-4301-ad08-682c9f902c9b
# ╟─58902756-0688-4265-96a0-db49383322db
# ╠═c5d571c1-5bce-49c9-b4ac-3ce13d97642d
# ╟─3d228d0a-4499-4fea-a25d-f20c4054d2df
# ╟─593d28da-ba4e-439a-a53f-5831e2eed293
# ╟─8b1e90d0-8504-447d-ba42-ad329d96c373
# ╠═39e5d04b-5395-41f3-9e3f-71ec129ede23
# ╟─68907479-ae14-4592-9ce3-c37e27c36eb1
# ╠═77a5d781-697e-41ee-b7c1-deb991eefef6
# ╠═441846cf-bc33-4ad4-98e0-305a97ea71a2
# ╟─cf6dde38-617e-46b7-a145-8a12ccfdf68d
# ╟─34909992-9cc4-4303-ac3e-ea5bec51e4d3
# ╠═043c1dce-00b9-4680-b9f8-824d9022b498
# ╟─f71b3ca5-1b0e-49b3-95b8-401cc973dd84
# ╠═72879c3e-c83e-4b7c-bac1-f5b06e41b56f
# ╟─9b3a8585-0241-48f7-8ec2-b7c05a7da1e2
# ╠═9708f769-957e-4d3e-bccc-bec545388896
# ╠═fdac135f-b1ef-4906-aff9-8f30a1a98e31
# ╠═a16f38e1-d2c3-474d-8351-945d3003b985
# ╠═08c872eb-e866-4097-afc6-7031e0c20f5d
# ╟─f5ebebd1-d5ca-4f5a-97bf-6d4565738f3b
# ╠═1f56be69-e3e0-4370-aeb1-db8bb2ac86cd
# ╠═e0c2cd67-89dd-463d-b78a-2e8ace72aa81
# ╟─4c4ba11a-5038-4a47-8cc2-eceddfaa85df
