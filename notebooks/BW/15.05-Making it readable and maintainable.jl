### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 337d3cac-22ff-4b1c-990b-fcc0f52c2be4
using Pkg

# ╔═╡ e80feb8a-7824-4bd1-a7e0-36faf18e1699
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 778514f5-e5e2-4eb7-a811-1104d6a719b1
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, data and CmdStan.jl
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 3ae1e056-3103-4f09-bb82-97ee3c031c9c
md" ## Chapter 15.5 - Statistical modeling as software development: making it readable and maintainable."

# ╔═╡ ff24f59d-91f1-4c62-9fb5-24a6d6d0c5fe
md" ##### Set page layout for notebook."

# ╔═╡ c4d06a66-6150-447c-8b49-0e450ef1ddb1
notebook_layout()

# ╔═╡ 76811ac5-df65-4032-97c2-0e673e40e864
md"""
The Stan examples of Section 15.5: declarations that document themselves, and `normal_lpdf` instead of a hand-written log density (checking that the two give the same posterior), and sharing code between a series of models through a Stan `functions` block assembled in Julia, so that a fix is made in one place.
"""

# ╔═╡ ceb5d6c7-e955-4ca1-aff6-82058e5e6ec8
md" ### Self-documenting declarations and library functions."

# ╔═╡ a2698b6f-7955-4f49-acf8-ba687c064b10
stan_opaque = "
data {
  int N;
  vector[N] y;
}
parameters {
  real x17; // oxygen level, should be positive
  real s;
}
model {
  x17 ~ normal(10, 5);
  s ~ exponential(1);
  for (n in 1:N) {
    target += -0.5 * (y[n] - x17)^2 / s^2 - log(s); // y distributed normal(x17, s)
  }
}
";

# ╔═╡ 1c7888e5-d20b-4216-993e-7a326b3a45e7
stan_readable = "
data {
  int<lower=0> N;
  vector[N] oxygen_measurement;
}
parameters {
  real<lower=0> oxygen_level;
  real<lower=0> measurement_sd;
}
model {
  oxygen_level ~ normal(10, 5);
  measurement_sd ~ exponential(1);
  oxygen_measurement ~ normal(oxygen_level, measurement_sd);
}
";

# ╔═╡ c79b5e7a-7b01-481d-8e5a-a9de4e470a00
md"
The opaque version does not declare that ``x_{17}`` and ``s`` are positive, so the comment is all that says so; a negative ``s`` gives the same density as a positive one (``s^2``) but ``\log(s)`` is undefined. Stan's pedantic mode notices some of this:
"

# ╔═╡ 360ca461-c3b1-421b-8ea3-7ec5638bf891
Base.Text(stanc_warnings(stan_opaque))

# ╔═╡ 07b30844-7535-4935-996f-aad482c757d6
Base.Text(stanc_warnings(stan_readable))

# ╔═╡ ccd63df1-f6bd-436d-ae80-31818ebbde99
md"
With data where the oxygen level is clearly positive, both give the same posterior, but the opaque version needs luck with the sign of ``s`` (and rejects proposals with ``s < 0``):
"

# ╔═╡ 18358ac1-b4dd-4ca4-b47e-d47f2fc1be1a
begin
	y_ox = 8 .+ 1.5 .* randn(Xoshiro(151), 25)
	fit_op = stan(StanModel("opaque_15", stan_opaque), Sample(); data = (N = 25, y = y_ox), seed = 1, init = 1.0)
	fit_rd = stan(StanModel("readable_15", stan_readable), Sample(); data = (N = 25, oxygen_measurement = y_ox), seed = 1)
	po, pr = posterior_df(fit_op), posterior_df(fit_rd)
	DataFrame(version = ["opaque", "readable"],
		mean_level = [mean(po.x17), mean(pr.oxygen_level)], sd_level = [std(po.x17), std(pr.oxygen_level)],
		mean_sd = [mean(po.s), mean(pr.measurement_sd)], ess_bulk_level = [ess_bulk(draws_matrix(fit_op, "x17")), ess_bulk(draws_matrix(fit_rd, "oxygen_level"))])
end

# ╔═╡ d5911c75-c14c-4243-b713-fc58834a1ba8
md"
Here the chains stayed at positive ``s`` (the initial values were positive and the density goes to zero at ``s = 0``), so the results agree. With initial values drawn from (-2, 2), some chains would start at negative ``s`` and mirror the positive solution.
"

# ╔═╡ 20a67625-db33-48e7-b28f-00814931efbc
md" ### Sharing code between models."

# ╔═╡ fd8e382d-57eb-4cd8-abea-8b126b177805
md"
A series of logistic regressions that share a link function and prior. The shared pieces are written once, as a Stan `functions` block in a Julia string, and spliced into each model. Here the link includes the guessing floor of the exam model of Chapter 4: if it has to change (say to a floor of 0.2 for five answer options), it changes in one place.
"

# ╔═╡ 2c05cca0-dcaf-4822-9c71-ef1eff1bd0e2
shared_functions(; floor = 0.25) = """
functions {
  // probability of a correct answer: guessing floor plus logistic ability
  vector p_correct(vector eta) {
    return $floor + (1 - $floor) * inv_logit(eta);
  }
  real coef_prior_lpdf(vector beta) {
    return normal_lpdf(beta | 0, 2.5);
  }
}
""";

# ╔═╡ 9a8371da-ed25-4819-a7ad-13890080d676
begin
	model_body_1 = """
data {
  int<lower=0> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[2] beta;
}
model {
  beta ~ coef_prior();
  y ~ bernoulli(p_correct(beta[1] + beta[2] * x));
}
"""
	model_body_2 = """
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] z;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[3] beta;
}
model {
  beta ~ coef_prior();
  y ~ bernoulli(p_correct(beta[1] + beta[2] * x + beta[3] * z));
}
"""
	stan_shared_1 = shared_functions() * model_body_1
	stan_shared_2 = shared_functions() * model_body_2
	Base.Text(stan_shared_1)
end

# ╔═╡ bacfe723-a7d8-4026-895d-39e540e8eabf
begin
	rng_s = Xoshiro(152)
	x_s, z_s = randn(rng_s, 300), randn(rng_s, 300)
	y_s = Int.(rand(rng_s, 300) .< 0.25 .+ 0.75 .* logistic.(0.3 .+ 1.2 .* x_s .- 0.5 .* z_s))
	fit_s1 = stan(StanModel("shared_1", stan_shared_1), Sample(); data = (N = 300, x = x_s, y = y_s), seed = 2)
	fit_s2 = stan(StanModel("shared_2", stan_shared_2), Sample(); data = (N = 300, x = x_s, z = z_s, y = y_s), seed = 2)
	vcat(fit_summary(fit_s1, [Symbol("beta.1"), Symbol("beta.2")]), fit_summary(fit_s2, [Symbol("beta.1"), Symbol("beta.2"), Symbol("beta.3")]))[:, [:name, :Mean, :StdDev, :R_hat]]
end

# ╔═╡ 08c0add5-874d-4007-b6fe-7bcad909545a
md"
The data were simulated with coefficients (0.3, 1.2, -0.5). The first model leaves out ``z``, which also shrinks the coefficient of ``x`` a little (the floor makes the model nonlinear). The support package of this project is the same idea on the Julia side: functions used in many notebooks are written and tested once.
"

# ╔═╡ Cell order:
# ╠═337d3cac-22ff-4b1c-990b-fcc0f52c2be4
# ╠═e80feb8a-7824-4bd1-a7e0-36faf18e1699
# ╠═778514f5-e5e2-4eb7-a811-1104d6a719b1
# ╟─3ae1e056-3103-4f09-bb82-97ee3c031c9c
# ╟─ff24f59d-91f1-4c62-9fb5-24a6d6d0c5fe
# ╠═c4d06a66-6150-447c-8b49-0e450ef1ddb1
# ╟─76811ac5-df65-4032-97c2-0e673e40e864
# ╟─ceb5d6c7-e955-4ca1-aff6-82058e5e6ec8
# ╠═a2698b6f-7955-4f49-acf8-ba687c064b10
# ╠═1c7888e5-d20b-4216-993e-7a326b3a45e7
# ╟─c79b5e7a-7b01-481d-8e5a-a9de4e470a00
# ╠═360ca461-c3b1-421b-8ea3-7ec5638bf891
# ╠═07b30844-7535-4935-996f-aad482c757d6
# ╟─ccd63df1-f6bd-436d-ae80-31818ebbde99
# ╠═18358ac1-b4dd-4ca4-b47e-d47f2fc1be1a
# ╟─d5911c75-c14c-4243-b713-fc58834a1ba8
# ╟─20a67625-db33-48e7-b28f-00814931efbc
# ╟─fd8e382d-57eb-4cd8-abea-8b126b177805
# ╠═2c05cca0-dcaf-4822-9c71-ef1eff1bd0e2
# ╠═9a8371da-ed25-4819-a7ad-13890080d676
# ╠═bacfe723-a7d8-4026-895d-39e540e8eabf
# ╟─08c0add5-874d-4007-b6fe-7bcad909545a
